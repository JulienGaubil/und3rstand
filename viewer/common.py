"""Server, input and API helpers shared by the probe viewers."""

from __future__ import annotations

import os
import sys
import json
import time
import torch
import signal
import asyncio
import logging
import uvicorn
import threading
import webbrowser
import numpy as np
import torchvision.transforms as T

from pathlib import Path
from fastapi.responses import FileResponse
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "thirdp" / "mast3r"))
sys.path.insert(0, str(PROJECT_ROOT / "thirdp" / "mast3r" / "dust3r"))

# Revalidate the page and static files on every load, so edits show after a reload.
NO_CACHE = {"Cache-Control": "no-cache"}

ViewerStore = Dict[str, Any]
StereoBatch = Union[
    Tuple[Dict[str, Any], Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
]
ImageBatchLike = Union[torch.Tensor, Sequence[Union[str, Path]]]
RequestHandler = Callable[
    [ViewerStore, Dict[str, Any]], Tuple[Dict[str, Any], List[bytes]]
]
logger = logging.getLogger(__name__)


# --- Inputs ---
def batched(
    x: Any,
    ndim: int,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return `x` as a tensor with a batch dimension, given `ndim` dims without it."""
    x = torch.as_tensor(x)
    if x.ndim == ndim:
        x = x[None]
    return x.to(device=device or x.device, dtype=dtype or x.dtype)


def to_numpy(x: torch.Tensor, dtype: np.dtype) -> np.ndarray:
    """Return a contiguous CPU numpy copy of `x`."""
    return np.ascontiguousarray(x.detach().cpu().numpy(), dtype=dtype)


def normalize_image_batch(images: torch.Tensor) -> torch.Tensor:
    """Bring a `(B, 3, H, W)` image batch in [-1, 1] or [0, 255] to [-1, 1]."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"Expected images of shape (B,3,H,W), got {tuple(images.shape)}"
        )
    images = images.float()
    min_value, max_value = images.min().item(), images.max().item()
    if min_value >= -1.1 and max_value <= 1.1:
        return images.clamp(-1.0, 1.0)
    if min_value >= 0.0 and max_value <= 255.0:
        return images / 127.5 - 1.0
    raise ValueError(
        f"Images must be in [-1, 1] or [0, 255], got [{min_value}, {max_value}]"
    )


def load_image_batch(
    inputs: ImageBatchLike, resolution: int = 512, device: str = "cpu"
) -> torch.Tensor:
    """Load images into a `(B, 3, H, W)` batch in [-1, 1].

    Args:
        inputs: A `(B, 3, H, W)` tensor batch or a sequence of image paths.
        resolution: Size of the square resize and center crop of image paths.
        device: Device of the returned batch.

    Returns:
        Image batch in [-1, 1].
    """
    if isinstance(inputs, torch.Tensor):
        return normalize_image_batch(inputs.to(device))
    if len(inputs) == 0:
        raise ValueError("Expected a tensor batch or a non-empty sequence of paths")

    from PIL import Image

    transform = T.Compose(
        [
            T.Resize(resolution),
            T.CenterCrop(resolution),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )
    images = [transform(Image.open(path).convert("RGB")) for path in inputs]
    return torch.stack(images, dim=0).to(device)


def images_to_uint8(images: torch.Tensor) -> torch.Tensor:
    """Convert a `(B, 3, H, W)` batch in [-1, 1] to `(B, H, W, 3)` uint8."""
    images = ((images + 1.0) / 2.0).clamp(0, 1).permute(0, 2, 3, 1)
    return (images * 255).to(torch.uint8)


def read_index(msg: Dict[str, Any], key: str, size: int, default: int = 0) -> int:
    """Read an index from a request and check that it is in range."""
    value = int(msg.get(key, default))
    if not 0 <= value < size:
        raise ValueError(f"Invalid {key} index: {value}")
    return value


# --- Server ---
class ViewerServerHandle:
    """Handle for a background viewer server."""

    def __init__(
        self, server: uvicorn.Server, thread: threading.Thread, host: str, port: int
    ):
        self.server = server
        self.thread = thread
        self.host = host
        self.port = port

    @property
    def url(self) -> str:
        """URL of the viewer."""
        return f"http://{self.host}:{self.port}"

    def is_running(self) -> bool:
        """Whether the server thread is alive and not shutting down."""
        return self.thread.is_alive() and not self.server.should_exit

    def stop(self, timeout: float = 5.0) -> None:
        """Ask the server to exit and wait for its thread."""
        self.server.should_exit = True
        self.thread.join(timeout=timeout)

    def wait(self, timeout: Optional[float] = None) -> None:
        """Block until the server thread exits."""
        self.thread.join(timeout=timeout)


class ViewerServer:
    """FastAPI app serving a viewer page and answering its WebSocket requests.

    Each request is a JSON message answered by `handle_request(store, msg)` with a
    JSON header and binary payloads; a `ValueError` is sent back as `{"error": ...}`.
    The `quit` request stops the server.
    """

    def __init__(self, title: str, page: str, handle_request: RequestHandler):
        self.store: ViewerStore = {}
        self.shutdown_callback: Optional[Callable[[], None]] = None
        self.handle_request = handle_request
        self.app = FastAPI(title=title)

        @self.app.get("/")
        async def serve_index() -> FileResponse:
            return FileResponse(STATIC_DIR / page, headers=NO_CACHE)

        @self.app.get("/static/{filename}")
        async def serve_static(filename: str) -> FileResponse:
            return FileResponse(STATIC_DIR / filename, headers=NO_CACHE)

        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket) -> None:
            await self._serve_websocket(websocket)

    async def _serve_websocket(self, websocket: WebSocket) -> None:
        """Answer the requests of a client until it disconnects or quits."""
        await websocket.accept()
        logger.info("WebSocket client connected")
        try:
            while True:
                msg = json.loads(await websocket.receive_text())

                if msg.get("cmd") == "quit":
                    await websocket.send_text(json.dumps({"cmd": "quitting"}))
                    await websocket.close()
                    shutdown = self.shutdown_callback or (
                        lambda: os.kill(os.getpid(), signal.SIGINT)
                    )
                    asyncio.get_running_loop().call_later(0.1, shutdown)
                    return

                try:
                    header, payloads = self.handle_request(self.store, msg)
                except ValueError as exc:
                    await websocket.send_text(json.dumps({"error": str(exc)}))
                    continue
                await websocket.send_text(json.dumps(header))
                for payload in payloads:
                    await websocket.send_bytes(payload)
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")


# --- API ---
class ViewerAPI:
    """Prepare viewer stores from batches or images and serve them.

    Subclasses set `server` and `default_port` and implement `build_store`.
    """

    server: ViewerServer
    default_port: int = 8000

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._server_handle: Optional[ViewerServerHandle] = None

    def build_store(
        self, view1: Dict[str, Any], view2: Dict[str, Any], batch_index: int = 0
    ) -> ViewerStore:
        """Run the model on two views with images in [-1, 1] and build the store."""
        raise NotImplementedError

    def prepare_from_batch(
        self, batch: StereoBatch, batch_index: int = 0
    ) -> ViewerStore:
        """Build a store from a stereo batch.

        Args:
            batch: `(view1, view2)` or `{"view1": ..., "view2": ...}`, where each view
                is a dict with at least "img", a `(B, 3, H, W)` batch in [-1, 1] or
                [0, 255].
            batch_index: Batch element selected by default in the UI.

        Returns:
            Viewer store.
        """
        if isinstance(batch, dict):
            batch = [batch["view1"], batch["view2"]]
        if len(batch) != 2:
            raise ValueError("Expected a stereo batch of two views")
        view1, view2 = (
            {
                **view,
                "img": normalize_image_batch(batched(view["img"], 3)).to(self.device),
            }
            for view in batch
        )
        return self.build_store(view1, view2, batch_index=batch_index)

    def prepare_from_images(
        self,
        images_view1: ImageBatchLike,
        images_view2: ImageBatchLike,
        batch_index: int = 0,
        resolution: int = 512,
    ) -> ViewerStore:
        """Build a store from image pairs.

        Args:
            images_view1: First-view images, as a `(B,3,H,W)` tensor or image paths.
            images_view2: Second-view images, as a `(B,3,H,W)` tensor or image paths.
            batch_index: Batch element selected by default in the UI.
            resolution: Size of the square resize and center crop of image paths.

        Returns:
            Viewer store.
        """
        img1 = load_image_batch(images_view1, resolution=resolution, device=self.device)
        img2 = load_image_batch(images_view2, resolution=resolution, device=self.device)
        if img1.shape[0] != img2.shape[0]:
            raise ValueError(f"Batch size mismatch: {img1.shape[0]} vs {img2.shape[0]}")
        return self.prepare_from_batch(
            ({"img": img1}, {"img": img2}), batch_index=batch_index
        )

    def set_store(self, store: ViewerStore) -> None:
        """Set the store served by the viewer."""
        self.server.store = store

    def run(
        self, store: ViewerStore, host: str = "127.0.0.1", port: Optional[int] = None
    ) -> None:
        """Serve `store` in the foreground until the server is stopped.

        Args:
            store: Viewer store.
            host: Host to bind to.
            port: Port to bind to, the viewer's default port if None.
        """
        self.set_store(store)
        self.server.shutdown_callback = None
        uvicorn.run(self.server.app, host=host, port=port or self.default_port)

    def run_background(
        self,
        store: ViewerStore,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        log_level: str = "warning",
        wait: bool = True,
        startup_timeout_s: float = 10.0,
    ) -> ViewerServerHandle:
        """Start the viewer server in a background thread (notebook-friendly).

        Args:
            store: Viewer store.
            host: Host to bind to.
            port: Port to bind to, the viewer's default port if None.
            log_level: Uvicorn log level.
            wait: If True, wait until the server has started.
            startup_timeout_s: Maximum startup wait in seconds.

        Returns:
            Handle to stop or wait for the server.

        Raises:
            RuntimeError: If `wait` is True and the server did not start in time.
        """
        self.set_store(store)
        if self._server_handle is not None and self._server_handle.is_running():
            self._server_handle.stop()

        port = port or self.default_port
        server = uvicorn.Server(
            uvicorn.Config(self.server.app, host=host, port=port, log_level=log_level)
        )

        def shutdown() -> None:
            server.should_exit = True

        def serve() -> None:
            try:
                server.run()
            finally:
                if self.server.shutdown_callback is shutdown:
                    self.server.shutdown_callback = None

        thread = threading.Thread(target=serve, daemon=True, name="viewer-server")
        handle = ViewerServerHandle(server=server, thread=thread, host=host, port=port)
        self.server.shutdown_callback = shutdown
        thread.start()

        if wait:
            deadline = time.time() + startup_timeout_s
            while time.time() < deadline and not server.started and thread.is_alive():
                time.sleep(0.05)
            if not server.started:
                raise RuntimeError(
                    f"Viewer server failed to start on {host}:{port}. "
                    "Check logs or try another port."
                )

        self._server_handle = handle
        return handle

    def show_batch(
        self,
        batch: StereoBatch,
        *,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        batch_index: int = 0,
    ) -> None:
        """Build a store from a stereo batch and serve it in the foreground.

        Args:
            batch: Stereo batch, see `prepare_from_batch`.
            host: Host to bind to.
            port: Port to bind to, the viewer's default port if None.
            batch_index: Batch element selected by default in the UI.
        """
        self.run(self.prepare_from_batch(batch, batch_index), host=host, port=port)

    def show_images(
        self,
        images_view1: ImageBatchLike,
        images_view2: ImageBatchLike,
        *,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        batch_index: int = 0,
        resolution: int = 512,
    ) -> None:
        """Build a store from image pairs and serve it in the foreground.

        Args:
            images_view1: First-view images, as a `(B,3,H,W)` tensor or image paths.
            images_view2: Second-view images, as a `(B,3,H,W)` tensor or image paths.
            host: Host to bind to.
            port: Port to bind to, the viewer's default port if None.
            batch_index: Batch element selected by default in the UI.
            resolution: Size of the square resize and center crop of image paths.
        """
        store = self.prepare_from_images(
            images_view1, images_view2, batch_index, resolution
        )
        self.run(store, host=host, port=port)

    def show_batch_notebook(
        self,
        batch: StereoBatch,
        *,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        batch_index: int = 0,
        inline: bool = True,
        open_browser: bool = False,
        block: bool = False,
        width: Union[int, str] = "100%",
        height: int = 760,
    ) -> ViewerServerHandle:
        """Serve a stereo batch in the background and display or open the viewer.

        Args:
            batch: Stereo batch, see `prepare_from_batch`.
            host: Host to bind to.
            port: Port to bind to, the viewer's default port if None.
            batch_index: Batch element selected by default in the UI.
            inline: If True, embed the viewer in the notebook through an iframe.
            open_browser: If True, also open the viewer in a browser tab.
            block: If True, block until the server stops.
            width: Iframe width.
            height: Iframe height.

        Returns:
            Handle to stop or wait for the server.
        """
        store = self.prepare_from_batch(batch, batch_index)
        return self._show_notebook(
            store, host, port, inline, open_browser, block, width, height
        )

    def show_images_notebook(
        self,
        images_view1: ImageBatchLike,
        images_view2: ImageBatchLike,
        *,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        batch_index: int = 0,
        resolution: int = 512,
        inline: bool = True,
        open_browser: bool = False,
        block: bool = False,
        width: Union[int, str] = "100%",
        height: int = 760,
    ) -> ViewerServerHandle:
        """Serve image pairs in the background and display or open the viewer.

        Args:
            images_view1: First-view images, as a `(B,3,H,W)` tensor or image paths.
            images_view2: Second-view images, as a `(B,3,H,W)` tensor or image paths.
            host: Host to bind to.
            port: Port to bind to, the viewer's default port if None.
            batch_index: Batch element selected by default in the UI.
            resolution: Size of the square resize and center crop of image paths.
            inline: If True, embed the viewer in the notebook through an iframe.
            open_browser: If True, also open the viewer in a browser tab.
            block: If True, block until the server stops.
            width: Iframe width.
            height: Iframe height.

        Returns:
            Handle to stop or wait for the server.
        """
        store = self.prepare_from_images(
            images_view1, images_view2, batch_index, resolution
        )
        return self._show_notebook(
            store, host, port, inline, open_browser, block, width, height
        )

    def _show_notebook(
        self,
        store: ViewerStore,
        host: str,
        port: Optional[int],
        inline: bool,
        open_browser: bool,
        block: bool,
        width: Union[int, str],
        height: int,
    ) -> ViewerServerHandle:
        """Serve `store` in the background, then embed, open or wait for it."""
        handle = self.run_background(store=store, host=host, port=port)
        if inline:
            from IPython.display import IFrame, display

            display(IFrame(src=handle.url, width=width, height=height))
        if open_browser:
            webbrowser.open(handle.url, new=2)
        if block:
            handle.wait()
        return handle
