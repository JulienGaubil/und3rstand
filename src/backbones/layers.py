"""Layer descriptors used to index the probed intermediate features of a backbone."""

from dataclasses import dataclass
from collections import defaultdict
from typing import List, Type, Iterator


@dataclass
class Layer:
    """Probed layer of a multi-view transformer.

    Attributes:
        feat_dim: Feature dimension of the layer output.
        layer_id: Stable identifier of the layer, used in checkpoints and metric files.
        block_idx: Absolute block index, counting encoder blocks first.
        label: Human-readable layer type.
        is_residual: Whether the feature is the residual branch output rather than
            the residual stream after the update.
        isin_decoder: Whether the layer belongs to the multi-view decoder.
    """

    feat_dim: int
    layer_id: str
    block_idx: int
    label: str = ""
    is_residual: bool = False
    isin_decoder: bool = True

    @property
    def isin_encoder(self) -> bool:
        """Whether the layer belongs to the single-view encoder."""
        return not self.isin_decoder


@dataclass
class CrossViewAttnLayer(Layer):
    """Cross-view (or global) attention layer."""


@dataclass
class SingleViewAttnLayer(Layer):
    """Single-view (frame) attention layer."""


@dataclass
class MLPLayer(Layer):
    """MLP layer."""


@dataclass
class SingleViewMLPLayer(MLPLayer):
    """MLP layer following a single-view attention layer."""


@dataclass
class CrossViewMLPLayer(MLPLayer):
    """MLP layer following a cross-view attention layer."""


class OutputHead(Layer):
    """Pseudo-layer standing for the pretrained model's own prediction head."""

    is_residual = False
    isin_encoder = False
    label = "pretrained_output"
    layer_id = "pretrained_output"


class LayerList:
    """Ordered list of probed layers, indexed by block for fast lookups."""

    def __init__(self, layers: List[Layer]):
        """Initialize the layer list.

        Args:
            layers: Probed layers, in the order their features are returned.
        """
        self.layers = layers

        self._block_probes = defaultdict(list)
        for layer in layers:
            self._block_probes[layer.block_idx].append(layer)

    def __iter__(self) -> Iterator[Layer]:
        return iter(self.layers)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, idx: int) -> Layer:
        return self.layers[idx]

    @property
    def layer_ids(self) -> List[str]:
        """Layer identifiers."""
        return [layer.layer_id for layer in self.layers]

    @property
    def feat_dims(self) -> List[int]:
        """Layer feature dimensions."""
        return [layer.feat_dim for layer in self.layers]

    @property
    def labels(self) -> List[str]:
        """Layer labels."""
        return [layer.label for layer in self.layers]

    @property
    def block_idxs(self) -> List[int]:
        """Absolute block indices of the layers."""
        return [layer.block_idx for layer in self.layers]

    def has_probe(
        self, block_idx: int, layer_type: Type[Layer], residual: bool | None = False
    ) -> bool:
        """Check whether a block has a probed layer of a given type.

        Args:
            block_idx: Absolute block index.
            layer_type: Layer type to look for.
            residual: Residual flag to match. If None, match both residual and
                non-residual layers.

        Returns:
            True if a matching layer is probed in the block.
        """
        return any(
            [
                isinstance(layer, layer_type)
                and (residual is None or layer.is_residual is residual)
                for layer in self._block_probes[block_idx]
            ]
        )

    def get_probe_layers(
        self, block_idx: int, layer_type: Type[Layer], residual: bool | None = None
    ) -> List[Layer]:
        """Get the probed layers of a block matching a type and residual flag.

        Args:
            block_idx: Absolute block index.
            layer_type: Layer type to look for.
            residual: Residual flag to match. If None, match both residual and
                non-residual layers.

        Returns:
            Matching layers, in probing order.
        """
        return [
            layer
            for layer in self._block_probes[block_idx]
            if isinstance(layer, layer_type)
            and (residual is None or layer.is_residual is residual)
        ]
