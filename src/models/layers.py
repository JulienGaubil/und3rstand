"""Layer dataclasses for probing."""

from dataclasses import dataclass
from collections import defaultdict
from typing import List, Type, Iterator


@dataclass
class Layer:
    feat_dim: int
    layer_id: str
    block_idx: int
    label: str = ""
    is_residual: bool = False
    isin_decoder: bool = True

    @property
    def isin_encoder(self) -> bool:
        return not self.isin_decoder


@dataclass
class CrossViewAttnLayer(Layer):
    pass


@dataclass
class SingleViewAttnLayer(Layer):
    pass


@dataclass
class MLPLayer(Layer):
    pass


class LayerList:
    def __init__(self, layers: List[Layer]):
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
        return [layer.layer_id for layer in self.layers]

    @property
    def feat_dims(self) -> List[int]:
        return [layer.feat_dim for layer in self.layers]

    @property
    def labels(self) -> List[str]:
        return [layer.label for layer in self.layers]

    @property
    def block_idxs(self) -> List[int]:
        return [layer.block_idx for layer in self.layers]

    def has_probe(
        self, block_idx: int, layer_type: Type[Layer], is_residual: bool = False
    ) -> bool:
        return any(
            [
                isinstance(layer, layer_type) and layer.is_residual == is_residual
                for layer in self._block_probes[block_idx]
            ]
        )
