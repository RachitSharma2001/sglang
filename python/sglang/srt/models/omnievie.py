"""Tencent OmniEVIE: a Qwen3.5 vision-language backbone with bidirectional full
attention that returns one unit vector per token, for late-interaction retrieval."""

from typing import Iterable, Iterator, Optional, Set, Tuple

import torch
from torch import nn

from sglang.srt.configs.qwen3_5 import Qwen3_5Config
from sglang.srt.layers.multi_vector_pooler import MultiVectorPooler
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration

_HEAD_PREFIX = "custom_text_proj."
_TEXT_PREFIX = "language_model."


class OmniEVIEBackbone(Qwen3_5ForConditionalGeneration):
    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix)
        self.pooler = MultiVectorPooler(
            hidden_size=config.text_config.hidden_size,
            embedding_dim=max(config.head_dims),
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        loaded_head: Set[str] = set()
        backbone_weights = _load_head_and_yield_backbone(
            weights, head=self.pooler.projection, loaded_head=loaded_head
        )
        return super().load_weights(backbone_weights) | loaded_head


def _load_head_and_yield_backbone(
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    head: nn.Module,
    loaded_head: Set[str],
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Load the head's tensors, and yield the rest under the parent's names."""
    head_params = dict(head.named_parameters())
    for name, weight in weights:
        if name.startswith(_HEAD_PREFIX):
            param_name = name.removeprefix(_HEAD_PREFIX)
            default_weight_loader(head_params[param_name], weight)
            loaded_head.add(f"pooler.projection.{param_name}")
            continue
        # The parent reads a "language_model." name as a decision checkpoint's
        # bare backbone and then looks for its readout.
        if name.startswith(_TEXT_PREFIX):
            name = "model." + name.removeprefix(_TEXT_PREFIX)
        yield name, weight


EntryClass = [OmniEVIEBackbone]
