"""Per-token embedding head for late-interaction (MaxSim) retrieval models."""

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def multi_vector_embeddings(
    *,
    hidden_states: torch.Tensor,
    seq_lens: Sequence[int],
    projection: nn.Linear,
    dimensions: Optional[Sequence[int]],
) -> List[torch.Tensor]:
    """Per request, one unit FP32 vector per prompt token.

    A shorter Matryoshka head is the prefix of the full one, normalized after the cut.
    """
    # A prefill CUDA graph pads the hidden states past the batch's tokens.
    vectors = projection(hidden_states[: sum(seq_lens)].float()).split(list(seq_lens))
    if dimensions is not None:
        vectors = [rows[:, :dim] for rows, dim in zip(vectors, dimensions)]
    return [F.normalize(rows, dim=-1) for rows in vectors]


class MultiVectorPooler(nn.Module):
    def __init__(self, *, hidden_size: int, embedding_dim: int) -> None:
        super().__init__()
        # The reference applies this head in the checkpoint's precision or higher.
        self.projection = nn.Linear(hidden_size, embedding_dim, dtype=torch.float32)

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> EmbeddingPoolerOutput:
        return EmbeddingPoolerOutput(
            embeddings=multi_vector_embeddings(
                hidden_states=hidden_states,
                seq_lens=forward_batch.extend_seq_lens_cpu,
                projection=self.projection,
                dimensions=forward_batch.dimensions,
            )
        )
