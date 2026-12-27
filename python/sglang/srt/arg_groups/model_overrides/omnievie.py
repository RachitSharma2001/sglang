"""Config-time override declarations for OmniEVIE.

Architectures: OmniEVIEBackbone.
Rejects ROCm and pipeline parallelism.
"""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.runtime_context import get_platform


@_register_for("OmniEVIEBackbone")
def _omnievie_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if cfg.pp_size != 1:
        # The head reads every token's final hidden state.
        raise ValueError("OmniEVIE is served with --pp-size 1.")
    if get_platform().is_hip:
        # aiter prefill is always causal; no ROCm backend is validated here.
        raise ValueError("OmniEVIE is not supported on ROCm.")
    return {}
