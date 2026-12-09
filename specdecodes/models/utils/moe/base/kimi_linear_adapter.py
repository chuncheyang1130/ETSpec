"""Give a Kimi-Linear MoE block its per-expert shape.

Kimi-Linear-48B-A3B (`kimi_linear`, native in transformers >= 5) routes with a
DeepSeek-V3 router and stores its experts fused, like transformers 5 Qwen3-MoE:
`KimiLinearExperts.gate_up_proj [E, 2I, H]` (gate rows first) and
`down_proj [E, H, I]`. Its `KimiLinearMoE` block is otherwise already the shape
`moe_arch` describes::

    gate            KimiLinearTopkRouter: `.weight [E, H]`, `.e_score_correction_bias [E]`,
                    sigmoid -> top-k on (score + bias) -> renormalise -> x routed_scaling_factor
    experts         fused SiLU experts (split here)
    shared_experts  one always-on SiLU MLP, added unweighted to every token

`install_kimi_linear_adapter` replaces `experts` with per-expert views into the
fused tensors (no copy) and swaps the block's forward for the per-expert one
below; `gate` and `shared_experts` are left as they are. The block keeps its class
name, so `moe_arch` recognises it, and the stacked/hybrid builders read the
router (weight, bias, scaling) and the shared expert straight off it.

Layer 0 is a dense `KimiLinearMLP` (`first_k_dense_replace = 1`) and is never touched.

GLM-4.5 (`glm4_moe`, e.g. GLM-4.5-Air, added 2026-11-08) has the identical block:
`Glm4MoeMoE` = `Glm4MoeTopkRouter` (fp32 projection, sigmoid, top-k on score +
`e_score_correction_bias` within `n_group` groups -- one group in GLM-4.5-Air, i.e. plain
top-k -- renormalise, x `routed_scaling_factor`) + fused `Glm4MoeExperts` with the same
`gate_up_proj [E, 2I, H]` / `down_proj [E, H, I]` layout + one shared SiLU MLP, and dense
layers below `first_k_dense_replace`. The same adapter serves it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .gemma4_adapter import _ExpertView
from .moe_arch import SILU, activation_fn, compute_routing


# block class -> its fused experts class (same layout and router family)
_FUSED_BLOCKS = {"KimiLinearMoE": "KimiLinearExperts", "Glm4MoeMoE": "Glm4MoeExperts"}


def _is_fused_kimi_block(module: nn.Module) -> bool:
    experts = _FUSED_BLOCKS.get(type(module).__name__)
    return experts is not None and type(getattr(module, "experts", None)).__name__ == experts


def is_kimi_linear_model(model: nn.Module) -> bool:
    return getattr(getattr(model, "config", None), "model_type", None) == "kimi_linear"


def is_glm4_moe_model(model: nn.Module) -> bool:
    return getattr(getattr(model, "config", None), "model_type", None) == "glm4_moe"


def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    shape = hidden_states.shape
    flat = hidden_states.reshape(-1, shape[-1])
    # fp32 router, sigmoid, biased selection, unbiased renormalised weights,
    # x routed_scaling_factor -- KimiLinearTopkRouter's computation.
    slots, weights = compute_routing(self, flat)
    out = torch.zeros_like(flat)
    for e in torch.unique(slots).tolist():
        token, pos = torch.where(slots == e)
        expert = self.experts[e]
        x = flat[token]
        middle = activation_fn(expert.gate_proj(x), SILU) * expert.up_proj(x)
        y = expert.down_proj(middle) * weights[token, pos].unsqueeze(1).to(flat.dtype)
        out.index_add_(0, token, y.to(out.dtype))
    return out.reshape(shape) + self.shared_experts(hidden_states)


_PATCHED: dict[type, type] = {}


def _patched_block_class(base: type) -> type:
    """`base` under its own name, with the per-expert forward."""
    return type(base.__name__, (base,), {"forward": _forward, "__module__": base.__module__})


@torch.no_grad()
def install_kimi_linear_adapter(model: nn.Module) -> int:
    """Adapt every fused Kimi-Linear MoE block in `model`. Returns the count.

    Idempotent: an adapted block's experts are a `ModuleList` and are skipped.
    """
    count = 0
    for module in list(model.modules()):
        if not _is_fused_kimi_block(module):
            continue
        experts = module.experts
        num_experts, two_i, hidden = experts.gate_up_proj.shape
        inter = two_i // 2
        if experts.down_proj.shape != (num_experts, hidden, inter):
            raise ValueError(f"unexpected down_proj shape {tuple(experts.down_proj.shape)}")
        act = getattr(getattr(experts, "act_fn", None), "__class__", type(None)).__name__
        if act not in ("SiLU", "SiLUActivation"):
            raise NotImplementedError(f"Kimi-Linear expert activation {act!r} is not supported")
        shared_act = type(getattr(module.shared_experts, "act_fn", None)).__name__
        if shared_act not in ("SiLU", "SiLUActivation"):
            raise NotImplementedError(f"Kimi-Linear shared-expert activation {shared_act!r} is not supported")

        gate_up, down = experts.gate_up_proj.data, experts.down_proj.data
        module.experts = nn.ModuleList(
            _ExpertView(gate_up[e, :inter], gate_up[e, inter:], down[e])
            for e in range(num_experts)
        )
        module.__class__ = _PATCHED.setdefault(type(module), _patched_block_class(type(module)))
        count += 1
    return count
