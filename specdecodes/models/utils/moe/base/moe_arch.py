"""One description of an MoE block, whatever architecture produced it.

Two routing families are supported and they differ in three ways that reach the
rest of the stack:

| | Qwen3-MoE | Kimi-Linear (DeepSeek-V3 router) |
|---|---|---|
| router module | `gate`, an `nn.Linear` returning logits | `gate`, a `KimiLinearTopkRouter` returning `(logits, weights, idx)` |
| scoring | `softmax` over all experts, then top-k | `sigmoid` per expert, top-k on score + `e_score_correction_bias`, then `* routed_scaling_factor` |
| shared experts | none | one always-on dense MLP added to every token |

GLM-4.5 (`glm4_moe`, `Glm4MoeMoE`) is the Kimi-Linear column exactly (its own router class, same computation).

DeepSeek-V2 (`deepseek_v2`, e.g. DeepSeek-V2-Lite) is a third routing form: a
`DeepseekV2TopkRouter` returning `(logits, weights, idx)`, fp32 projection, softmax over
all experts, greedy top-k, NO renormalisation (the weights are the softmax
probabilities themselves) and x `routed_scaling_factor`, plus always-on shared
experts. `deepseek_v2_adapter` splits its fused experts like Kimi-Linear's.

Gemma 4 joins through an adapter (`gemma4_adapter.Gemma4MoEAdapterBlock`) that
presents its inline MoE wiring in the Qwen3 shape, with softmax routing. It
differs in ONE way that reaches the rest of the stack: its experts use GeLU-tanh,
not SiLU. `MoEBlockSpec.activation` carries that; it defaults to SiLU, so every
Qwen3 / Kimi path is unchanged. Kimi-Linear's fused experts are split into
per-expert views by `kimi_linear_adapter`, exactly as Qwen3's are on
transformers >= 5.

Everything else -- `experts[e].{gate,up,down}_proj.weight`, `[I, H]`/`[H, I]`
shapes, top-k routing over a flat expert pool -- is already identical, which is
why the stacked store, the Triton kernels and the SVD planner need no fork.

The bias belongs to SELECTION ONLY. DeepSeek-style routers add
`e_score_correction_bias` to pick the top-k but gather the *unbiased* sigmoid
scores as the mixing weights, so a block that folded the bias into the weights
would be wrong in a way that is invisible at low bias magnitude.
`compute_routing` keeps the two apart.

Group-limited routing (`n_group`/`topk_group`) is a no-op whenever there is one
group (Kimi-Linear's setting) and is otherwise rejected rather than silently
ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Block classes we recognise. The stacked/SVD swap variants are matched too so a
# tracker installs on an already-restructured model.
_HF_BLOCKS = ("Qwen3MoeSparseMoeBlock", "KimiLinearMoE", "Glm4MoeMoE", "Gemma4MoEAdapterBlock", "DeepseekV2Moe")
_SWAP_BLOCKS = (
    "Qwen3MoeStackedBlock",
    "Qwen3MoeStackedInt4Block",
    "Qwen3MoeStackedSubsetBlock",
)

SOFTMAX, SIGMOID = "softmax", "sigmoid"
SILU, GELU_TANH = "silu", "gelu_tanh"


def activation_fn(x: torch.Tensor, activation: str = SILU) -> torch.Tensor:
    """The expert's gating nonlinearity: `act(gate) * up` uses this on `gate`."""
    if activation == SILU:
        return F.silu(x)
    if activation == GELU_TANH:
        return F.gelu(x, approximate="tanh")
    raise ValueError(f"unknown expert activation {activation!r}")


def block_activation(module: nn.Module) -> str:
    """The expert activation a block computes with. HF Qwen3/Kimi blocks carry
    no attribute and are SiLU; the Gemma 4 adapter and our stacked/hybrid blocks
    say so explicitly."""
    return str(getattr(module, "activation", SILU))


def activation_derivative(x: torch.Tensor, activation: str = SILU) -> torch.Tensor:
    """d act(x) / dx, elementwise -- the gate-side Jacobian of `act(gate) * up`."""
    if activation == SILU:
        s = torch.sigmoid(x)
        return s * (1.0 + x * (1.0 - s))
    if activation == GELU_TANH:
        k = 0.7978845608028654                     # sqrt(2 / pi)
        inner = k * (x + 0.044715 * x.pow(3))
        t = torch.tanh(inner)
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t.square()) * k * (1.0 + 3 * 0.044715 * x.square())
    raise ValueError(f"unknown expert activation {activation!r}")


@dataclass(frozen=True)
class MoEBlockSpec:
    """Architecture-independent summary of one MoE block."""

    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    norm_topk_prob: bool
    scoring: str = SOFTMAX
    routed_scaling_factor: float = 1.0
    shared_intermediate_size: int = 0   # 0 when the block has no shared expert
    activation: str = SILU
    # Router projection in fp32 (HF DeepSeek-V2/V3 and Kimi-Linear) rather than in the
    # model dtype (Qwen3, Gemma 4). See `router_logits`.
    router_fp32: bool = False

    @property
    def has_shared_experts(self) -> bool:
        return self.shared_intermediate_size > 0


def _router_module(module: nn.Module) -> Optional[nn.Module]:
    return getattr(module, "gate", None) or getattr(module, "router", None)


def is_moe_block(module: nn.Module) -> bool:
    """True for an unmodified HF MoE block or one of our swap variants."""
    name = module.__class__.__name__
    if name in _HF_BLOCKS:
        return hasattr(module, "experts") and _router_module(module) is not None
    if name in _SWAP_BLOCKS:
        return all(hasattr(module, a) for a in ("router_weights", "num_experts", "top_k"))
    return False


def describe_moe_block(module: nn.Module) -> MoEBlockSpec:
    """Read a block's routing + shape configuration. Raises if unrecognised."""
    if not is_moe_block(module):
        raise TypeError(f"{module.__class__.__name__} is not a recognised MoE block.")

    if module.__class__.__name__ in _SWAP_BLOCKS:
        return MoEBlockSpec(
            num_experts=int(module.num_experts),
            top_k=int(module.top_k),
            hidden_size=int(module.hidden_size),
            intermediate_size=int(module.intermediate_size),
            norm_topk_prob=bool(getattr(module, "norm_topk_prob", True)),
            scoring=str(getattr(module, "router_scoring", SOFTMAX)),
            routed_scaling_factor=float(getattr(module, "routed_scaling_factor", 1.0)),
            shared_intermediate_size=int(getattr(module, "shared_intermediate_size", 0)),
            activation=str(getattr(module, "activation", SILU)),
            router_fp32=router_in_fp32(module),
        )

    router = _router_module(module)
    sample = module.experts[0].gate_proj.weight
    intermediate_size, hidden_size = int(sample.shape[0]), int(sample.shape[1])

    if module.__class__.__name__ in ("KimiLinearMoE", "Glm4MoeMoE"):
        # GLM-4.5's Glm4MoeTopkRouter is the same DeepSeek-V3 router (fp32, sigmoid, biased
        # selection, renorm, x routed_scaling_factor; GLM-4.5-Air: scaling 1.0, one group).
        # transformers names it `num_group` on the router (`n_group` in the config).
        n_group = int(getattr(router, "num_group", getattr(router, "n_group", 1)) or 1)
        if n_group != 1:
            raise NotImplementedError(
                f"group-limited routing (n_group={n_group}) is not supported; "
                "only n_group=1, where it reduces to plain top-k, is."
            )
        shared = getattr(module, "shared_experts", None)
        return MoEBlockSpec(
            num_experts=len(module.experts),
            top_k=int(router.top_k),
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            norm_topk_prob=bool(router.norm_topk_prob),
            scoring=SIGMOID,
            routed_scaling_factor=float(router.routed_scaling_factor),
            shared_intermediate_size=(
                0 if shared is None else int(shared.gate_proj.weight.shape[0])
            ),
            router_fp32=True,
        )

    if module.__class__.__name__ == "DeepseekV2Moe":
        # HF's DeepseekV2TopkRouter never renormalises (whatever the config says) and
        # only "greedy" top-k, or group-limited top-k with a single group, is plain top-k.
        method = str(getattr(router, "topk_method", "greedy"))
        n_group = int(getattr(router, "num_group", 1) or 1)
        if method != "greedy" and n_group != 1:
            raise NotImplementedError(
                f"DeepSeek-V2 topk_method={method!r} with n_group={n_group} is not supported; "
                "only greedy (or one-group) top-k is."
            )
        shared = getattr(module, "shared_experts", None)
        return MoEBlockSpec(
            num_experts=len(module.experts),
            top_k=int(router.top_k),
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            norm_topk_prob=False,
            scoring=SOFTMAX,
            routed_scaling_factor=float(router.routed_scaling_factor),
            shared_intermediate_size=(
                0 if shared is None else int(shared.gate_proj.weight.shape[0])
            ),
            router_fp32=True,
        )

    if module.__class__.__name__ == "Gemma4MoEAdapterBlock":
        return MoEBlockSpec(
            num_experts=int(module.num_experts),
            top_k=int(module.top_k),
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            norm_topk_prob=True,
            activation=str(module.activation),
        )

    # `getattr` defaults rather than attribute access: lightweight stand-ins for
    # this block (the self-generation calibration tests use one) define only the
    # pieces they exercise, and the pre-`moe_arch` call sites defaulted the same way.
    return MoEBlockSpec(                                    # Qwen3MoeSparseMoeBlock
        num_experts=int(getattr(module, "num_experts", len(module.experts))),
        top_k=int(module.top_k),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        norm_topk_prob=bool(getattr(module, "norm_topk_prob", True)),
    )


def router_weight(module: nn.Module) -> torch.Tensor:
    """The `[E, H]` router projection, however the block stores it."""
    if hasattr(module, "router_weights"):
        return module.router_weights
    router = _router_module(module)
    if router is None:
        raise AttributeError("block exposes neither .gate nor .router for the MoE router.")
    return router.weight


def router_bias(module: nn.Module) -> Optional[torch.Tensor]:
    """The `[E]` sigmoid-router selection bias, or None for architectures without one."""
    if hasattr(module, "router_weights"):
        return getattr(module, "e_score_correction_bias", None)
    router = _router_module(module)
    return None if router is None else getattr(router, "e_score_correction_bias", None)


def shared_expert_weights(module: nn.Module):
    """`(gate, up, down)` of the always-on dense expert, or None if absent."""
    shared = getattr(module, "shared_experts", None)
    if shared is None:
        return None
    return shared.gate_proj.weight, shared.up_proj.weight, shared.down_proj.weight


def router_in_fp32(module: nn.Module) -> bool:
    """Whether `module` projects its router in fp32: an explicit `router_fp32`
    attribute when the block carries one, else the scoring-based default (sigmoid
    routers in fp32, softmax routers in the model dtype)."""
    explicit = getattr(module, "router_fp32", None)
    if explicit is not None:
        return bool(explicit)
    return str(getattr(module, "router_scoring", SOFTMAX)) == SIGMOID


def router_logits(
    x: torch.Tensor, weight: torch.Tensor, scoring: str = SOFTMAX, fp32: Optional[bool] = None,
) -> torch.Tensor:
    """`[T, E]` float32 router logits, projected at the source model's own precision.

    HF's sigmoid routers (DeepSeek-V3 / Kimi-Linear) cast input and weight to fp32
    before the projection; Qwen3 and Gemma 4 project in the model dtype. Matching
    that matters: on real Kimi-Linear activations a bf16 projection picks a
    different top-8 on 1-7% of tokens (block error 1.2-7x HF's own bf16 error),
    the fp32 one on none. The softmax path is the original `F.linear(...).float()`.
    `fp32` overrides the scoring-based default: DeepSeek-V2 is softmax but projects
    in fp32 (pass `router_in_fp32(block)`).
    """
    if (scoring == SIGMOID) if fp32 is None else fp32:
        return F.linear(x.float(), weight.float())
    return F.linear(x, weight.to(x.dtype)).float()


def router_scores(logits: torch.Tensor, scoring: str) -> torch.Tensor:
    """Per-expert score in `[0, 1]`, before any top-k selection."""
    if scoring == SIGMOID:
        return logits.sigmoid()
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def select_topk(
    scores: torch.Tensor,
    top_k: int,
    *,
    bias: Optional[torch.Tensor] = None,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(topk_idx, topk_vals)` from per-expert scores.

    `bias` steers WHICH experts win without entering the weights -- the gather is
    on `scores`, not on the biased copy. Renormalisation then scaling matches
    both architectures: Qwen3 leaves the factor at 1.0, Kimi-Linear applies 2.446.
    """
    ranking = scores if bias is None else scores + bias.to(scores.dtype).unsqueeze(0)
    idx = torch.topk(ranking, k=int(top_k), dim=-1).indices
    vals = scores.gather(-1, idx)
    if norm_topk_prob:
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    if routed_scaling_factor != 1.0:
        vals = vals * routed_scaling_factor
    return idx, vals


def compute_routing(module: nn.Module, flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(topk_idx, topk_vals)` for a block, in GLOBAL expert ids.

    One entry point for every offline consumer (usage tracker, activation
    recorder, moment collector) so sigmoid routing, the selection bias and the
    scaling factor are applied in exactly one place.
    """
    spec = describe_moe_block(module)
    logits = F.linear(flat.float(), router_weight(module).float())
    scores = router_scores(logits, spec.scoring)
    return select_topk(
        scores,
        spec.top_k,
        bias=router_bias(module),
        norm_topk_prob=spec.norm_topk_prob,
        routed_scaling_factor=spec.routed_scaling_factor,
    )


def topk_routing(
    logits: torch.Tensor,
    top_k: int,
    *,
    scoring: str = SOFTMAX,
    bias: Optional[torch.Tensor] = None,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    log_partition: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(weights, slots)` from `[T, E]` router logits, in the given scoring function.

    The two branches are not the same computation with a different nonlinearity.
    Softmax is normalised ACROSS experts, so the top-k is taken on the logits and
    the renormalisation happens afterwards over the winners. Sigmoid is per
    expert, so selection happens on the scores (optionally biased) and the gather
    returns the unbiased score. Returned weights are float32; callers cast.

    `log_partition` (`[T]`, softmax without renormalisation only) is the log of the
    softmax denominator to divide by. A block that has removed experts passes the
    logsumexp of the FULL router, so every retained expert keeps the probability
    the original model gave it; without it the softmax runs over `logits` alone
    and removing an expert inflates every token's routed weights by 1/(1 - p_e).
    Renormalised routers cancel the denominator either way and ignore it.
    """
    if scoring == SIGMOID:
        scores = logits.sigmoid()
        ranking = scores if bias is None else scores + bias.to(scores.dtype).unsqueeze(0)
        slots = torch.topk(ranking, k=int(top_k), dim=-1).indices
        weights = scores.gather(-1, slots)
        if norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    else:
        values, slots = torch.topk(logits, k=int(top_k), dim=-1)
        if norm_topk_prob:
            weights = F.softmax(values, dim=-1)
        elif log_partition is not None:
            weights = torch.exp(values - log_partition.reshape(-1, 1).to(values.dtype))
        else:
            weights = F.softmax(logits, dim=-1).gather(-1, slots)
    if routed_scaling_factor != 1.0:
        weights = weights * routed_scaling_factor
    return weights, slots


class SharedExpertMixin:
    """Storage + forward for the always-on dense (shared) expert.

    The shared expert is NOT part of the routed pool: it sees every token, it is
    never removed and never factorised, and it does not enter the grouped matmul
    (one dense GEMM over all tokens beats a grouped one where every token picks
    the same expert). Blocks without one carry `shared_intermediate_size == 0`
    and `shared_expert_forward` returns None, so the call site costs one branch.

    Keeping it at full rank is deliberate: it is 1/257 of a Kimi-Linear layer's
    expert memory but carries every token, so factorising it would spread its
    error over the whole batch for almost no budget back.
    """

    def init_shared_experts(
        self,
        shared_intermediate_size: int,
        hidden_size: int,
        *,
        dtype: Optional[torch.dtype] = None,
        device=None,
    ) -> None:
        self.shared_intermediate_size = int(shared_intermediate_size)
        if not self.shared_intermediate_size:
            return
        S, H = self.shared_intermediate_size, int(hidden_size)
        for name, shape in (
            ("shared_gate", (S, H)), ("shared_up", (S, H)), ("shared_down", (H, S)),
        ):
            self.register_buffer(
                name, torch.zeros(*shape, dtype=dtype, device=device), persistent=True
            )

    @torch.no_grad()
    def load_shared_experts(self, source: nn.Module) -> bool:
        """Copy `source`'s shared expert in. False when there is nothing to copy."""
        weights = shared_expert_weights(source)
        if weights is None or not getattr(self, "shared_intermediate_size", 0):
            return False
        gate, up, down = weights
        for name, w in (("shared_gate", gate), ("shared_up", up), ("shared_down", down)):
            getattr(self, name).copy_(w.detach().to(getattr(self, name).device,
                                                    getattr(self, name).dtype))
        return True

    def shared_expert_forward(self, flat: torch.Tensor) -> Optional[torch.Tensor]:
        """`[T, H]` contribution of the shared expert, or None if the block has none."""
        if not getattr(self, "shared_intermediate_size", 0):
            return None
        gate = F.linear(flat, self.shared_gate.to(flat.dtype))
        up = F.linear(flat, self.shared_up.to(flat.dtype))
        return F.linear(F.silu(gate) * up, self.shared_down.to(flat.dtype))

    def shared_parameter_count(self) -> int:
        if not getattr(self, "shared_intermediate_size", 0):
            return 0
        return (self.shared_gate.numel() + self.shared_up.numel()
                + self.shared_down.numel())
