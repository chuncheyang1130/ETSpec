"""Where model weights live, and how every entry point finds them.

The MoE checkpoints are too large for the shared /home (1 TB, nearly full), so
they live on each compute node's local disk under one root::

    /tmp/scott306lr/hf/hub          Hugging Face hub cache (models only)
    /tmp/scott306lr/tokenizers      tokenizers we build from a checkpoint's data
    /tmp/scott306lr/ea              hidden-state caches (regenerable)

The root is the same on every node (override with ``ETSPEC_NODE_ROOT``), but its
contents are per node: a model must be fetched onto each node that runs it
(``python tools/fetch_model.py <repo>``). Datasets stay in the default shared
cache, so ``HF_HUB_CACHE`` is never set.

``resolve_model_path`` maps a hub id to its local snapshot: the node-local cache
first, then the default cache. The checkpoints in ``PINNED_REVISIONS`` are
resolved at that exact commit, and are never downloaded implicitly -- a missing
one raises instead of silently pulling ~60-100 GB into the default cache on
/home, or a newer revision than the one every recorded result used. Any other id
or a local path passes through to transformers unchanged.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

NODE_ROOT = Path(os.environ.get("ETSPEC_NODE_ROOT", "/tmp/scott306lr"))
MODEL_CACHE = NODE_ROOT / "hf" / "hub"
TOKENIZER_CACHE = NODE_ROOT / "tokenizers"

# The revision every recorded result was produced with.
PINNED_REVISIONS = {
    "Qwen/Qwen3-30B-A3B": "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
    "Qwen/Qwen3-30B-A3B-Instruct-2507": "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe",
    "google/gemma-4-26B-A4B-it": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    "moonshotai/Kimi-Linear-48B-A3B-Instruct": "e1df551a447157d4658b573f9a695d57658590e9",
    "deepseek-ai/DeepSeek-V2-Lite-Chat": "85864749cd611b4353ce1decdb286193298f64c7",
    # 2026-11-08: 110.5B / 12B active, ~221 GB bf16 -> needs 2x H200 (job 164693, DGX-H200-CN04)
    "zai-org/GLM-4.5-Air": "a24ceef6ce4f3536971efe9b778bdaa1bab18daa",
}


# `--device` / config `device` values that split one model over every visible GPU (passed
# to from_pretrained as its device_map), for models larger than one GPU -- GLM-4.5-Air
# (~221 GB bf16) on 2x H200. MoE blocks, their stacked/SVD replacements and moment
# accumulators all live on their own layer's device; Triton launches are guarded by the
# tensors' device; transformers 5 static caches allocate each layer where it runs.
MULTI_GPU_DEVICE_MAPS = ("auto", "balanced", "balanced_low_0", "sequential")


def is_multi_gpu(device) -> bool:
    return isinstance(device, str) and device in MULTI_GPU_DEVICE_MAPS


def device_map_for(device):
    """from_pretrained `device_map` for a device setting: a multi-GPU map name passes
    through, anything else puts the whole model on that one device."""
    return device if is_multi_gpu(device) else {"": device}


def input_device(model, device):
    """Where token ids go: the input embedding's device for a split model, else `device`."""
    if is_multi_gpu(device):
        return model.get_input_embeddings().weight.device
    return device


def consolidate_on_device(model, device):
    """Move a model that was loaded split over GPUs onto the single GPU `device`.

    For models that only need the split while they are loaded and compressed: GLM-4.5-Air
    is ~200 GiB in bf16, but its b25/b50 plans keep ~60/~106 GiB, which fits one H200.
    Running on one GPU allows torch.compile.

    Before moving, this drops accelerate's dispatch hooks and its warning wrappers around
    `.to()`/`.cuda()`. The hooks would otherwise keep sending each layer's activations to
    the GPU that layer was split onto. Compressed blocks re-point their tier views when
    moved (`Qwen3MoeHybridSVDBlock._apply`).

    Raises if the model does not fit in `device`'s free memory. The model is left
    unchanged in that case, so a plan that is too large fails loudly instead of OOMing
    halfway through the move."""
    import torch
    from accelerate.hooks import remove_hook_from_module

    target = torch.device(device)
    tensors = list(model.parameters()) + list(model.buffers())
    sources = {t.device for t in tensors if t.device.type == "cuda"}
    for src in sources:
        with torch.cuda.device(src):
            torch.cuda.empty_cache()
    moving = sum(t.numel() * t.element_size() for t in tensors if t.device != target)
    free, _ = torch.cuda.mem_get_info(target)
    if moving > free:
        raise RuntimeError(
            f"consolidate_device {device}: {moving / 2**30:.1f} GiB still to move but only "
            f"{free / 2**30:.1f} GiB free there; this model does not fit one GPU")
    remove_hook_from_module(model, recurse=True)
    for name in ("to", "cuda", "npu", "mlu", "sdaa", "musa", "xpu", "neuron"):
        model.__dict__.pop(name, None)            # accelerate's per-instance move wrappers
    if hasattr(model, "hf_device_map"):
        del model.hf_device_map
    model.to(target)
    for src in sources - {target}:
        with torch.cuda.device(src):
            torch.cuda.empty_cache()
    return model


def resolve_model_path(name_or_path: str) -> str:
    """Local snapshot directory for a hub id; local paths and unmanaged ids pass through."""
    name_or_path = str(name_or_path)
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub.constants import HF_HUB_CACHE

    revision = PINNED_REVISIONS.get(name_or_path)
    for cache_dir in (MODEL_CACHE, Path(HF_HUB_CACHE)):
        snapshot = _cached_snapshot(cache_dir, name_or_path, revision)
        if snapshot is not None:
            return snapshot
    if revision is not None:
        raise FileNotFoundError(
            f"{name_or_path}@{revision[:8]} is not on {socket.gethostname()} "
            f"(looked in {MODEL_CACHE} and the default cache). Fetch it onto this node with "
            f"`python tools/fetch_model.py {name_or_path}` inside a job."
        )
    return name_or_path


def _cached_snapshot(cache_dir: Path, repo_id: str, revision: str | None) -> str | None:
    """`<cache>/models--org--name/snapshots/<commit>` if it holds a config.

    Read straight from the hub cache layout rather than through
    `snapshot_download(local_files_only=True)`, which (huggingface_hub 2.x) rejects
    a snapshot that lacks any repo file -- README figures included.
    """
    repo = Path(cache_dir) / ("models--" + repo_id.replace("/", "--"))
    if revision is None:
        ref = repo / "refs" / "main"
        if not ref.is_file():
            return None
        revision = ref.read_text().strip()
    snapshot = repo / "snapshots" / revision
    return str(snapshot) if (snapshot / "config.json").is_file() else None


def load_tokenizer(name_or_path: str, **kwargs):
    """`AutoTokenizer.from_pretrained` on the resolved path, except for checkpoints
    whose tokenizer only ships as remote code (Kimi's tiktoken wrapper), which are
    rebuilt natively from the checkpoint's own data -- see `_kimi_tiktoken_tokenizer`."""
    path = resolve_model_path(name_or_path)
    if _is_kimi_tiktoken(path):
        return _kimi_tiktoken_tokenizer(path)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, **kwargs)


# --------------------------------------------------------------------------- Kimi
# `tokenization_kimi.TikTokenTokenizer.pat_str`, verbatim. The class is a thin
# wrapper over `tiktoken.Encoding(pat_str, mergeable_ranks=tiktoken.model,
# special_tokens)` with an identity pre-tokenizer and no BOS/EOS insertion, so a
# fast tokenizer built from the same three pieces encodes identically
# (tests/test_kimi_tokenizer.py checks it against tiktoken itself).
_KIMI_PATTERN = "|".join([
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
])
_KIMI_RESERVED_SPECIAL_TOKENS = 256


def _tokenizer_config(path: str) -> dict:
    config = Path(path) / "tokenizer_config.json"
    return json.loads(config.read_text()) if config.is_file() else {}


def _is_kimi_tiktoken(path: str) -> bool:
    return (
        os.path.isdir(path)
        and (Path(path) / "tiktoken.model").is_file()
        and not (Path(path) / "tokenizer.json").is_file()
        and _tokenizer_config(path).get("tokenizer_class") == "TikTokenTokenizer"
    )


def kimi_special_tokens(path: str) -> dict[str, int]:
    """Kimi's special-token table: every id from the end of the BPE ranks onward,
    named by `added_tokens_decoder` or `<|reserved_token_{id}|>` (its own rule)."""
    from tiktoken.load import load_tiktoken_bpe

    num_base = len(load_tiktoken_bpe(str(Path(path) / "tiktoken.model")))
    named = {
        int(i): entry["content"]
        for i, entry in _tokenizer_config(path).get("added_tokens_decoder", {}).items()
    }
    return {
        named.get(i, f"<|reserved_token_{i}|>"): i
        for i in range(num_base, num_base + _KIMI_RESERVED_SPECIAL_TOKENS + 2)
    }


def _kimi_tiktoken_tokenizer(path: str):
    """A native fast tokenizer equivalent to Kimi's remote TikTokenTokenizer, built
    once per snapshot and cached under TOKENIZER_CACHE."""
    from transformers import PreTrainedTokenizerFast

    snapshot = Path(path)
    cache = TOKENIZER_CACHE / f"{snapshot.parent.parent.name}--{snapshot.name}"
    if (cache / "tokenizer.json").is_file():
        return PreTrainedTokenizerFast.from_pretrained(str(cache))

    from transformers.convert_slow_tokenizer import TikTokenConverter

    specials = kimi_special_tokens(path)
    ordered = sorted(specials, key=specials.get)
    backend = TikTokenConverter(
        vocab_file=str(snapshot / "tiktoken.model"),
        pattern=_KIMI_PATTERN,
        extra_special_tokens=ordered,
    ).converted()
    misplaced = [t for t in ordered if backend.token_to_id(t) != specials[t]]
    if misplaced:
        raise ValueError(f"special tokens landed on the wrong ids: {misplaced[:5]}")

    config = _tokenizer_config(path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=config.get("bos_token", "[BOS]"),
        eos_token=config.get("eos_token", "[EOS]"),
        unk_token=config.get("unk_token", "[UNK]"),
        pad_token=config.get("pad_token", "[PAD]"),
        additional_special_tokens=config.get("additional_special_tokens", []),
        clean_up_tokenization_spaces=False,
    )
    template = snapshot / "chat_template.jinja"
    if template.is_file():
        tokenizer.chat_template = template.read_text()
    staging = cache.with_name(f"{cache.name}.tmp{os.getpid()}")
    tokenizer.save_pretrained(str(staging))
    try:
        staging.rename(cache)                       # atomic; another process may have won
    except OSError:
        import shutil
        shutil.rmtree(staging, ignore_errors=True)
    return tokenizer
