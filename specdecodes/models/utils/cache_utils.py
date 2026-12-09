import inspect
from typing import List, Optional
import torch
from transformers.cache_utils import Cache, DynamicCache, StaticCache, StaticLayer
from transformers.configuration_utils import PretrainedConfig

# transformers >= 5 reworked static layers: `lazy_initialization(key, value)` sizes the
# value buffer from the value tensor itself, and each layer keeps its own write counter
# (`cumulative_length`) that `update` writes at -- ignoring any cache_position passed in --
# and `get_seq_length` reads. Clearing only keys/values on reset would leave that counter
# stale, so every sample after the first would write at the wrong positions.
_TF5_STATIC_LAYERS = "value_states" in inspect.signature(StaticLayer.lazy_initialization).parameters

def create_kv_cache(
    cache_implementation: str = "dynamic",
    max_cache_len: Optional[int] = None,
    max_batch_size: Optional[int] = None,
    config: Optional[PretrainedConfig] = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | str = "float16",
):
    """Create a KV-cache wrapper used by generators.

    Returns:
        KVManager wrapping the underlying HF cache.
    """
    if isinstance(dtype, str):
        if not hasattr(torch, dtype):
            raise ValueError(f"Unsupported dtype string: {dtype}")
        dtype = getattr(torch, dtype)

    if cache_implementation == "dynamic":
        cache = TreeDynamicCache(config)
    elif cache_implementation == "static":
        if config is None:
            raise ValueError("config must be provided for static cache")
        cache = TreeStaticCache(
            config=config,
            max_cache_len=max_cache_len,
            max_batch_size=max_batch_size,
            device=device,
            dtype=dtype,
        )
    else:
        raise ValueError(f"Unsupported cache_implementation: {cache_implementation}")
        
    return KVManager(cache)
        
class KVManager:
    def __init__(self, cache: Cache):
        self.cache = cache
        self.seq_len = 0
        
    def get_seq_length(self) -> int:
        return self.seq_len
    
    def crop(self, start: int, end: Optional[int] = None, dim: int = 2) -> None:
        if end is None:
            end = self.get_seq_length()
            
        self.cache.crop(start, end, dim)
    
    def reorder_cache_with_offset(self, beam_idx: torch.LongTensor, new_chunk_len=1, offset=0, dim=0):
        self.cache.reorder_cache_with_offset(beam_idx, new_chunk_len, offset, dim)
    
    def reset(self):
        self.cache.reset()
        self.seq_len = 0

def _has_linear_attention(config: Optional[PretrainedConfig]) -> bool:
    if config is None:
        return False
    layer_types = getattr(config.get_text_config(decoder=True), "layer_types", None) or ()
    return "linear_attention" in layer_types


class TreeDynamicCache(DynamicCache):
    def __init__(self, config: Optional[PretrainedConfig] = None) -> None:
        # A config-less DynamicCache grows plain attention layers lazily, which cannot
        # hold linear-attention (Kimi-Linear KDA) conv/recurrent state, so those models
        # get their layer types up front. Every other model keeps the lazy layers the
        # shipped calibrations were made with (a config would, e.g., turn Gemma's
        # sliding layers into windowed caches).
        super().__init__(config=config if _has_linear_attention(config) else None)
        
    def crop(self, start: int, end: Optional[int] = None, dim: int = 2) -> None:
        """Crop the past key/values up to a new `max_length` (negative removes from the end)."""
        if end is not None:
            if start < 0:
                start = end - abs(start)

        self._seen_tokens = start
        for i in range(len(self.layers)):
            if self.layers[i].keys is not None and self.layers[i].values is not None:
                self.layers[i].keys = self.layers[i].keys[..., :start, :]
                self.layers[i].values = self.layers[i].values[..., :start, :]
                # self.key_cache[i] = self.key_cache[i][..., :start, :]
                # self.value_cache[i] = self.value_cache[i][..., :start, :]
                
    def reorder_cache(self, beam_idx: torch.LongTensor, dim=0):
        """Reorder cache for beam search (classic approach)."""
        for i in range(len(self.layers)):
            dev = self.layers[i].keys.device
            self.layers[i].keys = self.layers[i].keys.index_select(dim, beam_idx.to(dev))
            self.layers[i].values = self.layers[i].values.index_select(dim, beam_idx.to(dev))

    def reorder_cache_with_offset(self, beam_idx: torch.LongTensor, new_chunk_len=1, offset=0, dim=0):
        """
        Reorder the cache for beam search with an offset. 
        [:offset] remain unchanged; [offset:] is reordered.
        """
        # Build the full reorder indices
        full_beam_idx = torch.cat(
            [torch.arange(offset, device=beam_idx.device), beam_idx + offset], dim=0
        )
        beam_idx_device_cache = {}

        for i in range(len(self.layers)):
            dev = self.key_cache[i].device
            if dev not in beam_idx_device_cache:
                beam_idx_device_cache[dev] = full_beam_idx.to(dev)
            r_idx = beam_idx_device_cache[dev]
            
            # self.key_cache[i] = self.key_cache[i].index_select(dim, r_idx)
            # self.value_cache[i] = self.value_cache[i].index_select(dim, r_idx)
            
            self.layers[i].keys = self.layers[i].keys.index_select(dim, r_idx)
            self.layers[i].values = self.layers[i].values.index_select(dim, r_idx)
            
    def reset(self):
        """Resets the cache."""
        self._seen_tokens = 0  # Used in `generate` to keep tally of how many tokens the cache has seen
        # self.key_cache: List[torch.Tensor] = []
        # self.value_cache: List[torch.Tensor] = []
        
        for i in range(len(self.layers)):
            self.layers[i].keys = torch.tensor([], dtype=self.layers[i].dtype, device=self.layers[i].device)
            self.layers[i].values = torch.tensor([], dtype=self.layers[i].dtype, device=self.layers[i].device)


class TreeStaticCache(StaticCache):
    def __init__(
        self,
        config: PretrainedConfig,
        max_cache_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        max_batch_size: Optional[int] = None,
    ) -> None:
        if _TF5_STATIC_LAYERS:
            # v5 layers allocate lazily from the first update (device, dtype, batch),
            # so the extra arguments do not apply.
            super().__init__(config=config, max_cache_len=max_cache_len)
            return
        super().__init__(
            config=config,
            max_cache_len=max_cache_len,
            device=device,
            dtype=dtype,
            max_batch_size=max_batch_size,
        )
    
    def reset(self):
        """Resets the cache values while preserving the objects"""
        if _TF5_STATIC_LAYERS:
            # Each layer's own reset also clears its write counter(s), in place.
            for layer in self.layers:
                layer.reset()
            return
        for layer_idx in range(len(self.layers)):
            # In-place ops prevent breaking the static address
            self.layers[layer_idx].keys.zero_()
            self.layers[layer_idx].values.zero_()

    def crop(self, start: int, end: Optional[int] = None, dim: int = 2) -> None:
        """
        Crop past key/values in [start : end] (along dimension 2).
        Negative start is counted from the end.
        Zero out tokens in the specified range.
        """
        if _TF5_STATIC_LAYERS:
            # Only the speculative generators crop. Under v5 a crop would also have to
            # rewind each layer's write counter (and a sliding layer's ring buffer); fail
            # loudly rather than silently write at the wrong positions.
            raise NotImplementedError("TreeStaticCache.crop is not ported to transformers >= 5")
        if end is None:
            end = self.get_seq_length()
        if start < 0:
            start = end + start
        if end <= start:
            return

        # Group (k, v) pairs by device.
        device_groups = {}
        # for k, v in zip(self.key_cache, self.value_cache):
        #     device_groups.setdefault(k.device, []).append((k, v))
        for layer in self.layers:
            device_groups.setdefault(layer.keys.device, []).append((layer.keys, layer.values))
        for dev, kv_list in device_groups.items():
            # For non‑MPS devices, use index_fill_ along dim 2.
            if dev.type != 'mps':
                idx = torch.arange(start, end, device=dev)
                for k, v in kv_list:
                    k.index_fill_(dim, idx, 0)
                    v.index_fill_(dim, idx, 0)
            else:
                # For MPS, use slicing.
                for k, v in kv_list:
                    k[:, :, start:end] = 0
                    v[:, :, start:end] = 0

    def reorder_cache_with_offset(
        self,
        beam_idx: torch.LongTensor,
        new_chunk_len: int = 1,
        offset: int = 0,
        dim: int = 0,
    ) -> None:
        """
        Reorder the slice [offset : offset + new_chunk_len] of each key/value cache
        according to the order specified by beam_idx, then zero out any leftover positions.
        The update is performed in batch for all layers on a device so that the underlying
        tensor objects (their memory pointers) remain unchanged—a requirement for CUDA graphs.
        
        Parameters:
          beam_idx (LongTensor): 1D tensor of indices indicating the new ordering.
          new_chunk_len (int): The new length of the updated slice.
          offset (int): The starting offset along dimension `dim` to update.
          dim (int): The dimension along which the update occurs.
        """
        slice_len = beam_idx.size(0)
        # Group cache indices by device.
        dev_groups = {}
        # for i, (k, _) in enumerate(zip(self.key_cache, self.value_cache)):
        #     dev_groups.setdefault(k.device, []).append(i)
        for i in range(len(self.layers)):
            dev_groups.setdefault(self.layers[i].keys.device, []).append(i)
        
        # Process each device group.
        for dev, indices in dev_groups.items():
            # Ensure beam_idx is on the correct device.
            b_idx = beam_idx.to(dev)
            reorder_src = offset + b_idx
            reorder_dest = offset + torch.arange(slice_len, device=dev)
            
            # Stack the caches for this device.
            k_cat = torch.stack([self.layers[i].keys for i in indices], dim=0)
            v_cat = torch.stack([self.layers[i].values for i in indices], dim=0)
            # Batched update along dimension `dim`
            k_cat.index_copy_(dim+1, reorder_dest, k_cat.index_select(dim+1, reorder_src))
            v_cat.index_copy_(dim+1, reorder_dest, v_cat.index_select(dim+1, reorder_src))
            
            # Scatter the updated results back.
            for j, i in enumerate(indices):
                self.layers[i].keys.copy_(k_cat[j])
                self.layers[i].values.copy_(v_cat[j])