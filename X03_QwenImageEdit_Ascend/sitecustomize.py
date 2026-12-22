import sys, types, typing, torch
try:
    import torch_npu
except ImportError:
    pass

# 1. PyTorch 2.4 -> 2.6+ torch.accelerator shim pointing to Ascend NPU
if not hasattr(torch, "accelerator"):
    class _AscendAcceleratorShim:
        def is_available(self):
            return hasattr(torch, "npu") and torch.npu.is_available()
        def current_accelerator(self, check_available=False):
            if self.is_available():
                return torch.device("npu")
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        def device_count(self):
            return torch.npu.device_count() if self.is_available() else 0
        def empty_cache(self):
            if self.is_available():
                torch.npu.empty_cache()
        def synchronize(self, device=None):
            if self.is_available():
                torch.npu.synchronize(device)
    torch.accelerator = _AscendAcceleratorShim()

# 2. PyTorch 2.4 torch.library.custom_op PEP-563 string annotation & UnionType shim
if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    _orig_custom_op = torch.library.custom_op
    def _convert_union(t):
        if isinstance(t, types.UnionType):
            return typing.Union[tuple(_convert_union(a) for a in t.__args__)]
        if hasattr(t, "__origin__") and t.__origin__ in (tuple, list, typing.Sequence, typing.List, typing.Tuple):
            args = tuple(_convert_union(a) for a in getattr(t, "__args__", ()))
            if t.__origin__ is tuple and args:
                return typing.Tuple[args]
            if t.__origin__ is list and args:
                return typing.List[args[0]]
        return t
    def _patched_custom_op(name, fn=None, /, *, mutates_args, device_types=None, schema=None):
        def _resolve_fn(f):
            if getattr(f, "__annotations__", None):
                ns = dict(getattr(f, "__globals__", {}))
                ns.update({"torch": torch, "Optional": typing.Optional, "List": typing.List, "Sequence": typing.Sequence, "Tuple": typing.Tuple, "Union": typing.Union})
                new_ann = {}
                for k, v in f.__annotations__.items():
                    if isinstance(v, str):
                        try:
                            v = eval(v, ns)
                        except Exception:
                            pass
                    new_ann[k] = _convert_union(v)
                f.__annotations__ = new_ann
            return f
        if fn is not None:
            return _orig_custom_op(name, _resolve_fn(fn), mutates_args=mutates_args, device_types=device_types, schema=schema)
        def _dec(f):
            return _orig_custom_op(name, _resolve_fn(f), mutates_args=mutates_args, device_types=device_types, schema=schema)
        return _dec
    torch.library.custom_op = _patched_custom_op

# 3. PyTorch 2.4 -> 2.5+ F.scaled_dot_product_attention enable_gqa shim
import torch.nn.functional as _F
_orig_sdpa = _F.scaled_dot_product_attention
def _patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if enable_gqa and query.shape[1] != key.shape[1]:
        n_rep = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(n_rep, dim=1)
        value = value.repeat_interleave(n_rep, dim=1)
    kwargs = {"attn_mask": attn_mask, "dropout_p": dropout_p, "is_causal": is_causal}
    if scale is not None:
        kwargs["scale"] = scale
    return _orig_sdpa(query, key, value, **kwargs)
_F.scaled_dot_product_attention = _patched_sdpa

# 4. Ascend CANN 8.0.RC3 nearest-exact upsample fallback (bit-exact CPU offload <5ms)
_orig_interpolate = _F.interpolate
def _patched_interpolate(input, size=None, scale_factor=None, mode='nearest', align_corners=None, recompute_scale_factor=None, antialias=False):
    if mode == 'nearest-exact' and input.device.type == 'npu':
        return _orig_interpolate(
            input.cpu(), size=size, scale_factor=scale_factor, mode=mode,
            align_corners=align_corners, recompute_scale_factor=recompute_scale_factor, antialias=antialias
        ).to(input.device)
    return _orig_interpolate(
        input, size=size, scale_factor=scale_factor, mode=mode,
        align_corners=align_corners, recompute_scale_factor=recompute_scale_factor, antialias=antialias
    )
_F.interpolate = _patched_interpolate
