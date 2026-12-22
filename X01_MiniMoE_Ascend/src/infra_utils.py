import time
import torch
try:
    import torch_npu
    HAS_NPU = torch.npu.is_available()
except ImportError:
    HAS_NPU = False

def get_device():
    if HAS_NPU:
        return torch.device("npu:0")
    elif torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

def sync_device():
    if HAS_NPU:
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()

def reset_peak_memory():
    if HAS_NPU:
        torch.npu.reset_peak_memory_stats()
    elif torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def get_peak_memory_mb():
    if HAS_NPU:
        return torch.npu.max_memory_allocated() / (1024 ** 2)
    elif torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0

def print_memory_ledger(model, optimizer_states_bytes_per_param=12, dtype_bytes=2):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weight_mb = total_params * dtype_bytes / (1024 ** 2)
    grad_mb = trainable_params * dtype_bytes / (1024 ** 2)
    opt_mb = trainable_params * optimizer_states_bytes_per_param / (1024 ** 2)
    static_total_mb = weight_mb + grad_mb + opt_mb
    actual_peak_mb = get_peak_memory_mb()
    activation_est_mb = max(0.0, actual_peak_mb - static_total_mb)

    print("\n" + "=" * 62)
    print(f"📊 [Hugging-Infra 显存账本] 总参数量: {total_params / 1e6:.2f} M")
    print("-" * 62)
    print(f"  1. 模型权重 (BF16, 2B/param)        : {weight_mb:8.2f} MB")
    print(f"  2. 参数梯度 (BF16, 2B/param)        : {grad_mb:8.2f} MB")
    print(f"  3. AdamW状态 (FP32主权重+m+v, 12B)  : {opt_mb:8.2f} MB")
    print(f"  -> 理论静态显存合计                  : {static_total_mb:8.2f} MB")
    print(f"  4. 实测峰值显存 (HBM Peak)          : {actual_peak_mb:8.2f} MB")
    print(f"  -> 动态激活值 + 算子工作区估算       : {activation_est_mb:8.2f} MB")
    print("=" * 62 + "\n")
    return {"total_params_m": total_params / 1e6, "static_mb": static_total_mb, "peak_mb": actual_peak_mb}
