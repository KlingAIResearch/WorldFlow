import torch


def cuda_device(index: int = 0) -> torch.device:
    if not torch.cuda.is_available():
        raise ValueError("WorldFlow requires a CUDA GPU with BF16 support")
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(f"{device} does not support native BF16")
    return device
