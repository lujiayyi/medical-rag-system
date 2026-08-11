import torch
import logging

def get_optimal_device() -> str:
    """自动选择最优设备"""
    if torch.cuda.is_available():
        device = 'cuda'
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        logging.info(f"🚀 使用CUDA设备: {gpu_name} (共{gpu_count}个GPU)")
    elif torch.backends.mps.is_available():
        device = 'mps'
        logging.info("🚀 使用Apple MPS设备")
    else:
        device = 'cpu'
        logging.info("🚀 使用CPU设备")
    
    return device

def get_device_info() -> dict:
    """获取设备详细信息"""
    info = {
        "device": get_optimal_device(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    
    if torch.cuda.is_available():
        info.update({
            "cuda_version": torch.version.cuda,
            "gpu_count": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "gpu_memory": [torch.cuda.get_device_properties(i).total_memory / 1024**3 
                          for i in range(torch.cuda.device_count())]
        })
    
    return info

def optimize_torch_settings():
    """优化PyTorch设置"""
    torch.set_num_threads(4)
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    
    logging.info("✅ PyTorch设置已优化")