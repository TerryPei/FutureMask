import torch
print(torch.cuda.is_available())  # Should return True if CUDA is available

import torch.distributed as dist

try:
    dist.init_process_group(backend='nccl')
    print("NCCL is available")
except Exception as e:
    print(f"NCCL is not available: {e}")
finally:
    dist.destroy_process_group()


print(torch.version.cuda)  # Check the CUDA version PyTorch is using
