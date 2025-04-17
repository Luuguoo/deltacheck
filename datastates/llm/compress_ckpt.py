
import zfpy
import numpy as np
import torch

class CompressCkpt:
    def __init__(self, compression_level: int = 4):
        self.compression_level = compression_level

    def compress_tensor(self, tensor: torch.Tensor) -> bytes:
        """Compress a tensor using zfp."""
        tensor_np = tensor.cpu().numpy()
        compressed = zfpy.compress_numpy(tensor_np, tolerance=0, write_header=True)
        return compressed

    def decompress_tensor(self, compressed_data: bytes) -> torch.Tensor:
        """Decompress data back to a tensor."""
        decompressed_np = zfpy.decompress_numpy(compressed_data)
        return torch.from_numpy(decompressed_np)

# 创建样本张量
tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
compressor = CompressCkpt()

# 压缩
compressed_data = compressor.compress_tensor(tensor)

# 解压
decompressed_tensor = compressor.decompress_tensor(compressed_data)

# 检查是否相等
assert torch.allclose(tensor, decompressed_tensor), "解压失败"
print("压缩和解压成功。")
