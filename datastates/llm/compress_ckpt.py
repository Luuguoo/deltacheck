
import zfp
import numpy as np
import torch

class CompressCkpt:
    def __init__(self, compression_level: int = 4):
        self.compression_level = compression_level

    def compress_tensor(self, tensor: torch.Tensor) -> bytes:
        """Compress a tensor using zfp."""
        tensor_np = tensor.cpu().numpy()
        compressed = zfp.compress(tensor_np, tolerance=1e-5, parallel=True)
        return compressed

    def decompress_tensor(self, compressed_data: bytes, shape: tuple, dtype: np.dtype) -> torch.Tensor:
        """Decompress data back to a tensor."""
        decompressed_np = zfp.decompress(compressed_data, shape=shape, dtype=dtype)
        return torch.from_numpy(decompressed_np)