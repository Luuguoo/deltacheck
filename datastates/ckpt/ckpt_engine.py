from datastates.ckpt.src import handle as datastates_handle
import torch
import time
import sys
import os
sys.path.append('/home/lg/datastates/datastates/utils')
from datastates_logger import get_logger

# CkptEngine 类，用于管理一个 C++ 端实现的检查点引擎
class CkptEngine:
    def __init__(self, host_cache_size, gpu_device_id, rank) -> None:
        try:
            self.ckpt_engine = datastates_handle(host_cache_size, gpu_device_id, rank)
            self.logger = get_logger(__name__)
            self.last_ckpt_version = -1
        except Exception as exc:
            print(f"[DataStates.ckpt][ERROR] Got exception during DataStates init {exc}")
            sys.exit(-1)

    # 该函数接收一个包含待检查点张量的元组列表。
    # 每个元组包含：版本号（version）、torch.Tensor 对象、文件偏移量（file offset）和路径（path）
    def async_save(self, tensors: list[tuple[int, torch.Tensor, int, str]]):
        try:
            for t in tensors:
                version, tensor, file_offset, path = t
                if isinstance(tensor, bytes):
                    tensor_bytes = len(tensor)
                elif isinstance(tensor, torch.Tensor):
                    tensor_bytes = tensor.numel() * tensor.element_size()
                else:
                    raise TypeError(f"Unsupported tensor type: {type(tensor)}")
                assert tensor_bytes > 0, "Tensor size should be > 0"
                self.ckpt_engine.ckpt_tensor(version, tensor, tensor_bytes, file_offset, path)
        except Exception as exc:
            self.logger.error(f"[DataStates.ckpt][ERROR][async_save] {exc}")
            sys.exit(-1)
    # 从文件系统加载张量列表
    def load(self, tensors: list[tuple[int, torch.Tensor, int, str]]):
        try:
            for t in tensors:
                version, tensor, file_offset, path = t
                if isinstance(tensor, torch.Tensor):
                    file_size = os.path.getsize(path)
                    tensor_bytes = tensor.numel() * tensor.element_size()
                    assert tensor_bytes > 0, "Tensor size should be > 0"
                    assert file_offset + tensor_bytes <= file_size, f"Tensor at offset {file_offset} overflows file size {file_size}"
                elif isinstance(tensor, bytes):
                    tensor_bytes = len(tensor)
                    assert tensor_bytes > 0, "Tensor size should be > 0"
                else:
                    raise TypeError(f"Unsupported tensor type: {type(tensor)}")
                self.ckpt_engine.restore_tensor(version, tensor, tensor_bytes, file_offset, path)
                self.logger.info(f"[Datastates.ckpt] Restored tensor {tensor_bytes} from {file_offset}")
        except Exception as exc:
            self.logger.error(f"[DataStates.ckpt][ERROR][load] {exc}")
            sys.exit(-1)
    
    def commit(self, tag):
        self.wait()
        self.logger.info(f"[DataStates.ckpt] Checkpoint {tag} is ready now!")
        self.last_ckpt_version += 1
        return True

    def wait(self):
        try:
            self.ckpt_engine.wait()
        except Exception as exc:
            self.logger.error(f"[DataStates.ckpt][ERROR] From wait, generated exception: {exc}")
            sys.exit(-1)
    
    def __del__(self):
        return self.ckpt_engine.shutdown()
