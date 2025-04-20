import torch
from concurrent.futures import ThreadPoolExecutor
import time
from collections import OrderedDict, deque
import sys
import os
from typing import Union
import pickle
import json
import ctypes
import numpy as np
sys.path.append('/home/lg/datastates/datastates/ckpt')
from ckpt_engine import CkptEngine
sys.path.append('/home/lg/datastates/datastates/llm')
from helper import parse_config, get_checkpoint_version, HOST_CACHE_SIZE, CKPT_PARSER_THREADS
sys.path.append('/home/lg/datastates/datastates/utils')
from datastates_logger import get_logger

# 引入 CompressCkpt 用于压缩和解压缩
from compress_ckpt import CompressCkpt

SIZE_UINT64 = ctypes.sizeof(ctypes.c_uint64)
KEY_SEPARATOR = "|"

class Checkpointing:
    def __init__(self, runtime_config={}, rank=0) -> None:
        self.executor = None # 初始化 executor
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("[DataStates.llm] CUDA is not available. Make sure CUDA drivers are installed and GPU is accessible.")
            # 初始化各个配置项
            self.rank           = int(rank)
            datastates_config   = parse_config(runtime_config)
            host_cache_size     = int(datastates_config[HOST_CACHE_SIZE]*(1<<30))       # From GB to Bytes
            cuda_device         = int(torch.cuda.current_device())
            concurrent_parser_threads = int(datastates_config[CKPT_PARSER_THREADS])
            self.ckpt_engine = CkptEngine(host_cache_size, cuda_device, self.rank)  # 初始化检查点引擎   
            self.executor = ThreadPoolExecutor(max_workers=concurrent_parser_threads)
            self.logger = get_logger(__name__)
            self.last_ckpt_version = -1
            # 初始化 CompressCkpt 用于压缩
            self.cckpt = CompressCkpt(compression_level=4)

        except Exception as exc:
            print(f"[DataStates.llm][ERROR] Got exception during DataStates init {exc}")
            sys.exit(-1)

    # 后台保存检查点
    def save_background(self, state_dict: Union[dict, OrderedDict], path: str):
        try:
            #sys.path.append('/home/lg/datastates-llm/datastates/llm')
            from helper import parse_config, get_checkpoint_version, HOST_CACHE_SIZE, CKPT_PARSER_THREADS
            version = get_checkpoint_version(path, self.last_ckpt_version)
            header = {}    # 保存元数据
            async_copies = {}   # 用于异步保存的张量信息
            _start_tensor_offset = 0
            _end_tensor_offset = 0
            # 解析状态字典
            def _parse_state(key, data):
                nonlocal _start_tensor_offset, _end_tensor_offset
                try:
                    if torch.is_tensor(data): # and data.device.type == 'cuda':
                        # 修复dtype处理
                        dtype_str = str(data.dtype).replace("torch.", "")  # 将 "torch.float16" 转换为 "float16"
                        # 对张量进行压缩
                        compressed_data = self.cckpt.compress_tensor(data)
                        tensor_size = len(compressed_data)  # 使用压缩后数据的大小
                        # tensor_size = data.numel()*data.element_size()
                        _end_tensor_offset += tensor_size
                        header[key] = {
                            "dtype": str(data.dtype),                       # JSON 无法将 torch.Size() 类型序列化为字符串
                            "shape": tuple(data.shape),
                            "data_offsets": [_start_tensor_offset, _end_tensor_offset],
                            "compressed": True  # 标记数据已压缩
                        }
                        data = data.contiguous()
                        async_copies[key] = {
                            #"tensor": data,
                            "tensor": compressed_data,  # 存储压缩后的数据
                            "file_offset": _start_tensor_offset
                        }
                        _start_tensor_offset = _end_tensor_offset
                        #snapshot = f"TENSOR{KEY_SEPARATOR}{key}"
                        snapshot = f"COMPRESSED_TENSOR{KEY_SEPARATOR}{key}"  # 修改标记以表明是压缩数据
                    elif isinstance(data, list):
                        snapshot = [None]*len(data)
                        for (idx, ele) in enumerate(data):
                            new_key = f"{key}{KEY_SEPARATOR}{idx}" if len(key) else f"{idx}"
                            snapshot[idx] = _parse_state(new_key, ele)
                    elif isinstance(data, (dict, OrderedDict)):
                        snapshot = {}
                        for (k, v) in data.items():
                            new_key = f"{key}{KEY_SEPARATOR}{k}" if len(key) else f"{k}"
                            snapshot[k] = _parse_state(new_key, v)
                    else:
                        snapshot = data
                    return snapshot
                except Exception as exc:
                    raise Exception(f"[DataStates.llm][ERROR] Cannot parse {key}, exception: {exc}, data is {data}")

            lean_state_dict = _parse_state("", state_dict)
            lean_state_dict = pickle.dumps(lean_state_dict, protocol=pickle.HIGHEST_PROTOCOL)
            _end_tensor_offset += len(lean_state_dict)
            header.update({"datastates_metadata": {"data_offsets": [_start_tensor_offset, _end_tensor_offset]}})
            header = json.dumps(header).encode("utf-8")
            header_size = len(header).to_bytes(SIZE_UINT64, 'little')   # 强制头大小为8字节
            metadata_size = len(header_size) + len(header)
            
            # 启动异步复制
            async_ckpt_list = []
            for _, v in async_copies.items():
                v["file_offset"] += metadata_size
                async_ckpt_list.append((version, v["tensor"], v["file_offset"], path))
            self.ckpt_engine.async_save(async_ckpt_list)

            with open(path, 'wb') as f:
                f.seek(0)
                f.write(header_size)
                f.write(header)
                # 将精简后的状态字典写入文件的末尾
                f.seek(_start_tensor_offset+metadata_size)
                f.write(lean_state_dict)           
            
            return None
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] From DataStates save_background, generated exception: {exc}")
            sys.exit(-1)

    # 保存检查点
    def save(self, state_dict, path: str):
        try:
            if not isinstance(state_dict, (dict, OrderedDict)):
                raise Exception(f"[DataStates.llm] state_dict given to checkpoint must be dictionary. Passed {type(state_dict)} instead for {path}.")
            self.logger.info(f"[Rank {self.rank}] Saving model checkpoint: {path}")
            self.executor.submit(self.save_background, state_dict, path)
            # self.save_background(state_dict, path)
            return True
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] Could not save {path}, exception: {exc}, data: {state_dict}")
            sys.exit(-1)

    # 加载检查点         
    def load(self, path: str, map_location=None):
        try:
            version = get_checkpoint_version(path, self.last_ckpt_version)
            f = open(path, 'rb')
            f.seek(0)
            header_size_bytes = f.read(SIZE_UINT64)
            header_size = int.from_bytes(header_size_bytes, 'little')
            metadata_size = header_size + SIZE_UINT64
            header = json.loads(f.read(header_size))
            [start_offset, end_offset] = np.add(header["datastates_metadata"]["data_offsets"], metadata_size)
            del header["datastates_metadata"]
            f.seek(start_offset)
            data = pickle.loads(f.read(end_offset - start_offset))

            try:
                for k, v in header.items():
                    split_k = deque(k.split(KEY_SEPARATOR))
                    dtype = v["dtype"]
                    # 修复dtpye映射
                    dtype_map = {
                        "float16": np.float16,
                        "float32": np.float32,
                        "float64": np.float64,
                        "int8": np.int8,
                        "int16": np.int16,
                        "int32": np.int32,
                        "int64": np.int64
                    }
                    np_dtype = dtype_map.get(dtype, None)
                    if np_dtype is None:
                        raise Exception(f"[DataStates.llm] Unknown dtype: {dtype}")
                    #if dtype.startswith("torch"):
                    #    dtype = dtype.replace('torch.', '')
                    shape = v["shape"]
                    [start_offset, end_offset] = np.add(v["data_offsets"], metadata_size)
                    compressed = v.get("compressed", False)  # 检查是否压缩

                    pre_dest = data
                    dest = data
                    while len(split_k):
                        sub_k = split_k.popleft()
                        if sub_k.isdigit():
                            sub_k = int(sub_k)
                        pre_dest = dest
                        dest = dest[sub_k]
                    if compressed:  # 处理压缩数据
                        if dest != f"COMPRESSED_TENSOR{KEY_SEPARATOR}{k}":
                            raise Exception(f"[DataStates.llm] The key in header {k} does not match key at location {dest}")
                        f.seek(start_offset)
                        compressed_data = f.read(end_offset - start_offset)
                        tensor_restored = self.cckpt.decompress_tensor(compressed_data, shape, getattr(np, dtype))  # 解压数据
                        pre_dest[sub_k] = tensor_restored
                    else:
                        # Handle non-compressed tensors if needed
                        pass
            except Exception as exc:
                raise Exception(f"[DataStates.llm] Got error with tensor loading {dtype}, {shape}, {exc}")
            self.logger.info(f"[DataStates.llm] Loaded checkpoint from {path}.")
            return data
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] Could not load {path}, exception: {exc}")
            sys.exit(-1)

    # 提交检查点
    def commit(self, tag):
        self.wait()
        self.logger.info(f"[DataStates.llm] Checkpoint {tag} is ready now!")
        self.last_ckpt_version += 1
        return True
    # 等待所有检查点保存完成
    def wait(self):
        try:
            t = time.time()
            self.ckpt_engine.wait()
            # self.logger.info(f"[DataStates.llm] Wait time in checkpointing engine {time.time()-t}")
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] From wait, generated exception: {exc}")
            sys.exit(-1)
        return 
    
    def __del__(self):
        if self.executor:
            self.executor.shutdown(True)
