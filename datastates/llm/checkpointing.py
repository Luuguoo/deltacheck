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

SIZE_UINT64 = ctypes.sizeof(ctypes.c_uint64)
KEY_SEPARATOR = "|"

class Checkpointing:
    def __init__(self, runtime_config={}, rank=0) -> None:
        self.executor = None  # 初始化线程池执行器
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("[DataStates.llm] CUDA is not available. Make sure CUDA drivers are installed and GPU is accessible.")
            # 初始化配置和检查点引擎
            self.rank = int(rank)
            datastates_config = parse_config(runtime_config)
            host_cache_size = int(datastates_config[HOST_CACHE_SIZE]*(1<<30))  # 从GB转换为字节
            cuda_device = int(torch.cuda.current_device())
            concurrent_parser_threads = int(datastates_config[CKPT_PARSER_THREADS])
            self.ckpt_engine = CkptEngine(host_cache_size, cuda_device, self.rank)
            self.executor = ThreadPoolExecutor(max_workers=concurrent_parser_threads)
            self.logger = get_logger(__name__)
            self.last_ckpt_version = -1
            self.first_ckpt_path = None  #添加记录首次检查点的路径

        except Exception as exc:
            print(f"[DataStates.llm][ERROR] Got exception during DataStates init {exc}")
            sys.exit(-1)

    # 后台保存检查点
    def save_background(self, state_dict: Union[dict, OrderedDict], path: str):
        try:
            from helper import parse_config, get_checkpoint_version, HOST_CACHE_SIZE, CKPT_PARSER_THREADS
            version = get_checkpoint_version(path, self.last_ckpt_version)
            
            header = {}  # 保存元数据
            async_copies = {}  # 用于异步保存的张量信息
            _start_tensor_offset = 0
            _end_tensor_offset = 0

            # 判断是否是首次检查点
            if self.first_ckpt_path is None:
                #设置首次检查点路径
                self.first_ckpt_path = path
            else:
                # 后续检查点，使用特殊标记替换frozen_param_fragments
                if 'frozen_param_fragments' in state_dict:
                    state_dict['frozen_param_fragments'] = f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}frozen_param_fragments"
                # 添加首次检查点路径到状态字典
                state_dict['first_ckpt_path'] = self.first_ckpt_path

            # 标记module中的非lora参数
            i = 0
            if 'module' in state_dict:
                for key in list(state_dict['module'].keys()):
                    # 如果参数名不包含"lora"，则标记为从frozen_param_fragments恢复
                    if 'lora' not in key and key != 'lm_head.weight':
                        # 用特殊标记替换非 lora 参数，避免重复保存
                        state_dict['module'][key] = f"RESTORE_FROM_FROZEN{KEY_SEPARATOR}{key}"
                        i += 1
                        print(f"已过滤参数{i}：{key}")

            # 解析状态字典
            def _parse_state(key, data):
                nonlocal _start_tensor_offset, _end_tensor_offset
                try:
                    if isinstance(data, str) and (data.startswith(f"RESTORE_FROM_FROZEN{KEY_SEPARATOR}") or data.startswith(f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}")):
                         # 对于需要从frozen_param_fragments恢复的参数，只保存标记
                        snapshot = data
                    elif torch.is_tensor(data): # and data.device.type == 'cuda':
                        tensor_size = data.numel()*data.element_size()
                        _end_tensor_offset += tensor_size
                        header[key] = {
                            "dtype": str(data.dtype),
                            "shape": tuple(data.shape),
                            "data_offsets": [_start_tensor_offset, _end_tensor_offset],
                        }
                        data = data.contiguous()
                        async_copies[key] = {
                            "tensor": data,
                            "file_offset": _start_tensor_offset
                        }
                        _start_tensor_offset = _end_tensor_offset
                        snapshot = f"TENSOR{KEY_SEPARATOR}{key}"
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
            self.executor.submit(self.save_background, state_dict, path)
            return True
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] Could not save {path}, exception: {exc}, data: {state_dict}")
            sys.exit(-1)

    # 加载检查点  
    def load(self, path: str, map_location=None):
        try:
            from helper import parse_config, get_checkpoint_version, HOST_CACHE_SIZE, CKPT_PARSER_THREADS
            version = get_checkpoint_version(path, self.last_ckpt_version)
            f = open(path, 'rb')
            f.seek(0)
            header_size_bytes = f.read(SIZE_UINT64)
            header_size = int.from_bytes(header_size_bytes, 'little')
            metadata_size = header_size + SIZE_UINT64
            header = json.loads(f.read(header_size))
            [start_offset, end_offset] = np.add(header["datastates_metadata"]["data_offsets"], metadata_size)
            del(header["datastates_metadata"])
            f.seek(start_offset)
            data = pickle.loads(f.read(end_offset-start_offset))

            # 加载所有张量
            restore_list = []
            for k, v in header.items():
                split_k = deque(k.split(KEY_SEPARATOR))
                dtype = v["dtype"]
                if dtype.startswith("torch"):
                    dtype = dtype.replace('torch.', '')
                shape = v["shape"]
                [start_offset, end_offset] = np.add(v["data_offsets"], metadata_size)

                pre_dest = data
                dest = data
                while len(split_k):
                    sub_k = split_k.popleft()
                    if sub_k.isdigit():
                        sub_k = int(sub_k) 
                    pre_dest = dest
                    dest = dest[sub_k]
                if dest != f"TENSOR{KEY_SEPARATOR}{k}":
                    raise Exception(f"[DataStates.llm] The key in header {k} does not match key at location {dest}")

                f.seek(start_offset)
                buffer = f.read(end_offset-start_offset)
                tensor_restored = torch.frombuffer(buffer, dtype=getattr(torch, dtype)).reshape(tuple(shape))
                pre_dest[sub_k] = tensor_restored

            # 检查是否是后续检查点并恢复frozen_param_fragments
            if 'first_ckpt_path' in data:
                first_ckpt_path = data['first_ckpt_path']
                print(f"first_ckpt_path:{first_ckpt_path}")
                first_data = self._load_first_ckpt(first_ckpt_path)
                frozen_params = first_data.get('frozen_param_fragments', {})
                
                # 如果frozen_param_fragments是特殊标记，则从首次检查点恢复
                if isinstance(data.get('frozen_param_fragments'), str) and data['frozen_param_fragments'].startswith(f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}"):
                    data['frozen_param_fragments'] = frozen_params
                    print("已从首次检查点恢复frozen_param_fragments。")
            else: # 首次检查点
                fp = data.get('frozen_param_fragments', {})
                frozen_params = fp if isinstance(fp, dict) else {}
                if not isinstance(fp, dict):
                    self.logger.warning("[DataStates.llm] 首次检查点缺少有效frozen_param_fragments字典。")
            # ---- 恢复 module ------------------------------------------------------
            if 'module' in data:
                print("######## 开始恢复 module 中的冻结参数 ########")
                self._restore_module_from_frozen(data['module'], frozen_params)
                print("######## 完成恢复 ########")

            self.logger.info(f"[DataStates.llm] Loaded checkpoint from {path}.")
            return data
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] Could not load {path}, exception: {exc}")
            sys.exit(-1)
    # 加载首次检查点的状态字典
    def _load_first_ckpt(self, path):
        f = open(path, 'rb')
        f.seek(0)
        header_size_bytes = f.read(SIZE_UINT64)
        header_size = int.from_bytes(header_size_bytes, 'little')
        metadata_size = header_size + SIZE_UINT64
        header = json.loads(f.read(header_size))
        [start_offset, end_offset] = np.add(header["datastates_metadata"]["data_offsets"], metadata_size)
        f.seek(start_offset)
        data = pickle.loads(f.read(end_offset-start_offset))
        return data
    # 递归恢复module中的非lora参数
    def _restore_module_from_frozen(self, module, frozen_params):
        def restore(obj):
            if isinstance(obj, dict):
                for k, v in list(obj.items()):
                    if isinstance(v, str) and v.startswith(f"RESTORE_FROM_FROZEN{KEY_SEPARATOR}"):
                        param_key = v.split(KEY_SEPARATOR, 1)[1]
                        if param_key in frozen_params:
                            obj[k] = frozen_params[param_key]
                        else:
                            raise KeyError(f"Parameter {param_key} not found in frozen_param_fragments")
                    elif isinstance(v, (dict, list)):
                        restore(v)
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    if isinstance(item, (dict, list)):
                        restore(item)
        restore(module)

    def commit(self, tag):
        self.wait()
        self.logger.info(f"[DataStates.llm] Checkpoint {tag} is ready now!")
        self.last_ckpt_version += 1
        return True

    def wait(self):
        try:
            t = time.time()
            self.ckpt_engine.wait()
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] From wait, generated exception: {exc}")
            sys.exit(-1)
        return 
    
    def __del__(self):
        if self.executor:
            self.executor.shutdown(True)
