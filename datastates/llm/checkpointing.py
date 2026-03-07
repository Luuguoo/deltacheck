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
sys.path.append('/home/whl/project/datastates/datastates/ckpt')
from ckpt_engine import CkptEngine
sys.path.append('/home/whl/project/datastates/datastates/llm')
from helper import parse_config, get_checkpoint_version, HOST_CACHE_SIZE, CKPT_PARSER_THREADS
sys.path.append('/home/whl/project/datastates/datastates/utils')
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
            
            # 初始化 frozen_lora_base_path 
            if not hasattr(self, 'frozen_lora_base_path'):
                self.frozen_lora_base_path = None

            header = {}  # 保存元数据
            async_copies = {}  # 用于异步保存的张量信息
            _start_tensor_offset = 0
            _end_tensor_offset = 0

            # 所有检查点都需要替换frozen_param_fragments
            if 'frozen_param_fragments' in state_dict:
                state_dict['frozen_param_fragments'] = f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}"
            # 判断是否是首次检查点
            if self.first_ckpt_path is None:
                #设置首次检查点路径
                self.first_ckpt_path = path
                print(f"----------------------首次检查点--------------------")
            else:
                # 后续检查点 添加首次检查点路径到状态字典
                state_dict['first_ckpt_path'] = self.first_ckpt_path
                print(f"++++++++++++++++++++++++后续检查点++++++++++++++")

                # 提取从 _save_checkpoint 传来的真实冻结状态表
                freeze_status_map = state_dict.get('freeze_status_map', {})
                # 用完后从 state_dict 中移除，避免写入磁盘浪费空间
                if 'freeze_status_map' in state_dict:
                    del state_dict['freeze_status_map']

                # 确定当前的 frozen_lora_base_path
                # 如果当前没有基准路径，扫描一遍看看是否有被冻结的 LoRA
                if self.frozen_lora_base_path is None and 'module' in state_dict:
                    current_has_frozen_lora = False
                    for key in state_dict['module'].keys():
                        # 判断逻辑：名字含 lora 且 在 map 中状态为 False
                        if 'lora' in key:
                            # 默认为 True (未冻结)，防止 map 缺失导致误判
                            is_frozen = not freeze_status_map.get(key, True)
                            if is_frozen:
                                current_has_frozen_lora = True
                                break
                    
                    if current_has_frozen_lora:
                        self.frozen_lora_base_path = path
                        print(f"[DeltaCheck] Detected frozen LoRA for the first time. Base Path set to: {path}")

                # 将基准路径写入当前状态字典，供 Load 使用
                if self.frozen_lora_base_path is not None:
                    state_dict['frozen_lora_base_path'] = self.frozen_lora_base_path


                # 标记module中的非lora参数
                i = 0
                if 'module' in state_dict:
                    for key in list(state_dict['module'].keys()):
                        # 获取冻结状态
                        is_requires_grad = freeze_status_map.get(key, True)

                        # 1. 非 LoRA 参数 -> 依旧指向 First Checkpoint
                        if 'lora' not in key:
                            state_dict['module'][key] = f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}{key}"
                            i += 1
                        
                        # 2. LoRA 参数 且 被冻结 -> 尝试指向 Frozen Base Checkpoint
                        elif ('lora' in key and 
                            is_requires_grad is False and  # 必须是被冻结的
                            self.frozen_lora_base_path is not None and 
                            self.frozen_lora_base_path != path): # 当前路径不是基准路径本身
                            
                            # 使用新标记替换真实数据
                            state_dict['module'][key] = f"RESTORE_FROM_FROZEN_LORA_BASE{KEY_SEPARATOR}{key}"

            # 解析状态字典
            def _parse_state(key, data):
                nonlocal _start_tensor_offset, _end_tensor_offset
                try:
                    if isinstance(data, str) and data.startswith(f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}"):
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

    # 通用 dtype 解析工具，保存/加载统一使用 ---------------------------------
    def _parse_dtype(self, dtype_str: str):
        """将 header 中记录的 dtype 字符串解析成 torch.dtype。"""
        if dtype_str.startswith("torch"):
            # e.g., 'torch.float16' or 'torch.bfloat16'
            _, _, name = dtype_str.partition('.')
            dtype_str = name if name else dtype_str
        try:
            return getattr(torch, dtype_str)
        except AttributeError as exc:
            raise RuntimeError(f"[DataStates.llm] Unsupported dtype in checkpoint: {dtype_str}") from exc

    # 通用张量重建函数
    def _rehydrate_tensors(self, data, header, metadata_size, fh):
        """根据 header 将 data 中的 TENSOR 占位符替换为真实 torch.Tensor。"""
        for k, v in header.items():
            if k == 'datastates_metadata':
                continue 
            split_k = deque(k.split(KEY_SEPARATOR))
            dtype = v["dtype"]
            if isinstance(dtype, str) and dtype.startswith("torch"):
                dtype = dtype.replace('torch.', '')
            shape = v["shape"]
            [start_offset, end_offset] = np.add(v["data_offsets"], metadata_size)

            pre_dest = data
            dest = data
            while len(split_k):
                sub_k = split_k.popleft()
                if isinstance(sub_k, str) and sub_k.isdigit():
                    sub_k = int(sub_k)
                pre_dest = dest
                dest = dest[sub_k]

            if dest != f"TENSOR{KEY_SEPARATOR}{k}":
                raise Exception(f"[DataStates.llm] The key in header {k} does not match key at location {dest}")

            fh.seek(start_offset)
            buffer = fh.read(end_offset-start_offset)

            #使用 bytearray() 生成可写缓冲，避免PyTorch不可写buffer警告
            tensor_restored = torch.frombuffer(bytearray(buffer), dtype=getattr(torch, dtype)).reshape(tuple(shape))
            pre_dest[sub_k] = tensor_restored

    # 加载检查点  
    def load(self, path: str, map_location=None):
        try:
            from helper import parse_config, get_checkpoint_version, HOST_CACHE_SIZE, CKPT_PARSER_THREADS
            version = get_checkpoint_version(path, self.last_ckpt_version)
            with open(path, 'rb') as f:  # 使用 with 确保文件正确关闭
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
                self._rehydrate_tensors(data, header, metadata_size, f)

            # 恢复 frozen_lora_base_path 状态到内存中
            if 'frozen_lora_base_path' in data:
                self.frozen_lora_base_path = data['frozen_lora_base_path']
            else:
                self.frozen_lora_base_path = None

            # 加载 Frozen LoRA 基准数据 (如果存在且不是当前文件)
            frozen_lora_data = {}
            if self.frozen_lora_base_path and self.frozen_lora_base_path != path:
                # print(f"[DataStates] Loading frozen LoRA base from: {self.frozen_lora_base_path}")
                try:
                    base_data_raw = self._load_raw_checkpoint(self.frozen_lora_base_path)
                    if 'module' in base_data_raw:
                        frozen_lora_data = base_data_raw['module']
                    
                    # 立即释放 raw 数据，只保留 module (LoRA 参数在这里)
                    del base_data_raw 
                    
                except Exception as e:
                    self.logger.warning(f"[DataStates] Failed to load frozen LoRA base: {e}. "
                                        f"Parameters referencing it will fail to load.")
            
            # 检查是否是后续检查点并恢复frozen_param_fragments
            if 'first_ckpt_path' in data:
                first_ckpt_path = data['first_ckpt_path']
                print(f"first_ckpt_path:{first_ckpt_path}")
                first_data = self._load_raw_checkpoint(first_ckpt_path)
                #从首次检查点中提取module
                first_module = first_data.get('module', {})
                
                # 调用统一的 frozen 参数提取函数
                frozen_params = self._extract_frozen_params(first_module)
                # 恢复frozen_param_fragments
                data['frozen_param_fragments'] = frozen_params

                # 恢复module中非lora和非lm_head的参数
                if 'module' in data:
                    for key in list(data['module'].keys()):
                        #if key == 'lm_head.weight':
                        #    data
                        # 1.恢复Base Model参数
                        if 'lora' not in key:
                            if key in first_module:
                                data['module'][key] = first_module[key]
                        # 2. 恢复 Frozen LoRA 参数
                        # 检查 value 是否是 Frozen LoRA 的引用字符串
                        elif (isinstance(val, str) and 
                              val.startswith(f"RESTORE_FROM_FROZEN_LORA_BASE{KEY_SEPARATOR}")):
                            # 提取原始 key (ref_key)
                            ref_key = val.split(KEY_SEPARATOR, 1)[1]
                            
                            # 从预加载的基准数据中恢复
                            if ref_key in frozen_lora_data:
                                data['module'][key] = frozen_lora_data[ref_key]
                            else:
                                self.logger.warning(f"[DaltaCheck] Missing key {ref_key} in frozen LoRA base path.")
                        
            else: # 首次检查点
                first_module = data.get('module', {})

                # 调用统一的 frozen 参数提取函数
                frozen_params = self._extract_frozen_params(first_module)
                # 恢复frozen_param_fragments
                data['frozen_param_fragments'] = frozen_params

            self.logger.info(f"[DataStates.llm] Loaded checkpoint from {path}.")
            return data
        except Exception as exc:
            self.logger.error(f"[DataStates.llm][ERROR] Could not load {path}, exception: {exc}")
            sys.exit(-1)

    # 只加载当前文件，不递归解析依赖
    def _load_raw_checkpoint(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"[DataStates] Checkpoint not found at: {path}")

        with open(path, 'rb') as f:
            f.seek(0)
            header_size_bytes = f.read(SIZE_UINT64)
            header_size = int.from_bytes(header_size_bytes, 'little')
            metadata_size = header_size + SIZE_UINT64
            header = json.loads(f.read(header_size))
            
            # 计算数据偏移量
            [start_offset, end_offset] = np.add(header["datastates_metadata"]["data_offsets"], metadata_size)
            
            # 清理 metadata 以便传递给 rehydrate
            del(header["datastates_metadata"])
            
            f.seek(start_offset)
            data = pickle.loads(f.read(end_offset-start_offset))

            # 进行张量重建 (将 TENSOR 占位符替换为真实数据)
            self._rehydrate_tensors(data, header, metadata_size, f)
            
        return data
    
    # 提取 frozen_param_fragments 的函数
    def _extract_frozen_params(self, first_module: dict) -> dict:
        # 提取除 lora 和 lm_head.weight 以外的参数
        frozen_params = {
            key: value for key, value in first_module.items()
            if 'lora' not in key and key != 'lm_head.weight'
        }

        # 将 word_embeddings 张量值全置为 0
        if "transformer.word_embeddings.weight" in frozen_params:
            tensor = frozen_params["transformer.word_embeddings.weight"]
            if isinstance(tensor, torch.Tensor):
                frozen_params["transformer.word_embeddings.weight"] = torch.zeros_like(tensor)

        return frozen_params


    # 递归恢复module中的非lora参数
    def _restore_module_from_frozen(self, module, frozen_params, strict=True):
        # 兼容不同占位符格式
        def _resolve_tensor_ref(ref: str):
            if ref.startswith(f"RESTORE_FROM_FIRST_CKPT{KEY_SEPARATOR}"):
                return ref.split(KEY_SEPARATOR, 1)[1]
            if ref.startswith(f"TENSOR{KEY_SEPARATOR}frozen_param_fragments{KEY_SEPARATOR}"):
                return ref.split(KEY_SEPARATOR, 2)[2]
            return None

        def restore(obj):
            if isinstance(obj, dict):
                for k, v in list(obj.items()):
                    if isinstance(v, str):
                        param_key = _resolve_tensor_ref(v)
                        if param_key is not None:
                            if param_key in frozen_params:
                                obj[k] = frozen_params[param_key]
                            else:
                                msg = f"Parameter {param_key} not found in frozen_param_fragments"
                                if strict:
                                    raise KeyError(msg)
                                else:
                                    self.logger.warning("[DataStates.llm] "+msg+" (skipped)")
                            continue
                    if isinstance(v, (dict, list)):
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
