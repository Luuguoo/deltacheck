import os
import argparse
import logging
from datetime import datetime
from typing import Any, Dict, Tuple, List, Optional

import torch
import deepspeed
import hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

def setup_log(log_file: str) -> logging.Logger:
    """创建日志记录器，输出到文件和控制台。"""
    logger = logging.getLogger("CheckpointLoader")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
    file_handler = logging.FileHandler(log_file)
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

# 加载检查点文件
def load_ckpt(file_path: str, logger: logging.Logger) -> Dict[str, Any]:
    # 加载DeepSpeed检查点文件，返回state字典
    from deepspeed.runtime.checkpoint_engine.datastates_checkpoint_engine import DataStatesCheckpointEngine
    checkpoint_engine = DataStatesCheckpointEngine(
        deepspeed_config={"train_batch_size": 8, "fp16": {"enabled": True}},
        rank=0,
    )
    logger.info(f"加载检查点文件: {file_path}")
    state = checkpoint_engine.load(file_path)
    logger.info("检查点加载完成。")
    return state

# 提取冻结张量
def get_tensor_from_frozen(frozen_dict: Any, path="") -> Dict[str, torch.Tensor]:
    tensors = {}
    if isinstance(frozen_dict, dict):
        for k, v in frozen_dict.items():
            sub_path = f"{path}.{k}" if path else k
            if isinstance(v, torch.Tensor):
                tensors[sub_path] = v
            else:
                tensors.update(get_tensor_from_frozen(v, sub_path))
    elif isinstance(frozen_dict, (list, tuple)):
        for i, v in enumerate(frozen_dict):
            sub_path = f"{path}[{i}]"
            if isinstance(v, torch.Tensor):
                tensors[sub_path] = v
            else:
                tensors.update(get_tensor_from_frozen(v, sub_path))
    return tensors

# 定义张量哈希函数（适用于float16张量）
def tensor_hash(t: torch.Tensor) -> str:
    """计算张量的SHA-256哈希值，用于快速预过滤。"""
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()

# 比较同一哈希值下张量对的函数
def find_duplicates_in_group(tensor_dict1: Dict[str, torch.Tensor], tensor_dict2: Optional[Dict[str, torch.Tensor]], 
                            names1: List[str], names2: Optional[List[str]], 
                            is_internal: bool = False) -> List[Tuple[str, str]]:
    """
    比较同一哈希值下的张量对，返回值相同的对。
    支持字典内部重复（tensor_dict2=None）或跨字典重复（tensor_dict2非None）。
    
    参数：
    - tensor_dict1, tensor_dict2: 张量字典（若is_internal=True，tensor_dict2为None）
    - names1, names2: 张量键列表（若is_internal=True，names2为None）
    - is_internal: 是否为字典内部重复检测
    
    返回：
    - List[Tuple[str, str]]: 值相同的张量对
    """
    local_duplicates = []
    
    if is_internal:
        # 内部重复：比较 names1 内的张量对
        for i in range(len(names1)):
            for j in range(i + 1, len(names1)):
                name1, name2 = names1[i], names1[j]
                tensor1 = tensor_dict1[name1]
                tensor2 = tensor_dict1[name2]
                # 元过滤
                if (tensor1.shape != tensor2.shape or 
                    tensor1.dtype != tensor2.dtype or 
                    tensor1.device != tensor2.device):
                    continue
                # 值确认
                if torch.equal(tensor1, tensor2):
                    local_duplicates.append((name1, name2))
    else:
        # 跨字典重复：比较 names1 和 names2 的张量对
        for name1 in names1:
            tensor1 = tensor_dict1[name1]
            for name2 in names2:
                tensor2 = tensor_dict2[name2]
                # 元过滤
                if (tensor1.shape != tensor2.shape or 
                    tensor1.dtype != tensor2.dtype or 
                    tensor1.device != tensor2.device):
                    continue
                # 值确认
                if torch.equal(tensor1, tensor2):
                    local_duplicates.append((name1, name2))
    
    return local_duplicates

# 通用比较函数：比较两个张量字典中的值重复
def compare_tensor_pairs(tensor_dict1: Dict[str, torch.Tensor], tensor_dict2: Dict[str, torch.Tensor], 
                        names1: set, names2: set, logger: logging.Logger, 
                        pair_label: str = "tensor pair") -> List[Tuple[str, str]]:
    """
    比较两个张量字典中值相同的张量对（忽略key），返回重复张量名称对，
    并检测每个字典内部的值重复。

    参数：
    - tensor_dict1, tensor_dict2: 两个张量字典（单个检查点中或跨检查点的重复张量集）
    - names1, names2: 两个张量字典的键集
    - logger: 日志记录器
    - pair_label: 用于日志输出的标签，描述比较的张量对类型
    
    算法步骤：
    1. 构建哈希到键的映射，基于值分组
    2. 检测每个字典内部的哈希重复值
    3. 对跨字典值重复的哈希组进行并行元过滤 + 值确认
    """
    # 步骤1: 构建哈希到键的映射
    hash_to_names1 = defaultdict(list)
    hash_to_names2 = defaultdict(list)
    
    # 计算 tensor_dict1 的哈希
    for name in names1:
        tensor = tensor_dict1[name]
        hash_value = tensor_hash(tensor)
        hash_to_names1[hash_value].append(name)
    
    # 计算 tensor_dict2 的哈希
    for name in names2:
        tensor = tensor_dict2[name]
        hash_value = tensor_hash(tensor)
        hash_to_names2[hash_value].append(name)
    
    # 并行检测每个字典内部的哈希重复值
    internal_duplicates1 = []
    internal_duplicates2 = []
    
    def process_internal_duplicates(hash_to_names, tensor_dict, label):
        """并行处理字典内部重复。"""
        duplicates = []
        # 只处理有重复哈希的组
        hash_values = [h for h, names in hash_to_names.items() if len(names) > 1]
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = executor.map(
                lambda h: find_duplicates_in_group(tensor_dict, None, hash_to_names[h], None, is_internal=True),
                hash_values
            )
            for local_duplicates in results:
                duplicates.extend(local_duplicates)
        return duplicates
    
    internal_duplicates1 = process_internal_duplicates(hash_to_names1, tensor_dict1, "字典1")
    internal_duplicates2 = process_internal_duplicates(hash_to_names2, tensor_dict2, "字典2")
    
    # 日志记录内部重复
    logger.info(f"{pair_label} - 字典1内部值重复个数: {len(internal_duplicates1)}")
    if internal_duplicates1:
        logger.info(f"{pair_label} - 字典1内部值重复列表：")
        for name1, name2 in sorted(internal_duplicates1):
            logger.info(f"  - {name1} 和 {name2} (值相同)")
    else:
        logger.info(f"{pair_label} - 字典1内部无值重复。")
    
    logger.info(f"{pair_label} - 字典2内部值重复个数: {len(internal_duplicates2)}")
    if internal_duplicates2:
        logger.info(f"{pair_label} - 字典2内部值重复列表：")
        for name1, name2 in sorted(internal_duplicates2):
            logger.info(f"  - {name1} 和 {name2} (值相同)")
    else:
        logger.info(f"{pair_label} - 字典2内部无值重复。")
    
    # 步骤2: 找到跨字典哈希交集（潜在重复值）
    common_hashes = set(hash_to_names1.keys()) & set(hash_to_names2.keys())
    
    if not common_hashes:
        logger.info(f"无跨字典{pair_label}值重复。")
        return []
    
    duplicate_names = []
    
    # 步骤3: 并行处理跨字典哈希交集
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = executor.map(
            lambda h: find_duplicates_in_group(tensor_dict1, tensor_dict2, 
                                             hash_to_names1[h], hash_to_names2[h], 
                                             is_internal=False),
            common_hashes
        )
        for local_duplicates in results:
            duplicate_names.extend(local_duplicates)
    
    # 日志记录跨字典重复
    logger.info(f"跨字典{pair_label}值重复个数: {len(duplicate_names)}")
    if duplicate_names:
        logger.info(f"跨字典{pair_label}值重复列表：")
        for name1, name2 in sorted(duplicate_names):
            logger.info(f"  - {name1} 和 {name2} (值相同)")
    else:
        logger.info(f"无跨字典{pair_label}值重复。")
    
    return duplicate_names

# 重复张量检查（单个检查点）
def check_duplicates(state: Dict[str, Any], logger: logging.Logger) -> List[Tuple[str, str]]:
    """
    对比 state['module'] 和 state['frozen_param_fragments'] 中是否存在值相同的张量，
    并返回重复张量名称对。
    """
    if "module" not in state or "frozen_param_fragments" not in state:
        logger.warning("state 中缺少必要键，无法分析。")
        return []
    module = state["module"]
    frozen = state["frozen_param_fragments"]

    frozen_tensors = get_tensor_from_frozen(frozen)
    
    # 构建键集
    module_tensor_names = {k for k, v in module.items() if isinstance(v, torch.Tensor)}
    frozen_names = set(frozen_tensors.keys())
    
    logger.info(f"module 张量数: {len(module_tensor_names)}")
    logger.info(f"frozen_param_fragments 张量数: {len(frozen_names)}")
    
    # 使用通用比较函数
    return compare_tensor_pairs(module, frozen_tensors, module_tensor_names, frozen_names, 
                              logger, pair_label="module 和 frozen_param_fragments")

# 对比两个检查点的重复张量结果
def compare_duplicates(dup1: List[Tuple[str, str]], dup2: List[Tuple[str, str]], 
                      state1: Dict[str, Any], state2: Dict[str, Any], logger: logging.Logger):
    """
    对比两个检查点的重复张量结果，找出值相同的张量（忽略键名）。
    使用通用比较函数比较每个检查点内部重复张量的值等价性。
    """
    if "module" not in state1 or "frozen_param_fragments" not in state1 or \
       "module" not in state2 or "frozen_param_fragments" not in state2:
        logger.warning("一个或两个检查点的 state 中缺少必要键，无法比较。")
        return
    
    # 构建重复张量字典
    tensor_dict1 = {}
    tensor_dict2 = {}
    names1 = set()
    names2 = set()
    
    # 从 dup1 提取张量（优先从 module 获取，若无则从 frozen 获取）
    frozen_tensors1 = get_tensor_from_frozen(state1["frozen_param_fragments"])
    for name1, name2 in dup1:
        if name1 in state1["module"]:
            tensor_dict1[name1] = state1["module"][name1]
            names1.add(name1)
        if name2 in frozen_tensors1:
            tensor_dict1[name2] = frozen_tensors1[name2]
            names1.add(name2)
    
    # 从 dup2 提取张量
    frozen_tensors2 = get_tensor_from_frozen(state2["frozen_param_fragments"])
    for name1, name2 in dup2:
        if name1 in state2["module"]:
            tensor_dict2[name1] = state2["module"][name1]
            names2.add(name1)
        if name2 in frozen_tensors2:
            tensor_dict2[name2] = frozen_tensors2[name2]
            names2.add(name2)
    
    logger.info(f"检查点1 重复张量数: {len(names1)}")
    logger.info(f"检查点2 重复张量数: {len(names2)}")
    
    # 使用通用比较函数比较重复张量的值
    if names1 and names2:
        compare_tensor_pairs(tensor_dict1, tensor_dict2, names1, names2, 
                           logger, pair_label="跨检查点重复张量")
    else:
        logger.info("两个检查点之间重复张量个数: 0")
        logger.info("无共同重复张量（无重复键）。")

# CLI参数
def parse_args():
    parser = argparse.ArgumentParser(description="分析DeepSpeed检查点中的值重复张量。")
    parser.add_argument("--ckpt", type=str, nargs='+', required=True, help="检查点文件路径，传入两个可进行检查点间值重复分析")
    parser.add_argument("--log-dir", type=str, default="./checkpoint_duplicate_analysis/", help="日志保存目录")
    return parser.parse_args()

def main():
    start_time = datetime.now()
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_dir, f"checkpoint_load_{timestamp}.log")
    logger = setup_log(log_file)

    ckpts = args.ckpt
    if len(ckpts) == 1:
        state = load_ckpt(ckpts[0], logger)
        check_duplicates(state, logger)
    elif len(ckpts) == 2:
        logger.info("\n========== 分析第一个检查点 ==========")
        state1 = load_ckpt(ckpts[0], logger)
        dup1 = check_duplicates(state1, logger)

        logger.info("\n========== 分析第二个检查点 ==========")
        state2 = load_ckpt(ckpts[1], logger)
        dup2 = check_duplicates(state2, logger)

        logger.info("\n========== 比较两个检查点的值重复张量 ==========")
        compare_duplicates(dup1, dup2, state1, state2, logger)
    else:
        logger.error("只支持传入一个或两个检查点文件。")

    logger.info("检查点分析完成。")
    end_time = datetime.now()
    logger.info(f"总耗时: {end_time - start_time}")

if __name__ == "__main__":
    main()