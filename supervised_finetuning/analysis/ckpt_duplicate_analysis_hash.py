import os
import argparse
import logging
from datetime import datetime
from typing import Any, Dict, Tuple, List, Optional

import torch
import deepspeed
import hashlib
from concurrent.futures import ThreadPoolExecutor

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

# 比较两个张量字典中的键值对
def compare_tensor_pairs(tensor_dict1: Dict[str, torch.Tensor], tensor_dict2: Dict[str, torch.Tensor], 
                        names1: set, names2: set, logger: logging.Logger, 
                        pair_label: str = "tensor pair") -> List[Tuple[str, str]]:
    """
    比较两个张量字典中具有共同键的张量对，返回值相同的键对。
    适用于单检查点内或跨检查点比较。
    
    参数：
    - tensor_dict1, tensor_dict2: 两个张量字典
    - names1, names2: 两个张量字典的键集
    - logger: 日志记录器
    - pair_label: 用于日志输出的标签，描述比较的张量对类型
    
    算法步骤：
    1. 计算键集交集
    2. 对交集进行并行哈希过滤 + 元过滤 + 值确认
    """
    # 步骤1: 计算键集交集
    common_names = names1 & names2
    
    if not common_names:
        logger.info(f"无共同{pair_label}（键不同）。")
        return []
    
    # 预计算tensor_dict2的哈希（只计算一次）
    dict2_hashes = {name: tensor_hash(tensor_dict2[name]) for name in common_names}
    
    duplicate_names = []
    
    # 定义并行比较函数
    def compare_pair(name):
        """并行比较单个键的张量对。"""
        tensor1 = tensor_dict1[name]
        tensor2 = tensor_dict2[name]
        
        # 元过滤：检查形状、数据类型、设备
        if (tensor1.shape != tensor2.shape or 
            tensor1.dtype != tensor2.dtype or 
            tensor1.device != tensor2.device):
            return None
        
        # 哈希过滤：比较哈希值
        if tensor_hash(tensor1) != dict2_hashes[name]:
            return None
        
        # 值确认：最终使用torch.equal()
        if torch.equal(tensor1, tensor2):
            return (name, name)
        return None
    
    # 步骤2: 并行处理交集
    with ThreadPoolExecutor(max_workers=8) as executor:  # 可调整worker数量
        results = executor.map(compare_pair, common_names)
        duplicate_names = [res for res in results if res is not None]
    
    # 日志记录
    logger.info(f"共同{pair_label}个数: {len(duplicate_names)}")
    if duplicate_names:
        logger.info(f"{pair_label}重复列表：")
        for name1, name2 in sorted(duplicate_names):
            logger.info(f"  - {name1} (值相同)")
    
    return duplicate_names

# 重复张量检查（单个检查点）
def check_duplicates(state: Dict[str, Any], logger: logging.Logger) -> List[Tuple[str, str]]:
    """
    对比 state['module'] 和 state['frozen_param_fragments'] 中是否存在同名且值相同的张量，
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
    对比两个检查点的重复张量结果，找出共同重复张量（key和value都相同）。
    """
    names1 = set(name for name, _ in dup1)
    names2 = set(name for name, _ in dup2)
    
    if not names1 or not names2:
        logger.info("两个检查点之间重复张量个数: 0")
        logger.info("无共同重复张量（无重复键）。")
        return
    
    # 确保 state1 和 state2 的 module 存在
    if "module" not in state1 or "module" not in state2:
        logger.warning("一个或两个检查点的 state 中缺少 module 键，无法比较。")
        return
    
    # 使用通用比较函数
    compare_tensor_pairs(state1["module"], state2["module"], names1, names2, 
                        logger, pair_label="跨检查点 module")

# 对比两个检查点的重复张量结果
def compare_duplicates(dup1: List[Tuple[str, str]], dup2: List[Tuple[str, str]], 
                      state1: Dict[str, Any], state2: Dict[str, Any], logger: logging.Logger):
    """
    对比两个检查点的重复张量结果，找出共同重复张量（key和value都相同）。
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
    
    # 从 dup1 提取张量
    frozen_tensors1 = get_tensor_from_frozen(state1["frozen_param_fragments"])
    for name1, name2 in dup1:
        if name1 in state1["module"]:
            tensor_dict1[name1] = state1["module"][name1]
            names1.add(name1)
    
    # 从 dup2 提取张量
    frozen_tensors2 = get_tensor_from_frozen(state2["frozen_param_fragments"])
    for name1, name2 in dup2:
        if name1 in state2["module"]:
            tensor_dict2[name1] = state2["module"][name1]
            names2.add(name1)
    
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
    parser = argparse.ArgumentParser(description="分析DeepSpeed检查点中的重复张量。")
    parser.add_argument("--ckpt", type=str, nargs='+', required=True, help="检查点文件路径，传入两个可进行检查点间重复分析")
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

        logger.info("\n========== 比较两个检查点的重复张量 ==========")
        compare_duplicates(dup1, dup2, state1, state2, logger)
    else:
        logger.error("只支持传入一个或两个检查点文件。")

    logger.info("检查点分析完成。")
    end_time = datetime.now()
    logger.info(f"总耗时: {end_time - start_time}")

if __name__ == "__main__":
    main()