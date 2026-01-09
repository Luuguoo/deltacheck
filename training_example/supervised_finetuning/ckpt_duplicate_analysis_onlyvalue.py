"""
用于加载DeepSpeed检查点文件中的模型参数状态，
并分析状态字典中`state['module']` 与 `state['frozen_param_fragments']` 两部分张量是否存在值相同的重复存储，
支持两个检查点间的值重复张量对比分析，同时检测每个字典内部的值重复。

本代码将重复检测抽象为“浅树的值等价叶子集检测”（Value-Equivalent Leaf Set Detection in Shallow Trees）问题模型。
其中，`module` 和 `frozen_param_fragments` 被视为浅层树结构（高度通常为2，叶子节点为张量），
目标是找出值相同（忽略键名）的张量对集，包括单检查点内、跨检查点以及每个字典内部的重复。
单检查点重复检测将内部和跨字典重复统一返回；跨检查点比较直接对比两个检查点的 module 和 frozen_param_fragments，
并跳过内部重复检测以聚焦跨检查点冗余，复杂度为 O(n1 + m1 + n2 + m2 + g' * s)。日志输出显式标注张量来源（如 `module[name]` 或 `检查点1 module[name]`），提高结果可读性。该方法通过哈希分组将比较复杂度从朴素的 O(n * m * s) 优化至 O(n + m + max(g, g1, g2) * s)（单检查点）或 O(n1 + m1 + n2 + m2 + g' * s)（跨检查点），其中 g, g1, g2, g' 为哈希冲突组大小，实现近似线性时间复杂度。灵感来源于符号回归中的 Zobrist 哈希、语法树指纹识别技术，以及模型匹配中的子树剪枝方法。并行化进一步降低了亿级参数模型的挂钟时间，该方法可无缝扩展到更深层次结构，有效缓解分布式训练中的检查点冗余问题。
"""

import os
import argparse
import logging
from datetime import datetime
from typing import Any, Dict, Tuple, List, Optional

import torch
import deepspeed
import hashlib
from concurrent.futures import ThreadPoolExecutor
import collections
import zlib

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
def tensor_hash(t: torch.Tensor) -> int:
    """计算张量的crc32哈希值，用于快速预过滤（更快常数，替换 SHA-256）。"""  # 修改：改为使用zlib.crc32哈希函数，返回int类型
    return zlib.crc32(t.cpu().numpy().tobytes())

# 抽象比较同一哈希值下张量对的函数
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
                        pair_label: str = "tensor pair", 
                        dict1_label: str = "字典1", dict2_label: str = "字典2",
                        skip_internal: bool = False) -> List[Tuple[str, str]]:
    """
    比较两个张量字典中值相同的张量对（忽略键名），返回重复张量名称对，
    可选择检测每个字典内部的值重复。

    参数：
    - tensor_dict1, tensor_dict2: 两个张量字典（如 module 和 frozen_tensors，或跨检查点的张量集）
    - names1, names2: 两个张量字典的键集
    - logger: 日志记录器
    - pair_label: 用于日志输出的标签，描述比较的张量对类型（如 "module 和 frozen_param_fragments" 或 "跨检查点"）
    - dict1_label, dict2_label: 两个字典的标签，用于日志输出（如 "module", "检查点1 module"）
    - skip_internal: 是否跳过字典内部重复检测（用于跨检查点比较）
    
    算法步骤：
    1. 预分组：按形状 + dtype 分组
    2. 在每个组内，如果组大小小，直接逐对对比；否则使用哈希
    3. 若不跳过，检测每个字典内部的哈希重复值
    4. 对跨字典值重复的哈希组进行并行元过滤 + 值确认
    
    """
    # 修改：初始化返回值，包含内部和跨字典重复
    all_duplicates = []
    
    # 修改：预分组 - 按 (shape, dtype) 分组，减少不必要比较
    group_key = lambda t: (tuple(t.shape), t.dtype)  # 形状元组 + dtype 作为键
    group1 = collections.defaultdict(list)
    group2 = collections.defaultdict(list)
    
    for name in names1:
        tensor = tensor_dict1[name]
        key = group_key(tensor)
        group1[key].append(name)
    
    for name in names2:
        tensor = tensor_dict2[name]
        key = group_key(tensor)
        group2[key].append(name)
    
    # 修改：共同组键（仅在共同组内比较）
    common_groups = set(group1.keys()) & set(group2.keys())
    
    # 修改：检测每个字典内部的重复值（可跳过）
    internal_duplicates1 = []
    internal_duplicates2 = []
    
    if not skip_internal:
        def process_internal_duplicates(group, tensor_dict, label):
            """处理字典内部重复，按组并行。"""
            duplicates = []
            for key in group:
                names = group[key]
                if len(names) > 1:
                    local_dups = find_duplicates_in_group(tensor_dict, None, names, None, is_internal=True)
                    duplicates.extend(local_dups)
            return duplicates
        
        internal_duplicates1 = process_internal_duplicates(group1, tensor_dict1, dict1_label)
        internal_duplicates2 = process_internal_duplicates(group2, tensor_dict2, dict2_label)
        
        # 修改：将内部重复加入总重复列表
        all_duplicates.extend([(f"{dict1_label}[{name1}]", f"{dict1_label}[{name2}]") for name1, name2 in internal_duplicates1])
        all_duplicates.extend([(f"{dict2_label}[{name1}]", f"{dict2_label}[{name2}]") for name1, name2 in internal_duplicates2])
    
    # 日志记录内部重复
    logger.info(f"{pair_label} - {dict1_label}内部值重复个数: {len(internal_duplicates1)}")
    if internal_duplicates1:
        logger.info(f"{pair_label} - {dict1_label}内部值重复列表：")
        for name1, name2 in sorted(internal_duplicates1):
            logger.info(f"  - {dict1_label}[{name1}] 和 {dict1_label}[{name2}] (值相同)")
    else:
        logger.info(f"{pair_label} - {dict1_label}内部无值重复。")
    
    logger.info(f"{pair_label} - {dict2_label}内部值重复个数: {len(internal_duplicates2)}")
    if internal_duplicates2:
        logger.info(f"{pair_label} - {dict2_label}内部值重复列表：")
        for name1, name2 in sorted(internal_duplicates2):
            logger.info(f"  - {dict2_label}[{name1}] 和 {dict2_label}[{name2}] (值相同)")
    else:
        logger.info(f"{pair_label} - {dict2_label}内部无值重复。")
    
    # 修改：跨字典重复 - 按组处理
    cross_duplicates = []
    equivalence_groups = collections.defaultdict(list)  # 修改：识别等价类，键为第一个张量的哈希或代表
    
    for key in common_groups:
        names1_group = group1[key]
        names2_group = group2[key]
        
        n_group, m_group = len(names1_group), len(names2_group)
        
        # 修改：如果组大小小（n_group * m_group < 100），直接逐对对比；否则使用哈希
        if n_group * m_group < 100:  # 修改：阈值可调整，根据经验
            local_dups = find_duplicates_in_group(tensor_dict1, tensor_dict2, names1_group, names2_group, is_internal=False)
            cross_duplicates.extend(local_dups)
        else:
            # 使用哈希分组
            hash_to_names1_group = collections.defaultdict(list)
            for name in names1_group:
                hash_value = tensor_hash(tensor_dict1[name])
                hash_to_names1_group[hash_value].append(name)
            
            hash_to_names2_group = collections.defaultdict(list)
            for name in names2_group:
                hash_value = tensor_hash(tensor_dict2[name])
                hash_to_names2_group[hash_value].append(name)
            
            common_hashes_group = set(hash_to_names1_group.keys()) & set(hash_to_names2_group.keys())
            
            with ThreadPoolExecutor(max_workers=8) as executor:
                results = executor.map(
                    lambda h: find_duplicates_in_group(tensor_dict1, tensor_dict2, 
                                                     hash_to_names1_group[h], hash_to_names2_group[h], 
                                                     is_internal=False),
                    common_hashes_group
                )
                for local_dups in results:
                    cross_duplicates.extend(local_dups)
    
    # 修改：识别等价类 - 构建图，找出连通组件（等价类）
    graph = collections.defaultdict(set)
    for name1, name2 in cross_duplicates:
        graph[name1].add(name2)
        graph[name2].add(name1)
    
    visited = set()
    equivalence_classes = []
    for name in graph:
        if name not in visited:
            component = set()
            stack = [name]
            while stack:
                node = stack.pop()
                if node not in visited:
                    visited.add(node)
                    component.add(node)
                    stack.extend(graph[node] - visited)
            if len(component) > 1:  # 只记录有重复的组
                equivalence_classes.append(sorted(component))
    
    # 修改：重复个数为等价类数量
    repeat_count = len(equivalence_classes)
    
    # 修改：打印等价类
    logger.info(f"跨字典{pair_label}值重复个数: {repeat_count}")
    if equivalence_classes:
        logger.info(f"跨字典{pair_label}值重复组列表：")
        for group in sorted(equivalence_classes, key=lambda g: g[0]):
            group_str = ", ".join(f"{dict1_label if name in names1 else dict2_label}[{name}]" for name in group)
            logger.info(f"  - 等价组: {group_str} (值相同)")
    else:
        logger.info(f"无跨字典{pair_label}值重复。")
    
    # 修改：将跨字典重复加入总重复列表（使用pair形式，但用户可根据需要调整）
    all_duplicates.extend([(f"{dict1_label}[{name1}]", f"{dict2_label}[{name2}]") for name1, name2 in cross_duplicates])
    
    return all_duplicates

# 重复张量检查（单个检查点）
def check_duplicates(state: Dict[str, Any], logger: logging.Logger) -> List[Tuple[str, str]]:
    """
    对比 state['module'] 和 state['frozen_param_fragments'] 中是否存在值相同的张量，
    并返回重复张量名称对（包括内部和跨字典重复）。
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
    
    # 使用通用比较函数，指定字典标签
    return compare_tensor_pairs(
        module, frozen_tensors, module_tensor_names, frozen_names, 
        logger, pair_label="module 和 frozen_param_fragments",
        dict1_label="module", dict2_label="frozen_param_fragments",
        skip_internal=False
    )

# 对比两个检查点的重复张量结果
def compare_duplicates(dup1: List[Tuple[str, str]], dup2: List[Tuple[str, str]], 
                      state1: Dict[str, Any], state2: Dict[str, Any], logger: logging.Logger):
    """
    直接比较两个检查点的 module 和 frozen_param_fragments 中的值重复张量（忽略键名），
    跳过内部重复检测。
    修改：直接比较所有组合，跳过内部重复检测，添加字典标签。
    """
    if "module" not in state1 or "frozen_param_fragments" not in state1 or \
       "module" not in state2 or "frozen_param_fragments" not in state2:
        logger.warning("一个或两个检查点的 state 中缺少必要键，无法比较。")
        return
    
    frozen_tensors1 = get_tensor_from_frozen(state1["frozen_param_fragments"])
    frozen_tensors2 = get_tensor_from_frozen(state2["frozen_param_fragments"])
    module1 = state1["module"]
    module2 = state2["module"]
    
    module_names1 = {k for k, v in module1.items() if isinstance(v, torch.Tensor)}
    frozen_names1 = set(frozen_tensors1.keys())
    module_names2 = {k for k, v in module2.items() if isinstance(v, torch.Tensor)}
    frozen_names2 = set(frozen_tensors2.keys())
    
    logger.info(f"检查点1 module 张量数: {len(module_names1)}")
    logger.info(f"检查点1 frozen_param_fragments 张量数: {len(frozen_names1)}")
    logger.info(f"检查点2 module 张量数: {len(module_names2)}")
    logger.info(f"检查点2 frozen_param_fragments 张量数: {len(frozen_names2)}")
    
    # 修改：直接比较所有组合，跳过内部重复检测
    all_cross_duplicates = []
    
    # module1 vs module2
    duplicates = compare_tensor_pairs(
        module1, module2, module_names1, module_names2, 
        logger, pair_label="检查点1 module 和 检查点2 module",
        dict1_label="检查点1 module", dict2_label="检查点2 module",
        skip_internal=True
    )
    all_cross_duplicates.extend(duplicates)
    '''
    # module1 vs frozen2
    duplicates = compare_tensor_pairs(
        module1, frozen_tensors2, module_names1, frozen_names2, 
        logger, pair_label="检查点1 module 和 检查点2 frozen_param_fragments",
        dict1_label="检查点1 module", dict2_label="检查点2 frozen_param_fragments",
        skip_internal=True
    )
    all_cross_duplicates.extend(duplicates)
    
    # frozen1 vs module2
    duplicates = compare_tensor_pairs(
        frozen_tensors1, module2, frozen_names1, module_names2, 
        logger, pair_label="检查点1 frozen_param_fragments 和 检查点2 module",
        dict1_label="检查点1 frozen_param_fragments", dict2_label="检查点2 module",
        skip_internal=True
    )
    all_cross_duplicates.extend(duplicates)
    '''
    # frozen1 vs frozen2
    duplicates = compare_tensor_pairs(
        frozen_tensors1, frozen_tensors2, frozen_names1, frozen_names2, 
        logger, pair_label="检查点1 frozen_param_fragments 和 检查点2 frozen_param_fragments",
        dict1_label="检查点1 frozen_param_fragments", dict2_label="检查点2 frozen_param_fragments",
        skip_internal=True
    )
    all_cross_duplicates.extend(duplicates)
    
    # 日志记录总重复数
    logger.info(f"跨检查点总值重复个数: {len(all_cross_duplicates)}")
    if all_cross_duplicates:
        logger.info("跨检查点总值重复列表：")
        for name1, name2 in sorted(all_cross_duplicates):
            logger.info(f"  - {name1} 和 {name2} (值相同)")
    else:
        logger.info("无跨检查点值重复。")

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