"""
用于加载DeepSpeed检查点文件中的模型参数状态，
并分析 state['module'] 与 state['frozen_param_fragments'] 是否存在重复存储，
支持两个检查点间的重复张量对比分析。
"""
import os
import argparse
import logging
from datetime import datetime
from typing import Any, Dict, Tuple, List

import torch
import deepspeed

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


# 比较两组张量
def find_duplicates(group1: Dict[str, torch.Tensor], 
                    group2: Dict[str, torch.Tensor], 
                    prefix1: str = "",
                    prefix2: str = "") -> List[Tuple[str, str]]:
    """
    比较两组张量（可以是同一个 group 内部，也可以是跨 group），找到值相同的张量。
    prefix1 / prefix2 用于在 key 前加标识，例如 module[...] 或 frozen_param_fragments[...]
    """
    duplicates = []
    keys1 = list(group1.keys())
    keys2 = list(group2.keys())

    same_group = group1 is group2  # 如果 group1 == group2，只比较上三角避免重复

    for i, k1 in enumerate(keys1):
        start_j = i + 1 if same_group else 0
        for j in range(start_j, len(keys2)):
            k2 = keys2[j]
            if torch.equal(group1[k1], group2[k2]):
                k1_fmt = f"{prefix1}{k1}]"
                k2_fmt = f"{prefix2}{k2}]"
                duplicates.append((k1_fmt, k2_fmt))
    return duplicates


# 单个检查点的重复张量检查
def check_duplicates(state: Dict[str, Any], logger: logging.Logger) -> List[Tuple[str, str]]:
    if "module" not in state or "frozen_param_fragments" not in state:
        logger.warning("state 中缺少必要键，无法分析。")
        return []

    module = {k: v for k, v in state["module"].items() if isinstance(v, torch.Tensor)}
    frozen = get_tensor_from_frozen(state["frozen_param_fragments"])

    # 分类查找
    dup_module = find_duplicates(module, module, "module[", "module[")
    dup_frozen = find_duplicates(frozen, frozen, "frozen_param_fragments[", "frozen_param_fragments[")
    dup_cross = find_duplicates(module, frozen, "module[", "frozen_param_fragments[")

    # 打印分组结果
    logger.info(f"module 内部重复张量个数: {len(dup_module)}")
    for k1, k2 in dup_module:
        logger.info(f"{k1} 和 {k2} (值相同)")

    logger.info(f"frozen_param_fragments 内部重复张量个数: {len(dup_frozen)}")
    for k1, k2 in dup_frozen:
        logger.info(f"{k1} 和 {k2} (值相同)")

    logger.info(f"跨组重复张量个数: {len(dup_cross)}")
    for k1, k2 in dup_cross:
        logger.info(f"{k1} 和 {k2} (值相同)")

    total = len(dup_module) + len(dup_frozen) + len(dup_cross)
    logger.info(f"总重复张量个数: {total}")

    return dup_module + dup_frozen + dup_cross


# 两个检查点之间的对比
def compare_duplicates(state1: Dict[str, Any], state2: Dict[str, Any], logger: logging.Logger):
    module1 = {k: v for k, v in state1["module"].items() if isinstance(v, torch.Tensor)}
    module2 = {k: v for k, v in state2["module"].items() if isinstance(v, torch.Tensor)}

    frozen1 = get_tensor_from_frozen(state1["frozen_param_fragments"])
    frozen2 = get_tensor_from_frozen(state2["frozen_param_fragments"])

    # 分类查找
    dup_module = find_duplicates(module1, module2, "检查点1 module[", "检查点2 module[")
    dup_frozen = find_duplicates(frozen1, frozen2, "检查点1 frozen_param_fragments[", "检查点2 frozen_param_fragments[")

    # 打印分组结果
    logger.info(f"检查点间 module 重复张量个数: {len(dup_module)}")
    for k1, k2 in dup_module:
        logger.info(f"{k1} 和 {k2} (值相同)")

    logger.info(f"检查点间 frozen_param_fragments 重复张量个数: {len(dup_frozen)}")
    for k1, k2 in dup_frozen:
        logger.info(f"{k1} 和 {k2} (值相同)")

    total = len(dup_module) + len(dup_frozen)
    logger.info(f"两个检查点之间重复张量总个数: {total}")

    return dup_module + dup_frozen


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
        check_duplicates(state1, logger)

        logger.info("\n========== 分析第二个检查点 ==========")
        state2 = load_ckpt(ckpts[1], logger)
        check_duplicates(state2, logger)

        logger.info("\n========== 比较两个检查点的重复张量 ==========")
        compare_duplicates(state1, state2, logger)
    else:
        logger.error("只支持传入一个或两个检查点文件。")

    logger.info("检查点分析完成。")
    end_time = datetime.now()
    logger.info(f"总耗时: {end_time - start_time}")

if __name__ == "__main__":
    main()
