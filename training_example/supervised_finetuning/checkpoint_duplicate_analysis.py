"""
用于加载DeepSpeed检查点文件中的模型参数状态，
并分析状态字典中`state['module']` 与 `state['frozen_param_fragments']` 两部分张量是否存在重复存储，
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
    #加载DeepSpeed检查点文件，返回state字典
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
    duplicate_names = []
    for name, tensor in module.items():
        if isinstance(tensor, torch.Tensor) and name in frozen_tensors:
            frozen_tensor = frozen_tensors[name]
            if torch.equal(tensor, frozen_tensor):  # 对比值是否相同
                duplicate_names.append((name, name))
                logger.info(f"重复张量: module[{name}] 和 frozen_param_fragments[{name}]")

    logger.info(f"module 张量数: {len([k for k in module if isinstance(module[k], torch.Tensor)])}")
    logger.info(f"frozen_param_fragments 张量数: {len(frozen_tensors)}")
    logger.info(f"重复张量个数: {len(duplicate_names)}")
    return duplicate_names

# 对比两个检查点的重复张量结果
def compare_duplicates(dup1: List[Tuple[str, str]], dup2: List[Tuple[str, str]], logger: logging.Logger):
    names1 = set(name for name, _ in dup1)
    names2 = set(name for name, _ in dup2)
    common = names1 & names2
    logger.info(f"两个检查点之间重复张量个数: {len(common)}")
    for name in sorted(common):
        logger.info(f"重复张量: {name}")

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
        compare_duplicates(dup1, dup2, logger)
    else:
        logger.error("只支持传入一个或两个检查点文件。")

    logger.info("检查点分析完成。")
    end_time = datetime.now()
    logger.info(f"总耗时: {end_time - start_time}")

if __name__ == "__main__":
    main()

