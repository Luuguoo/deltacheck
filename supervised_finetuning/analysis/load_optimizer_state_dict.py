import torch
import deepspeed
import logging
import os
from datetime import datetime


# ---------------------------
# 日志配置
# ---------------------------
def setup_logging(log_file):
    """
    设置日志记录器，将日志同时输出到文件和控制台。
    """
    logger = logging.getLogger('OptimizerStateLoader')
    logger.setLevel(logging.INFO)

    # 避免重复添加 handler
    if logger.hasHandlers():
        logger.handlers.clear()

    # 文件处理器
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 日志格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# ---------------------------
# 加载优化器状态字典
# ---------------------------
def load_checkpoint(file_path, logger):
    """
    Loads the optimizer state dictionary from a DeepSpeed checkpoint file.
    """
    from deepspeed.runtime.checkpoint_engine.datastates_checkpoint_engine import DataStatesCheckpointEngine
    checkpoint_engine = DataStatesCheckpointEngine(
        deepspeed_config={
            "train_batch_size": 8,
            "fp16": {"enabled": True},
        },
        rank=0
    )
    state = checkpoint_engine.load(file_path)
    return state

def log_dict_recursive(d, logger, indent=0):
    """
    递归打印字典内容，每层嵌套换行并缩进。
    
    Args:
        d (dict or list or other): 待打印对象
        logger (logging.Logger): 日志记录器
        indent (int): 缩进层级
    """
    prefix = "  " * indent
    if isinstance(d, dict):
        for key, value in d.items():
            logger.info(f"{prefix}{key}:")
            log_dict_recursive(value, logger, indent + 1)
    elif isinstance(d, list):
        for i, item in enumerate(d):
            logger.info(f"{prefix}[{i}]:")
            log_dict_recursive(item, logger, indent + 1)
    else:
        logger.info(f"{prefix}{d}")

# ---------------------------
# 主程序入口
# ---------------------------
if __name__ == "__main__":
    # 生成日志文件名
    log_dir = "./optimizer_state_dict_load_logs"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"optimizer_state_load_{timestamp}.log")

    # 初始化日志
    logger = setup_logging(log_file)
    logger.info("==== 开始加载优化器状态文件 ====")

    # 指定优化器状态文件路径
    optimizer_files = [
        "./checkpoints/bloomz-560m/datastates/bloomz-560m_onlylora_zero2_datastates_step_2/zero_pp_rank_0_mp_rank_00_optim_states.pt",
        "./checkpoints/bloomz-560m/datastates/bloomz-560m_onlylora_zero2_datastates_step_2/zero_pp_rank_1_mp_rank_00_optim_states.pt",
    ]

    for file_path in optimizer_files:
        logger.info(f"加载文件: {file_path}")
        if not os.path.exists(file_path):
            logger.warning(f"⚠️ 文件不存在: {file_path}")
            continue

        # 加载状态字典
        state = load_checkpoint(file_path, logger)

        # 打印详细信息
        logger.info("打印state:")
        for key, value in state.items():
            logger.info(f"{key}:")
            #logger.info(f"{value}\n")
            log_dict_recursive(value, logger, indent=1)

        logger.info(f"\n")

    logger.info("==== 全部优化器状态加载完成 ====")
