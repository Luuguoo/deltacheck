import torch
import deepspeed
import logging
import os
from datetime import datetime

# 配置日志记录器，输出到文件和控制台
def setup_logging(log_file):
    """
    设置日志记录器，将日志同时输出到文件和控制台。
    
    Args:
        log_file (str): 日志文件的路径。
    """
    logger = logging.getLogger('CheckpointLoader')
    logger.setLevel(logging.INFO)
    
    # 创建文件处理器，写入日志文件
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # 创建控制台处理器，输出到控制台
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置日志格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加处理器到日志记录器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def load_checkpoint(file_path, logger):
    """
    Loads the state dictionary from a DeepSpeed checkpoint file.

    Args:
        file_path (str): The path to the checkpoint file (e.g., 'mp_rank_00_model_states.pt').

    Returns:
        dict: The state dictionary containing the model's state and other saved information.
    """
    from deepspeed.runtime.checkpoint_engine.datastates_checkpoint_engine import DataStatesCheckpointEngine
    checkpoint_engine = DataStatesCheckpointEngine(deepspeed_config={
        "train_batch_size": 8,
        "fp16": {"enabled": True},
        # 其他必要的配置项...
    },rank=0)
    state = checkpoint_engine.load(file_path)
    return state

# Example usage
if __name__ == "__main__":
    # 生成日志文件名，基于当前时间
    log_dir = "./load_model_states_logs"
    os.makedirs(log_dir, exist_ok=True)  # 确保日志目录存在
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"checkpoint_load_{timestamp}.log")

    # 初始化日志记录器
    logger = setup_logging(log_file)

    # 记录程序开始
    logger.info("开始加载检查点文件")

    # checkpoint file 路径
    #file_path = "/var/lib/libvirt/vmdi/whl/checkpoints/checkpoints/zero2_datastates_step_2/mp_rank_00_model_states.pt"
    #file_path = "./checkpoints/llama/llama3.2_1b_onlylora_zero2_datastates_step_102/mp_rank_00_model_states.pt"
    file_path = "/home/whl/project/datastates/training_example/supervised_finetuning/checkpoint2/opt2.7B/datastates/opt2.7B_zero2_datastates_step_102/mp_rank_00_model_states.pt"
    #file_path = "./checkpoints/llama3/datastates/checkpoint_llama3_1B_onlylora_zero2_datastates_step_8002/mp_rank_00_model_states.pt"
    #file_path = "./checkpoints/llama3.2-1b/datastates/llama3.2-1b_onlylora_zero2_datastates_step_2/mp_rank_00_model_states.pt"
    #file_path = "./checkpoints/opt6.7b/datastates/opt6.7b_onlylora_zero2_datastates_step_202/mp_rank_00_model_states.pt"

    # 加载状态字典
    state = load_checkpoint(file_path, logger)

    # 记录状态字典的打印信息
    logger.info("打印state:")

    for key, value in state.items():
        logger.info(f"{key}: {value}")

    # 记录程序结束
    logger.info("检查点加载和日志记录完成")
