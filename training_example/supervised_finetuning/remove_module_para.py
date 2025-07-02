import torch
import deepspeed

def load_checkpoint(file_path):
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
    }, rank=0)
    state = checkpoint_engine.load(file_path)
    return state

if __name__ == "__main__":
    
    file_path = "./checkpoints/bloomz-560m_onlylora_zero2_datastates_step_502/mp_rank_00_model_states_111.pt"
    #file_path = "./checkpoints/bloomz-560m_full_zero2_datastates_step_202/mp_rank_00_model_states.pt"
    # 加载状态字典
    state = load_checkpoint(file_path)
    # 打印state并过滤module中的项
    print("打印state:")
    # 初始化计数器，统计带lora和不带lora的项
    lora_count = 0
    non_lora_count = 0
    # 检查state是否包含module键

    if 'frozen_param_fragments' in state:
        # 创建新的字典，仅保留module中key含"lora"的项
        filtered_module = {k: v for k, v in state['frozen_param_fragments'].items() if 'lora' in k}
        # 统计带lora和不带lora的项
        for key in state['module'].keys():
            if 'lora' in key:
                lora_count += 1
            else:
                non_lora_count += 1
        # 更新state['module']为过滤后的字典 
        state['frozen_param_fragments'] = filtered_module
    # 打印过滤后的state内容
    for key, value in state.items():
        print(f"{key}: {value}")
    # 打印lora和非lora项的统计结果
    print(f"含'lora'的项数: {lora_count}")
    print(f"不含'lora'的项数: {non_lora_count}")

        # 将修改后的state写回检查点文件
    try:
        from deepspeed.runtime.checkpoint_engine.datastates_checkpoint_engine import DataStatesCheckpointEngine
        checkpoint_engine = DataStatesCheckpointEngine(deepspeed_config={
            "train_batch_size": 8,
            "fp16": {"enabled": True},
            # 其他必要的配置项...
        }, rank=0)

        # 指定输出文件路径（可选择覆盖原文件或使用新文件）
        #output_file = file_path  # 覆盖原文件
        output_file = file_path.replace(".pt", "_filtered.pt")  # 保存为新文件
        # 使用checkpoint_engine保存修改后的state
        checkpoint_engine.save(state, output_file)
        # 记录保存成功的消息
        print(f"修改后的state已成功保存到: {output_file}")
    except Exception as e:
        # 记录保存失败的错误信息
        print(f"保存检查点失败: {e}")
