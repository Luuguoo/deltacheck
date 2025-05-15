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
    },rank=0)
    state = checkpoint_engine.load(file_path)
    return state


# Example usage
if __name__ == "__main__":
    # Specify the path to the checkpoint file
    #file_path = "./checkpoints/bloomz-560m_onlylora_zero2_datastates_step_102/mp_rank_00_model_states.pt"
    file_path = "./checkpoints/bloomz-560m_full_zero2_datastates_step_202/mp_rank_00_model_states.pt"
    # Load the state dictionary
    state = load_checkpoint(file_path)
    # Print the keys in the state dictionary to verify the contents
    print("打印state :")
    #for key in state.keys():
    #    print(key)
    for key, value in state.items():
        print(f"{key}: {value}")
