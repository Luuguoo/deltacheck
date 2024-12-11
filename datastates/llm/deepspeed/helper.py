import re
# parse_ds_config 函数用于验证和解析 DeepSpeed 配置文件中的 datastates 配置。
def parse_ds_config(config):
    assert config is not None, "DeepSpeed config cannot be set to None"
    assert config.datastates_config is not None, "DeepSpeed config does not have a datastates_config object"
    assert config.datastates_config.enabled==True, "Datastates is not enabled in DeepSpeed config file"
    
        # Add additional checks about deepspeed, such as which ZeRO stage is supported, 
        # NVMe or CPU offloading of params, optimizer, universal checkpoint loading, etc.
    if hasattr(config, "zero_config") and hasattr(config.zero_config, "offload_param") and config.zero_config.offload_param is not None:
        assert config.zero_config.offload_param.device in (None, "none"), "CPU or NVMe offloaded parameter checkpointing is not yet supported/tested"
    if hasattr(config, "zero_config") and hasattr(config.zero_config, "offload_optimizer") and config.zero_config.offload_optimizer is not None:
        assert config.zero_config.offload_optimizer.device in (None, "none"), "CPU or NVMe offloaded optimizer checkpointing is not yet supported/tested"
    if hasattr(config, "load_universal_checkpoint") and config.load_universal_checkpoint is not None:
        assert config.load_universal_checkpoint is False, "Universal checkpointing loading is not yet supported/tested"  
    
    return config.datastates_config.config 
# get_ds_checkpoint_version 函数从 ckpt_path 中提取 DeepSpeed 生成的检查点版本号。
def get_ds_checkpoint_version(ckpt_path, last_version=-1) -> int:
    version = last_version+1
    deepspeed_folder_pattern = r"/global_step\d+/"
    match = re.search(deepspeed_folder_pattern, ckpt_path)
    if bool(match):
        try:
            # 如果使用 deepspeed，从路径名中提取版本号，deepspeed 会将检查点存储在格式为 
            # `/path-to-ckpt-folder/global_step{version}/filename.pt` 的目录路径中
            version = int(ckpt_path.split("/")[-2].replace('global_step', ''))
        except Exception as exc:
            # 如果未使用 deepspeed，则使用静态版本号。
            pass
    return version