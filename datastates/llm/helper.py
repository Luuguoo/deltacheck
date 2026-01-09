import sys
sys.path.append('/home/whl/project/datastates')
from datastates.llm.deepspeed.helper import parse_ds_config, get_ds_checkpoint_version

HOST_CACHE_SIZE="host_cache_size"
HOST_CACHE_SIZE_DEFAULT=0
CKPT_PARSER_THREADS="parser_threads"    # 检查点解析线程数
CKPT_PARSER_THREADS_DEFAULT=4
FAST_CACHE_INIT="fast_cache_init"   # 是否启用快速缓存初始化
FAST_CACHE_INIT_DEFAULT=False
PIN_HOST_CACHE="pin_host_cache" # 是否将主机缓存固定
PIN_HOST_CACHE_DEFAULT=True
SUPPORTED_CONFIG_CLASSES = tuple(["dict", "OrderedDict", "DeepSpeedConfig"])    # 支持的配置类

# Global variables
IS_DEEPSPEED_ENABLED = False

# 获取配置类型
def get_config_type(config) -> str:
    config_class = str(type(config))
    # str(type(config)) 可能是 <class '__main__.DeepSpeedConfig'>，所以只需要提取字符串的最后一部分
    if 'DeepSpeedConfig' in config_class:
        return 'DeepSpeedConfig'
    elif 'dict' in config_class or 'OrderedDict' in config_class:
        return 'dict'
    raise Exception(f"Config class ({config_class}) not supported. Please use from {SUPPORTED_CONFIG_CLASSES}.")

# 解析配置
def parse_config(config) -> dict:
    global IS_DEEPSPEED_ENABLED
    config_class = get_config_type(config)
    result = {
        HOST_CACHE_SIZE: HOST_CACHE_SIZE_DEFAULT,
        CKPT_PARSER_THREADS: CKPT_PARSER_THREADS_DEFAULT,
        # 未来可以添加选项进行异步memset和允许未固定的主机内存
        # FAST_CACHE_INIT: FAST_CACHE_INIT_DEFAULT,
        # PIN_HOST_CACHE: PIN_HOST_CACHE_DEFAULT
    }
    
    if config_class == "DeepSpeedConfig":
        checkpointing_config = parse_ds_config(config)  # 如果是DeepSpeedConfig，解析DeepSpeed配置
        IS_DEEPSPEED_ENABLED = True
    elif config_class == "dict":
        checkpointing_config = config         
    # 更新结果字典中的值
    for k, _ in result.items():
        if k in checkpointing_config:
            result[k] = checkpointing_config[k]
    return result
    
    # 获取检查点版本
def get_checkpoint_version(ckpt_path, last_version=-1) -> int:
    version = last_version + 1
    if IS_DEEPSPEED_ENABLED:
        version = get_ds_checkpoint_version(ckpt_path, last_version)    # 如果启用了DeepSpeed，通过DeepSpeed获取版本号
    return version

