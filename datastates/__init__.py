from importlib import import_module

_EXPORTS = {
    "CkptEngine": "datastates.ckpt.ckpt_engine",
    "Checkpointing": "datastates.llm.checkpointing",
    "parse_config": "datastates.llm.helper",
    "get_checkpoint_version": "datastates.llm.helper",
    "HOST_CACHE_SIZE": "datastates.llm.helper",
    "HOST_CACHE_SIZE_DEFAULT": "datastates.llm.helper",
    "CKPT_PARSER_THREADS": "datastates.llm.helper",
    "CKPT_PARSER_THREADS_DEFAULT": "datastates.llm.helper",
    "FAST_CACHE_INIT": "datastates.llm.helper",
    "FAST_CACHE_INIT_DEFAULT": "datastates.llm.helper",
    "PIN_HOST_CACHE": "datastates.llm.helper",
    "PIN_HOST_CACHE_DEFAULT": "datastates.llm.helper",
    "SUPPORTED_CONFIG_CLASSES": "datastates.llm.helper",
    "IS_DEEPSPEED_ENABLED": "datastates.llm.helper",
    "get_logger": "datastates.utils.datastates_logger",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORTS[name])
    return getattr(module, name)
