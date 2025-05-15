from huggingface_hub import HfApi

api = HfApi()
# 尝试获取本地 token 信息（不会实际联网）
token = api.token  # 读取优先级：env var → cache file
print("Token in use:", token)

