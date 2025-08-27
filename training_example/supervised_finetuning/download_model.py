import argparse
import os
from huggingface_hub import snapshot_download, login


def get_hf_token():
    """
    获取 HuggingFace Token:
    1. 优先从环境变量 HF_TOKEN 读取
    2. 如果没有，再尝试 ~/.huggingface/token
    3. 如果都没有，则提示用户使用 huggingface-cli login 登录
    """
    token = os.environ.get("HF_TOKEN", None)
    if token:
        return token

    token_path = os.path.expanduser("~/.huggingface/token")
    if os.path.exists(token_path):
        with open(token_path, "r") as f:
            token = f.read().strip()
        return token

    print("未找到 HuggingFace Token，请先运行:")
    print("   huggingface-cli login")
    return None


def download_model(model_name_or_path: str, local_dir: str = "./models"):
    """
    下载 HuggingFace 上的模型到本地
    """
    token = get_hf_token()
    if token:
        login(token=token)

    model_path = snapshot_download(
        repo_id=model_name_or_path,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
        token=token  # 传入 token，以防需要授权
    )
    print(f"模型已下载到: {model_path}")
    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 HuggingFace 模型到本地")
    parser.add_argument(
        "model_name_or_path",
        type=str,
        help="模型名称或路径，例如meta-llama/Llama-3.2-3B"
    )
    parser.add_argument(
        "--local_dir",
        type=str,
        default="/var/lib/libvirt/vmdi/whl/model/",
        help="保存到本地的目录，默认 /var/lib/libvirt/vmdi/whl/model/"
    )

    args = parser.parse_args()
    download_model(args.model_name_or_path, args.local_dir)

