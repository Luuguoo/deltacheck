import deepspeed
import torch
from transformers import OPTForCausalLM, AutoTokenizer
from datasets import load_dataset
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 加载模型和tokenizer
model = OPTForCausalLM.from_pretrained("facebook/opt-1.3b")
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-1.3b")

# 加载数据集（示例使用WikiText）
dataset = load_dataset("wikitext", "wikitext-103-raw-v1")
train_dataset = dataset["train"]

# 数据预处理（示例）
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)

tokenized_dataset = train_dataset.map(tokenize_function, batched=True)

# DeepSpeed配置（直接嵌入或从ds_config.json加载）
ds_config = {
    "train_batch_size": 8,
    "train_micro_batch_size_per_gpu": 2,
    "gradient_accumulation_steps": 1,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-4
        }
    },
    "fp16": {
        "enabled": True
    },
    "zero_optimization": {
        "stage": 0
    },
    "pipeline": {
        "enabled": True,
        "num_stages": 4  # 假设使用4个GPU
    },
    "checkpoint": {
        "save_interval": 500
    }
}

# 初始化DeepSpeed
model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    model_parameters=model.parameters(),
    config=ds_config
)

# 训练循环（示例）
num_training_steps = 10000
for step in range(num_training_steps):
    # 获取数据（此处为简化示例，实际需使用DataLoader）
    inputs = tokenized_dataset[step % len(tokenized_dataset)]
    inputs = {k: torch.tensor(v).unsqueeze(0).cuda() for k, v in inputs.items() if k in ["input_ids", "attention_mask"]}

    # 前向传播
    outputs = model_engine(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss

    # 反向传播和优化
    model_engine.backward(loss)
    model_engine.step()

    # 每500次迭代保存检查点
    if step % 500 == 0 and step > 0:
        model_engine.save_checkpoint(save_dir="./checkpoints", tag=f"step_{step}")
        print(f"Checkpoint saved at step {step}")

print("Training completed!")
