#!/bin/bash
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
OUTPUT=$1
ZERO_STAGE=$2
if [ "$OUTPUT" == "" ]; then
    OUTPUT=./outputs/deepseek/
fi
if [ "$ZERO_STAGE" == "" ]; then
    ZERO_STAGE=2
fi
mkdir -p $OUTPUT

deepspeed main.py \
   --data_path /home/whl/download/huggingface/datasets/Dahoas/full-hh-rlhf/ /home/whl/download/huggingface/datasets/Dahoas/rm-static/ /home/whl/download/huggingface/datasets/Dahoas/synthetic-instruct-gptj-pairwise/ /home/whl/download/huggingface/datasets/yitingxie/rlhf-reward-datasets/ \
   --data_split 6,2,2 \
   --model_name_or_path /home/whl/download/huggingface/model/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/ \
   --per_device_train_batch_size 24 \
   --per_device_eval_batch_size 24 \
   --max_seq_len 512 \
   --learning_rate 9.65e-6 \
   --weight_decay 0. \
   --num_train_epochs 12 \
   --gradient_accumulation_steps 1 \
   --lr_scheduler_type cosine \
   --num_warmup_steps 0 \
   --seed 1234 \
   --zero_stage $ZERO_STAGE \
   --deepspeed \
   --enable_tensorboard \
   --tensorboard_path $OUTPUT \
   --output_dir $OUTPUT \
   --lora_dim 8 \
   --lora_module_name layers. \
   --only_optimize_lora \
   &> $OUTPUT/ckpt_lora_analyzer_DeepSeek-R1-Distill-Qwen-1.5B_1227.log
