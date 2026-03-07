#!/bin/bash
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
OUTPUT=$1
ZERO_STAGE=$2
if [ "$OUTPUT" == "" ]; then
    OUTPUT=./outputs/opt2.7b/
fi
if [ "$ZERO_STAGE" == "" ]; then
    ZERO_STAGE=2
fi
mkdir -p $OUTPUT

deepspeed main.py \
   --data_path /home/whl/download/huggingface/datasets/RyokoAI/ShareGPT52K/ /home/whl/download/huggingface/datasets/vicgalle/alpaca-gpt4/ /home/whl/download/huggingface/datasets/garage-bAInd/Open-Platypus/ /home/whl/download/huggingface/datasets/WizardLMTeam/WizardLM_evol_instruct_70k/ \
   --data_split 10,0,0 \
   --model_name_or_path /home/whl/download/huggingface/model/facebook/opt-2.7b/ \
   --per_device_train_batch_size 12 \
   --per_device_eval_batch_size 12 \
   --max_seq_len 1024 \
   --learning_rate 3e-4 \
   --weight_decay 0. \
   --num_train_epochs 4 \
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
   --lora_module_name decoder.layers. \
   --only_optimize_lora \
   &> $OUTPUT/opt2.7B_deltacheckckpt_newdataset_20260206.log
