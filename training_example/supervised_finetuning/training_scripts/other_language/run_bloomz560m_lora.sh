#!/bin/bash
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
OUTPUT=$1
ZERO_STAGE=$2
if [ "$OUTPUT" == "" ]; then
    OUTPUT=./outputs/bloomz560m/
fi
if [ "$ZERO_STAGE" == "" ]; then
    ZERO_STAGE=0
fi
mkdir -p $OUTPUT

deepspeed main.py \
   --data_path /home/whl/download/huggingface/datasets/Dahoas/full-hh-rlhf/ \
   --data_split 6,2,2 \
   --model_name_or_path /home/whl/project/datastates/training_example/supervised_finetuning/outputs/bloomz560m/model_output_20251202_005557fourthsame \
   --per_device_train_batch_size 22 \
   --per_device_eval_batch_size 22 \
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
   --lora_module_name transformer.h. \
   --only_optimize_lora \
   &> $OUTPUT/ckpt_bloomz560m_datastates_lorachange1202fifthsame.log


