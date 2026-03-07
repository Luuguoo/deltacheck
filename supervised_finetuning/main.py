#!/usr/bin/env python
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
import argparse
import math

import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset 
from torch.utils.data.distributed import DistributedSampler

from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
    SchedulerType,
    default_data_collator,
    get_scheduler,
)

import deepspeed
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from deepspeed import get_accelerator

from dschat.utils.data.data_utils import create_prompt_dataset
from dschat.utils.utils import print_rank_0, to_device, save_hf_format, set_random_seed, get_all_reduce_mean, get_optimizer_grouped_parameters, save_zero_three_model, load_hf_tokenizer
from dschat.utils.ds_utils import get_train_ds_config
from dschat.utils.module.lora import convert_linear_layer_to_lora, convert_lora_to_linear_layer, only_optimize_lora_parameters, make_model_gradient_checkpointing_compatible
from dschat.utils.model.model_utils import create_hf_model, causal_lm_model_to_fp32_loss
from dschat.utils.perf import print_throughput

from deepspeed.pipe import PipelineModule

from peft import LoraConfig, get_peft_model

import torch.nn as nn

import os

#from lora_change_tracker.tracker import LoRAChangeTracker
#from lora_change_tracker.HMM_Lookup_Predictor import HMMLookupPredictor
#from HMM.hmm_predictor import OnlineHMMPredictor

from lora_change_tracker.tracker_qkv import LoRAChangeTracker
from lora_change_tracker.lora_freezer import LoRAFreezeController
import csv

from datetime import datetime
import time
import json



def parse_args():
    parser = argparse.ArgumentParser(
        description=
        "Finetune a transformers model on a causal language modeling task")
    parser.add_argument('--data_path',
                        nargs='*',
                        default=['Dahoas/rm-static'],
                        help='Path to the training dataset. Accepted format:'
                        '1) a single data path, 2) multiple datasets in the'
                        'form: dataset1-path dataset2-path ...')
    
    #添加新的chat_path参数
    parser.add_argument('--chat_path',
                        type=str,
                        default=None,
                        help='Path to the local chat data directory containing train.json and eval.json for LocalJsonFileDataset.')


    parser.add_argument('--data_split',
                        type=str,
                        default='2,4,4',
                        help='Comma-separated list of proportions for training'
                        'phase 1, 2, and 3 data. For example the split `6,2,2`'
                        'will use 60%% of data for phase 1, 20%% for phase 2'
                        'and 20%% for phase 3.')
    parser.add_argument(
        '--sft_only_data_path',
        nargs='*',
        default=[],
        help='Path to the dataset for only using in SFT phase.')
    parser.add_argument(
        '--data_output_path',
        type=str,
        default='/tmp/data_files/',
        help=
        'Where to store the data-related files such as shuffle index. This needs to be on a local storage of a node (not on a shared storage)'
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help=
        "Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=512,
        help="The maximum sequence length.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help=
        "Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay",
                        type=float,
                        default=0.,
                        help="Weight decay to use.")
    parser.add_argument("--num_train_epochs",
                        type=int,
                        default=1,
                        help="Total number of training epochs to perform.")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help=
        "Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="cosine",
        help="The scheduler type to use.",
        choices=[
            "linear", "cosine", "cosine_with_restarts", "polynomial",
            "constant", "constant_with_warmup"
        ],
    )
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=0,
        help="Number of steps for the warmup in the lr scheduler.")
    parser.add_argument("--output_dir",
                        type=str,
                        default=None,
                        help="Where to store the model.")
    parser.add_argument("--seed",
                        type=int,
                        default=1234,
                        help="A seed for reproducible training.")
    parser.add_argument("--local_rank",
                        type=int,
                        default=-1,
                        help="local_rank for distributed training on gpus")
    parser.add_argument('--gradient_checkpointing',
                        action='store_true',
                        help='Enable HF gradient checkpointing for model.')
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="If dropout configured, use it. "
        "Otherwise, keep the default dropout configuration of the model.")
    # deepspeed features
    parser.add_argument('--offload',
                        action='store_true',
                        help='Enable ZeRO Offload techniques.')
    parser.add_argument('--dtype',
                        type=str,
                        default='bf16',
                        choices=['fp16', 'bf16'],
                        help='Training data type')
    parser.add_argument(
        '--zero_stage',
        type=int,
        default=0,
        help='ZeRO optimization stage for Actor model (and clones).')
    ## LoRA for efficient training setting
    parser.add_argument("--lora_dim",
                        type=int,
                        default=0,
                        help="If > 0, use LoRA for efficient training.")
    parser.add_argument("--lora_module_name",
                        type=str,
                        default="decoder.layers.",
                        help="The scope of LoRA.")
    parser.add_argument('--only_optimize_lora',
                        action='store_true',
                        help='Only optimize the LoRA parameters.')
    parser.add_argument(
        "--lora_learning_rate",
        type=float,
        default=5e-4,
        help=
        "Initial LoRA learning rate (after the potential warmup period) to use."
    )
    ## low precision
    parser.add_argument(
        '--compute_fp32_loss',
        action='store_true',
        help='Relevant for low precision dtypes (fp16, bf16, etc.). '
        'If specified, loss is calculated in fp32.')
    ## Tensorboard logging
    parser.add_argument('--enable_tensorboard',
                        action='store_true',
                        help='Enable tensorboard logging')
    parser.add_argument('--tensorboard_path',
                        type=str,
                        default="step1_tensorboard")
    ## Tokenizer
    parser.add_argument(
        "--add_eot_token",
        action='store_true',
        help="Add `eot_token` as additional special token to tokenizer")
    parser.add_argument(
        "--eot_token",
        type=str,
        default="<|endoftext|>",
        help="Specify the format of the `eot_token`",
    )
    ## Print loss
    parser.add_argument('--print_loss',
                        action='store_true',
                        help='Prints loss at each step.')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    return args

# 方式1：定义函数计算参数
def count_parameters(model):
    """Calculate the total number of parameters in the model."""
    total_params = sum(p.numel() for p in model.parameters())
    return total_params

def count_lora_parameters(model, force_optimize_params=[]):
    """Calculate the number of LoRA parameters in the model."""
    lora_params = 0
    #for name, module in model.named_modules():
    for name, param in model.named_parameters():
        if "lora_right_weight" in name or "lora_left_weight" in name or name in force_optimize_params:
            lora_params += param.numel()
    return lora_params

def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args = parse_args()

    if args.local_rank == -1:
        device = torch.device(get_accelerator().device_name())
    else:
        get_accelerator().set_device(args.local_rank)
        device = torch.device(get_accelerator().device_name(), args.local_rank)
        # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        # torch.distributed.init_process_group(backend='nccl')
        deepspeed.init_distributed()

    args.global_rank = torch.distributed.get_rank()

    ds_config = get_train_ds_config(offload=args.offload,
                                    dtype=args.dtype,
                                    stage=args.zero_stage,
                                    enable_tensorboard=args.enable_tensorboard,
                                    tb_path=args.tensorboard_path,
                                    tb_name="step1_model"
                                    #pipeline=True,  # 启用 Pipeline Parallelism
                                    #pipeline_num_stages=torch.distributed.get_world_size()  # 设置 stage 数量等于 GPU 数量
                                    )
    ds_config[
        'train_micro_batch_size_per_gpu'] = args.per_device_train_batch_size
    ds_config[
        'train_batch_size'] = args.per_device_train_batch_size * torch.distributed.get_world_size(
        ) * args.gradient_accumulation_steps
    ds_config[
       'datastates_ckpt'] = {
           "host_cache_size": 16
    }
    # If passed along, set the training seed now.
    set_random_seed(args.seed)

    torch.distributed.barrier()

    # load_hf_tokenizer will get the correct tokenizer and set padding tokens based on the model family
    additional_special_tokens = args.eot_token if args.add_eot_token else None
    tokenizer = load_hf_tokenizer(args.model_name_or_path,
                                  fast_tokenizer=True,
                                  add_special_tokens=additional_special_tokens)

    model = create_hf_model(AutoModelForCausalLM,
                            args.model_name_or_path,
                            tokenizer,
                            ds_config,
                            dropout=args.dropout)
    # pre-training：
    #print_rank_0(f"Loading config from {args.model_name_or_path} and initializing from scratch...", args.global_rank)
    
    # 1. 加载配置（只读 config.json）
    #model_config = AutoConfig.from_pretrained(args.model_name_or_path)
    
    # 2. 应用 Dropout 参数 (如果 args 中指定了)
    #if args.dropout is not None:
    #    model_config.dropout = args.dropout
        
    # 3. 从配置初始化模型（权重是随机的）
    #model = AutoModelForCausalLM.from_config(model_config)
    
    # 4. 如果 tokenizer 添加了新 token（如 eot_token），需要调整 embedding 大小
    #model.resize_token_embeddings(len(tokenizer))
    #pre-training 修改结束

    # 打印模块
#    for name, module in model.named_modules():
#        print(f"model name:{name}")
#        if isinstance(module, nn.Linear):
#            print(f"{name} 是一个 nn.Linear 层")
#        else:
#            print(f"{name} 不是 nn.Linear")

    # 打印模型参数名
    for name, param in model.named_parameters():
        print(name, param.requires_grad)


    if args.compute_fp32_loss:
        print_rank_0(
            f"Using model {model.__class__.__name__} with loss in fp32",
            args.global_rank)
        causal_lm_model_to_fp32_loss(model)

    if args.lora_dim > 0:
        model = convert_linear_layer_to_lora(model, args.lora_module_name,
                                             args.lora_dim)
        if args.only_optimize_lora:
            print(f"只训练LoRA参数{args.only_optimize_lora}")
            model = only_optimize_lora_parameters(model)
            model = make_model_gradient_checkpointing_compatible(model)

    # 方式1
    total_params = count_parameters(model)
    lora_params = count_lora_parameters(model)
    print_rank_0(f"Total parameters: {total_params}", args.global_rank)
    print_rank_0(f"LoRA parameters: {lora_params}", args.global_rank)
    if total_params > 0:
        ratio = (lora_params / total_params) * 100
        print_rank_0(f"LoRA parameters ratio: {ratio:.2f}%", args.global_rank)

    # Prepare the data
    train_phase = 1
    train_dataset, eval_dataset = create_prompt_dataset(
        args.local_rank,
        args.data_path,
        args.data_split,
        args.data_output_path,
        train_phase,
        args.seed,
        tokenizer,
        args.max_seq_len,
        end_of_conversation_token=tokenizer.eos_token,
        sft_only_data_path=args.sft_only_data_path,
        chat_path=args.chat_path  # 新增chat_path参数
    )

    # 按百分比对数据集进行切片
    keep_ratio = 1.0
    if keep_ratio < 1.0:
        total_len = len(train_dataset)
        subset_len = int(total_len * keep_ratio)
        
        # 生成随机索引以随机采样 (建议)
        # 设置seed保证多卡训练时各卡切分一致 (非常重要)
        np.random.seed(args.seed) 
        indices = np.random.choice(total_len, subset_len, replace=False)
        
        # 或者仅仅取前 N 个 (简单粗暴)
        # indices = range(subset_len)

        print_rank_0(f"Reducing dataset size from {total_len} to {subset_len} (Ratio: {keep_ratio})", args.global_rank)
        train_dataset = Subset(train_dataset, indices)
    # 对验证集切片
    eval_subset_len = int(len(eval_dataset) * 0.2)
    eval_dataset = Subset(eval_dataset, range(eval_subset_len))

    # DataLoaders creation:
    if args.local_rank == -1:
        train_sampler = RandomSampler(train_dataset)
        eval_sampler = SequentialSampler(eval_dataset)
    else:
        train_sampler = DistributedSampler(train_dataset)
        eval_sampler = DistributedSampler(eval_dataset)
    train_dataloader = DataLoader(train_dataset,
                                  collate_fn=default_data_collator,
                                  sampler=train_sampler,
                                  batch_size=args.per_device_train_batch_size)
    eval_dataloader = DataLoader(eval_dataset,
                                 collate_fn=default_data_collator,
                                 sampler=eval_sampler,
                                 batch_size=args.per_device_eval_batch_size)

    def evaluation(model, eval_dataloader):
        model.eval()
        losses = 0
        for step, batch in enumerate(eval_dataloader):
            batch = to_device(batch, device)
            with torch.no_grad():
                outputs = model(**batch)

            loss = outputs.loss
            losses += loss.float()
        losses = losses / (step + 1)
        try:
            losses = get_all_reduce_mean(losses)
        except:
            pass
        try:
            perplexity = torch.exp(losses).item()
        except OverflowError:
            perplexity = float("inf")
        return perplexity, losses.item()

    def get_timestamp():
        # 返回 [YYYY-MM-DD HH:MM:SS,mmm] 格式的时间戳
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]

    # Split weights in two groups, one with weight decay and the other not.
    optimizer_grouped_parameters = get_optimizer_grouped_parameters(
        model, args.weight_decay, args.lora_learning_rate)

    AdamOptimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
    optimizer = AdamOptimizer(optimizer_grouped_parameters,
                              lr=args.learning_rate,
                              betas=(0.9, 0.95))

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps)
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.num_train_epochs * num_update_steps_per_epoch,
    )

    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
        lr_scheduler=lr_scheduler,
        dist_init_required=True)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Train!
    print_rank_0("***** Running training *****", args.global_rank)
    print_rank_0(
        f"***** Evaluating perplexity, Epoch {0}/{args.num_train_epochs} *****",
        args.global_rank)
    perplexity, eval_loss = evaluation(model, eval_dataloader)
    print_rank_0(f"ppl: {perplexity}, loss: {eval_loss}", args.global_rank)

    # 指定检查点文件夹路径
    checkpoint_dir = './checkpoints/bloomz-560m/datastates_exclude/'

# === 初始化追踪器 ===
    tracker = None
    #if args.global_rank == 0:
    mode = 'gradient_norm'
    print(f"Initializing LoRA Tracker in mode: {mode}")
        
    tracker = LoRAChangeTracker(
        output_dir='./lora_analysis_logs',
        model_name="opt-1.3B_newdataset_2S",   # 传入模型名
        enabled=True,             # 开启选项 
        monitor_mode=mode,
        abs_threshold=1e-5,
        rel_threshold=1e-4,
        plot_interval=200,   # 每 200 步画一次图
        measure_interval=50  # 每 50 步才采集一次梯度
    )

    # ===  初始化冻结控制器 ===
    # 所有 Rank 都需要初始化 freezer 对象，以便调用 execute_freeze

    freeze_config = {
        'Bottom': ['K'],   # 自动映射到 q_proj, k_proj
        #'Top': ['Q', 'O', 'FC2'],
        #'Mid': ['Q','K']
    }

    total_training_steps = len(train_dataloader) * args.num_train_epochs

    freezer = LoRAFreezeController(
        output_dir='./lora_analysis_logs', 
        freeze_config=freeze_config,
        enable_freeze=True,                # 设置为 True 开启测试
        freeze_step=int(total_training_steps * 0.266),  # 小数 0-1
        #freeze_step=int(80),
        model_type='opt-1.3B_newdataset_2S',
        total_layers=24                    #
    )
    # 增加一个标记，防止重复冻结
    model.has_frozen_kq = False

    # 检查是否存在检查点文件
    if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) >100000:
        print_rank_0(f"Loading checkpoint from {checkpoint_dir}", args.global_rank)
        # 加载检查点
        load_path, client_state = model.load_checkpoint(checkpoint_dir, tag='bloomz-560m_onlylora_zero2_datastates_step_602/', load_optimizer_states=True, load_lr_scheduler_states=True)
        if load_path is None:
            print_rank_0(f"Failed to load checkpoint from {checkpoint_dir}", args.global_rank)
        else:
            print_rank_0(f"Successfully loaded checkpoint from {load_path}", args.global_rank)
            # 恢复 global_steps
            if 'global_steps' in client_state:
                model.global_steps = client_state['global_steps']
                print_rank_0(f"Resuming training from step {model.global_steps}", args.global_rank)
    else:
        print_rank_0(f"No checkpoint found in {checkpoint_dir}, starting training from scratch", args.global_rank)

    eval_interval = 1500

    for epoch in range(args.num_train_epochs):
        print_rank_0(
            f"Beginning of Epoch {epoch+1}/{args.num_train_epochs}, Total Micro Batches {len(train_dataloader)}",
            args.global_rank)
        model.train()
        
        for step, batch in enumerate(train_dataloader):
            print_rank_0(f"[{get_timestamp()}][训练迭代]Step:{model.global_steps} Step Start------------------", args.global_rank)
            start = time.time()

            current_step = model.global_steps

            # 检查并执行冻结 (所有 Rank 必须同步执行)
            # 逻辑：开启冻结开关 AND 到达时间 AND 还没冻过
            if freezer.enable_freeze and model.global_steps >= freezer.freeze_step and not model.has_frozen_kq:
                
                # 为了防止 DeepSpeed 进程不同步，先设置个 Barrier
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                
                if args.global_rank == 0:
                    print(f"Global Rank {args.global_rank}: Executing Freeze...")
                
                # 调用 freezer 的核心逻辑 (含耗时打印)
                # 传入 model.module 以绕过 DeepSpeed 包装，直接操作参数
                freezer.execute_freeze(model.module)
                
                # 标记已完成
                model.has_frozen_kq = True
                
                # 再次 Barrier 确保大家都冻结完了再继续
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                    
            # ===============================

            batch = to_device(batch, device)
            #outputs = model(batch, use_cache=False)  # PipelineModule 前向传播
            outputs = model(**batch, use_cache=False)
            loss = outputs.loss
            if args.print_loss:
                print(
                    f"Epoch: {epoch}, Step: {model.global_steps}, Rank: {torch.distributed.get_rank()}, loss = {loss}"
            )
            
            # 测量单次迭代反向传播时间
            start_backward = time.time()
            model.backward(loss)
            end_backward = time.time()
            backward_time = end_backward - start_backward
            print_rank_0(f"[{get_timestamp()}][训练迭代]Step:{model.global_steps} Backward pass time: {backward_time} seconds", args.global_rank)
            # 记录参数变化 ===
            if tracker is not None:
                tracker.step(model.module, model.global_steps)
            # ============================
            model.step()
            end = time.time()

            if torch.distributed.get_rank() == 0:
                print_throughput(model.module, args, end - start,
                                 args.global_rank)
            
            # 每隔 eval_interval 步进行一次评估
            if model.global_steps > 0 and model.global_steps % eval_interval == 0:
                print_rank_0(
                    f"***** Evaluating perplexity, Step {model.global_steps} *****",
                    args.global_rank)
                # 执行评估
                perplexity, eval_loss = evaluation(model, eval_dataloader)
                print_rank_0(f"Step: {model.global_steps}, ppl: {perplexity}, loss: {eval_loss}", args.global_rank)
                # 更新 freezer 
                if args.global_rank == 0 and freezer is not None:
                    freezer.update_and_monitor(model, model.global_steps, perplexity, eval_loss)
                model.train()       
            
            #if model.global_steps == 20 or model.global_steps == 60:
            if model.global_steps % 50 == 2000:
                start_checkpoint = time.time()
                #model.save_checkpoint('./checkpoints/llama3/deltacheck/',tag=f'llama3_1B_onlylora_zero2_deltacheck_step_{model.global_steps}')
                model.save_checkpoint('./checkpoint2/opt13B/deltacheck_new/',tag=f'opt13B_zero2_step_{model.global_steps}')
                #model.save_checkpoint('./checkpoints/bloomz-560m/datastates_lorachange/',tag=f'bloomz-560m_onlylora_zero2_datastates_step_{model.global_steps}')
                #model.save_checkpoint('./checkpoints/opt6.3b/datastates/',tag=f'opt6.7b_onlylora_zero2_datastates_step_{model.global_steps}')
                
                end_checkpoint = time.time()
                print_rank_0(f"Checkpoint saving time: {end_checkpoint - start_checkpoint} seconds", args.global_rank)

        # Evaluate perplexity on the validation set.
        print_rank_0(
            f"***** Evaluating perplexity, Epoch {epoch+1}/{args.num_train_epochs} *****",
            args.global_rank)
        perplexity, eval_loss = evaluation(model, eval_dataloader)
        print_rank_0(f"ppl: {perplexity}, loss: {eval_loss}", args.global_rank)

        #  记录到 Freezer 图表中 (仅 Rank 0)
        if args.global_rank == 0 and freezer is not None:
            freezer.update_and_monitor(model, model.global_steps, perplexity, eval_loss)

        model.tput_timer.update_epoch_count()

    if args.output_dir is not None:
        print_rank_0('saving the final model ...', args.global_rank)
        model = convert_lora_to_linear_layer(model)

        final_model_dir = os.path.join(args.output_dir, f"model_output_{timestamp}")
        os.makedirs(final_model_dir, exist_ok=True)

        if args.global_rank == 0:
            # 保存原始 output_dir
            original_output_dir = args.output_dir
            # 临时修改为最终模型目录
            args.output_dir = final_model_dir
            save_hf_format(model, tokenizer, args)
            # 恢复目录
            args.output_dir = original_output_dir

        if args.zero_stage == 3:
            # For zero stage 3, each gpu only has a part of the model, so we need a special save function
            save_zero_three_model(model,
                                  args.global_rank,
                                  args.output_dir,
                                  zero_stage=args.zero_stage)
    
    #tracker.finalize()  # 训练结束 保存 CSV + 曲线图
    if torch.distributed.get_rank() == 0 and tracker is not None:
        tracker.finalize(close_writer=False)

if __name__ == "__main__":
    main()