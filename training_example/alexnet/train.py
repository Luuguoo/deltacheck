#!/usr/bin/env python3

import os
import argparse

import torch
import torch.distributed as dist

import torchvision
import torchvision.transforms as transforms
from torchvision.models import AlexNet
from torchvision.models import vgg19

import deepspeed
from deepspeed.pipe import PipelineModule
from deepspeed.utils import RepeatingLoader

import time
import logging
import glob

def cifar_trainset(local_rank, dl_path='/tmp/cifar10-data'):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 确保只在分布式环境下使用 barrier
    if dist.is_initialized():
        # 确保只有一个 rank 下载数据
        dist.barrier()
        if local_rank != 0:
            dist.barrier()
                                                        
    trainset = torchvision.datasets.CIFAR10(root=dl_path,
                                            train=True,
                                            download=True,
                                            transform=transform)
    if dist.is_initialized() and local_rank == 0:
        dist.barrier()
                        
    return trainset

    # Ensure only one rank downloads.
    # Note: if the download path is not on a shared filesytem, remove the semaphore
    # and switch to args.local_rank
    '''dist.barrier()
    if local_rank != 0:
        dist.barrier()
    trainset = torchvision.datasets.CIFAR10(root=dl_path,
                                            train=True,
                                            download=True,
                                            transform=transform)
    if local_rank == 0:
        dist.barrier()
    return trainset
'''

def get_args():
    parser = argparse.ArgumentParser(description='CIFAR')
    parser.add_argument('--local_rank',
                        type=int,
                        default=-1,
                        help='local rank passed from distributed launcher')
    parser.add_argument('-s',
                        '--steps',
                        type=int,
                        default=100,
                        help='quit after this many steps')
    parser.add_argument('-p',
                        '--pipeline-parallel-size',
                        type=int,
                        default=2,
                        help='pipeline parallelism')
    parser.add_argument('--backend',
                        type=str,
                        default='nccl',
                        help='distributed backend')
    parser.add_argument('--seed', type=int, default=1138, help='PRNG seed')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    return args


def train_base(args):
    torch.manual_seed(args.seed)

    # VGG also works :-)
    #net = vgg19(num_classes=10)
    net = AlexNet(num_classes=10)

    trainset = cifar_trainset(args.local_rank)

    engine, _, dataloader, __ = deepspeed.initialize(
        args=args,
        model=net,
        model_parameters=[p for p in net.parameters() if p.requires_grad],
        training_data=trainset)

    dataloader = RepeatingLoader(dataloader)
    data_iter = iter(dataloader)

    rank = dist.get_rank()
    gas = engine.gradient_accumulation_steps()

    criterion = torch.nn.CrossEntropyLoss()

    total_steps = args.steps * engine.gradient_accumulation_steps()
    step = 0
    for micro_step in range(total_steps):
        batch = next(data_iter)
        inputs = batch[0].to(engine.device)
        labels = batch[1].to(engine.device)

        outputs = engine(inputs)
        loss = criterion(outputs, labels)
        engine.backward(loss)
        engine.step()

        if micro_step % engine.gradient_accumulation_steps() == 0:
            step += 1
            if rank == 0 and (step % 10 == 0):
                print(f'step: {step:3d} / {args.steps:3d} loss: {loss}')



def join_layers(vision_model):
    layers = [
        *vision_model.features,
        vision_model.avgpool,
        lambda x: torch.flatten(x, 1),
        *vision_model.classifier,
    ]
    return layers

def load_checkpoints(args, engine, net, checkpoint_dir, step):
    """
    加载保存的检查点，包括模型层的参数、梯度，优化器和调度器状态。
    
    :param args: 参数对象，包含分布式训练的 Rank 等信息
    :param engine: DeepSpeed 的 engine 对象
    :param net: 模型对象
    :param checkpoint_dir: 检查点目录路径
    :param step: 检查点的训练步数
    """
    try:
        # 构造当前检查点路径
        checkpoint_path = os.path.join(checkpoint_dir, f'global_step_{step}')

        # 检查路径是否存在
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint directory {checkpoint_path} does not exist.")

        print(f"[Loading] Starting to load checkpoints from {checkpoint_path}")

        # 遍历模型的每一层，加载参数和梯度
        for layer in net.modules():
            if isinstance(layer, torch.nn.Module) and len(list(layer.children())) == 0:  # 叶子模块
                state_file = glob.glob(os.path.join(
                    checkpoint_path, f'state_Rank{args.local_rank}_device{torch.cuda.current_device()}_*_layer_{layer.__class__.__name__}.pth'
                ))
                print(f"************Matched files: {state_file}")
                print(f"state_Rank{args.local_rank}_device{torch.cuda.current_device()}_*_layer_{layer.__class__.__name__}.pth")
                print(f"@@@@@@@@{model.state_dict().keys()}")
                grad_file = glob.glob(os.path.join(
                    checkpoint_path, f'grads_Rank{args.local_rank}_device_{torch.cuda.current_device()}_*_layer_{layer.__class__.__name__}.pth'
                ))

                # 加载参数文件
                if state_file:
                    state_dict = torch.load(state_file[0], map_location=torch.device('cuda', torch.cuda.current_device()))
                    layer.load_state_dict(state_dict)
                    print(f"[Loading] Loaded parameters for layer: {layer.__class__.__name__}")

                # 加载梯度文件
                if grad_file:
                    grad_dict = torch.load(grad_file[0], map_location=torch.device('cuda', torch.cuda.current_device()))
                    for name, grad in grad_dict.items():
                        if name in layer.parameters():
                            layer.parameters()[name].grad = grad.clone()
                    print(f"[Loading] Loaded gradients for layer: {layer.__class__.__name__}")

        # 加载优化器状态
        optimizer_state_file = os.path.join(checkpoint_path, f'optimizer_state_Rank{args.local_rank}_device{torch.cuda.current_device()}_{step}.pth')
        if os.path.exists(optimizer_state_file):
            optimizer_state = torch.load(optimizer_state_file, map_location=torch.device('cuda', torch.cuda.current_device()))
            engine.optimizer.load_state_dict(optimizer_state)
            print(f"[Loading] Loaded optimizer state.")

        # 加载调度器状态
        scheduler_state_file = os.path.join(checkpoint_path, f'scheduler_state_Rank{args.local_rank}_device{torch.cuda.current_device()}_{step}.pth')
        if os.path.exists(scheduler_state_file):
            scheduler_state = torch.load(scheduler_state_file, map_location=torch.device('cuda', torch.cuda.current_device()))
            engine.lr_scheduler.load_state_dict(scheduler_state)
            print(f"[Loading] Loaded scheduler state.")

        # 恢复 global_steps
        global_steps_file = os.path.join(checkpoint_dir, f'global_steps_Rank{args.local_rank}_device{torch.cuda.current_device()}_{step}.pth')
        if os.path.exists(global_steps_file):
            global_steps = torch.load(global_steps_file, map_location=torch.device('cuda', torch.cuda.current_device()))
            engine.global_steps = global_steps
            print(f"---------------------------[Loading] Restored global_steps: {global_steps}")

        print(f"[Loading] Successfully loaded all checkpoints for step {step}.")
        print(f"Loading device is {torch.cuda.current_device()}")
    except Exception as e:
        print(f"[Error] Failed to load checkpoints: {e}")
        raise


def train_pipe(args, part='parameters'):
    # 记录训练开始时间
    start_time = time.time()

    torch.manual_seed(args.seed)
    deepspeed.runtime.utils.set_random_seed(args.seed)

    #
    # Build the model
    #
    
    device_id = torch.cuda.current_device()

    # 配置日志
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    
    # 保存每一层的调用状态
    layer_called_flag = {}

    save_counter = {device_id: 0 for device_id in range(torch.cuda.device_count())}
    # 钩子函数
    def save_checkpoint_hook(module,grad_input,grad_output):
        try:
            #device_id = torch.cuda.current_device()
            # 仅在全局步数条件满足时执行
            if engine.global_steps % 10 == 0:
                # 检查当前层是否已经被调用过
                if not layer_called_flag.get(id(module), False):
                    print(f"global_steps:{engine.global_steps}")
                    print("--------------------------------------------------------------------------------")
                    print(f"进入检查点保存，迭代次数为{engine.global_steps}")
                    start_time = time.perf_counter()
                    logger.debug(f"[Hook] 准备在设备 {device_id} 上保存{module.__class__.__name__}层的检查点")
                    layer_called_flag[id(module)] = True  # 标记当前层为已调用
    
                    save_counter[device_id] += 1 #保存次数

                    # 克隆 grad_output，避免修改视图张量
                    grad_output = tuple(tensor.clone() if tensor is not None else None for tensor in grad_output)
                    #device_id = torch.cuda.current_device()
                    #save_counter[device_id] += 1 #保存次数
                    
                    # 保存参数和梯度
                    state = layer.state_dict()
                    grad_state = {name: grad.clone().detach() for name, grad in zip(state.keys(), grad_output) if grad is not None}
                    
                    # 创建保存目录
                    layer_save_dir = f'./checkpoints/layer_ckpt/global_step_{engine.global_steps}'
                    os.makedirs(layer_save_dir, exist_ok=True)
                    
                    # 保存参数和梯度
                    torch.save(state, f'{layer_save_dir}/state_Rank{args.local_rank}_device{device_id}_{save_counter[device_id]}_layer_{module.__class__.__name__}.pth')
                    torch.save(grad_state, f'{layer_save_dir}/grads_Rank{args.local_rank}_device_{device_id}_{save_counter[device_id]}_layer_{module.__class__.__name__}.pth')
                    
                    # datastates checkpoint   
                    #engine.save_checkpoint('./checkpoints/layer_ckpt2/', tag=f'{save_counter[device_id]}_device_{device_id}_layer_{module.__class__.__name__}')
                    
                    # torch checkpoint
                    #state = layer.state_dict()
                    #print(f"Layer: {module.__class__.__name__}, State Dict Keys: {list(state.keys())}")  # 打印 keys
                    #torch.save(state,f'./checkpoints/layer_ckpt/layer_{module.__class__.__name__}_state_save_{save_counter[device_id]}.pth')  # 保存到文件

                    logger.debug(f"[hook] Rank{args.local_rank} 已在设备 {device_id} 上启动检查点保存{module.__class__.__name__}层")
                    print(f"[Hook] Checkpoint save completed in {time.perf_counter() - start_time:.2f} seconds on Device {device_id}")
        except Exception as e:
            print(f"checkpoint save error:{e}")

        return None

    # 重置每一层的调用状态
    def reset_layer_called_flag():
        for key in layer_called_flag:
            layer_called_flag[key] = False

    # VGG also works :-)
    #net = vgg19(num_classes=10)
    net = AlexNet(num_classes=10)
    net = PipelineModule(layers=join_layers(net),
                         loss_fn=torch.nn.CrossEntropyLoss(),
                         num_stages=args.pipeline_parallel_size,
                         partition_method=part,
                         activation_checkpoint_interval=0)

    # 替换 inplace 操作
    for layer in net.modules():
        if isinstance(layer, torch.nn.ReLU):
            layer.inplace = False

    # 遍历模型的每一层，注册反向传播钩子
    for layer in net.modules():
        if isinstance(layer, torch.nn.Module) and len(list(layer.children())) == 0:  # 叶子模块
            layer_called_flag[id(layer)] = False  # 初始化每一层的状态
            print(f"Registering hook for layer: {layer.__class__.__name__}")
            layer.register_full_backward_hook(save_checkpoint_hook)


    trainset = cifar_trainset(args.local_rank)

    engine, _, _, _ = deepspeed.initialize(
        args=args,
        model=net,
        model_parameters=[p for p in net.parameters() if p.requires_grad],
        training_data=trainset)
    
    # 打印当前阶段的设备信息
    print(f"Stage {net.stage_id} is running on device {torch.cuda.current_device()}")
    ckpt_dir = f'./checkpoints/layer_ckpt/'

    flag = False
    # 训练循环
    for step in range(args.steps):
        # 从检查点文件加载训练
        if flag:
            load_checkpoints(args, engine, net, ckpt_dir, 10)
            flag = False
            step = 11
            global_steps = 11

        # 在每次迭代前重置调用状态
        reset_layer_called_flag()  
        loss = engine.train_batch()
        print(f"step:{step}, steps:{args.steps}, global_steps:{engine.global_steps}")
        
        # 每 10 次迭代保存检查点
        if step % 10 == 0:
            # 保存优化器状态
            optimizer_state = engine.optimizer.state_dict()
            scheduler_state = engine.lr_scheduler.state_dict() if engine.lr_scheduler else None
            checkpoint_dir = f'./checkpoints/layer_ckpt/global_step_{step}'
            os.makedirs(checkpoint_dir, exist_ok=True)

            # 保存优化器和调度器状态
            torch.save(optimizer_state, f'{checkpoint_dir}/optimizer_state_Rank{args.local_rank}_device{device_id}_{step}.pth')
            if scheduler_state:
                torch.save(scheduler_state, f'{checkpoint_dir}/scheduler_state_Rank{args.local_rank}_device{device_id}_{step}.pth')
            
            # 保存 global_steps
            global_steps = engine.global_steps
            torch.save(global_steps, f'{checkpoint_dir}/global_steps_Rank{args.local_rank}_device{device_id}_{step}.pth')
            print(f"[Checkpoint] Optimizer and scheduler state saved for step {step}Stage:{net.stage_id} device:{torch.cuda.current_device()}")        
        
            ckpt_time = time.time() - start_time
            print("*******************************************************")
            print(f"Step {step},checkpoint_time is {ckpt_time:.2f} seconds")
        
        # 训练结束时间
        end_time = time.time()
        total_time = end_time - start_time
        print("*******************************************************")
        print(f"Total training time: {total_time:.2f} seconds")

        '''# datastates保存检查点
        if step % 100 == 0:
            engine.save_checkpoint('./checkpoints',tag=f'step_{engine.global_steps}')
        '''

if __name__ == '__main__':
    args = get_args()

    deepspeed.init_distributed(dist_backend=args.backend)
    args.local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(args.local_rank)

    if args.pipeline_parallel_size == 0:
        train_base(args)
    else:
        train_pipe(args)
