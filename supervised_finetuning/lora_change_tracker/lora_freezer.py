# lora_change_tracker/lora_freezer.py

import torch
import matplotlib.pyplot as plt
import os
import csv
import re
import time
from collections import defaultdict

class LoRAFreezeController:
    def __init__(self, output_dir, 
                 freeze_config=None, 
                 enable_freeze=True, 
                 freeze_step=4000, 
                 model_type='opt', 
                 total_layers=None): # 修改：默认 total_layers 为 None 以启用自动检测
        """
        :param output_dir: 根输出目录
        :param freeze_config: 冻结配置字典，例如 {'Bottom': ['Q', 'K'], 'Mid': 'V'}
        :param enable_freeze: 是否开启冻结功能
        :param freeze_step: 触发冻结的步数
        :param model_type: 模型类型 (字符串标识符)
        :param total_layers: 总层数 (可选，如果为 None 将自动检测)
        """
        # 1. 生成带时间戳的保存目录
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(output_dir, 'freeze_eval', f"{model_type}_{self.timestamp}_step{freeze_step}")
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.enable_freeze = enable_freeze
        self.freeze_step = freeze_step
        self.model_type = model_type
        self.is_frozen = False
        
        # 2. 处理冻结配置 (标准化为字典: 组 -> 组件集合)
        if freeze_config is None:
            freeze_config = {'Bottom': ['Q', 'K']}
            
        self.freeze_targets = defaultdict(set)
        for group, components in freeze_config.items():
            if isinstance(components, str):
                components = [components]
            self.freeze_targets[group] = set(c.upper() for c in components)

        # 3. 模型结构检查 (延迟初始化)
        self.total_layers = total_layers
        # 如果提供了层数直接计算，否则设为0等待自动检测
        self.split_size = 0 if total_layers is None else total_layers // 3 + 1
        self.initialized = False
        
        # 4. 通用层级正则 (同时匹配 .layers.X. 和 .decoder.layers.X.)
        # 覆盖范围:
        # OPT: model.decoder.layers.10.self_attn...
        # Llama/Qwen: model.layers.2.self_attn...
        # (?:\.|^) 允许以点开头或直接以字符串开头
        self.layer_pattern = re.compile(r'(?:\.|^)(?:layers|h|blocks|decoder\.layers)\.(\d+)\.')

        # 数据记录
        self.history = {'step': [], 'ppl': [], 'loss': []}
        
        if self.enable_freeze:
            print(f"[LoRAFreezeController] Initialized. Target Step: {self.freeze_step}")
            print(f"  - Output Dir: {self.save_dir}")
            print(f"  - Targets: {dict(self.freeze_targets)}")

    def _inspect_model_structure(self, model):
        """如果未提供 total_layers，则自动检测"""
        if self.total_layers is not None:
            self.split_size = self.total_layers // 3 + 1
            self.initialized = True
            return

        max_layer_idx = -1
        
        # 扫描所有参数名以找到最大层号
        for name, _ in model.named_parameters():
            match = self.layer_pattern.search(name)
            if match:
                max_layer_idx = max(max_layer_idx, int(match.group(1)))
        
        if max_layer_idx == -1:
            print("[LoRAFreezeController] Warning: Could not detect layers. Defaulting to 1 layer.")
            self.total_layers = 1
        else:
            self.total_layers = max_layer_idx + 1
            
        self.split_size = self.total_layers // 3 + 1
        print(f"[LoRAFreezeController] Auto-detected Total Layers: {self.total_layers} | Split Size: {self.split_size}")
        self.initialized = True

    def _map_component_name(self, param_name):
        """将参数名映射到标准组件 ID"""
        name = param_name.lower()
        
        # MLP (OPT 风格)
        if 'fc1' in name: return "FC1"
        if 'fc2' in name: return "FC2"
        
        # Attention (通用)
        if 'q_proj' in name: return "Q"
        if 'k_proj' in name: return "K"
        if 'v_proj' in name: return "V"
        if 'o_proj' in name or 'out_proj' in name: return "O"
        
        # MLP (Llama/Qwen/Mistral 风格)
        if 'gate_proj' in name or 'w1' in name: return "GATE"
        if 'up_proj' in name or 'w3' in name: return "UP"
        if 'down_proj' in name or 'w2' in name: return "DOWN"
        
        return "OTHER"

    def _get_layer_group(self, layer_idx):
        """根据层索引确定 Bottom/Mid/Top"""
        if layer_idx < self.split_size: return "Bottom"
        elif layer_idx < 2 * self.split_size: return "Mid"
        else: return "Top"

    def update_and_monitor(self, model, current_step, ppl, loss):
        """由 Rank 0 调用: 记录数据并绘图"""
        self.history['step'].append(current_step)
        self.history['ppl'].append(ppl)
        self.history['loss'].append(loss)
        
        self._save_csv()
        self._plot_performance(current_step)
        
        if self.enable_freeze and not self.is_frozen and current_step >= self.freeze_step:
            self.is_frozen = True

    def execute_freeze(self, model):
        """执行冻结操作 (必须在所有 Rank 上调用)"""
        # 确保已初始化（自动检测层数）
        if not self.initialized:
            self._inspect_model_structure(model)

        print(f"\n[LoRAFreezeController] Triggered at Step {self.freeze_step}!")
        print(f"[LoRAFreezeController] Executing freeze based on config: {dict(self.freeze_targets)}...")
        
        start_time = time.time()
        
        count = 0
        frozen_names = [] 

        for name, param in model.named_parameters():
            # 只处理当前处于活跃状态的梯度 (requires_grad=True)
            # 并且通常我们只想冻结 LoRA 参数，虽然这个逻辑是通用的
            if not param.requires_grad:
                continue
            
            # 1. 提取层索引
            match = self.layer_pattern.search(name)
            if not match:
                continue
            layer_idx = int(match.group(1))
            
            # 2. 确定分组 (Bottom/Mid/Top)
            group = self._get_layer_group(layer_idx)
            
            # 3. 快速过滤: 如果该组不在目标中则跳过
            if group not in self.freeze_targets:
                continue
                
            # 4. 映射组件名称
            comp = self._map_component_name(name)
            
            # 5. 精确匹配检查
            if comp in self.freeze_targets[group]:
                param.requires_grad = False
                param.grad = None # 清空梯度以节省显存
                count += 1
                frozen_names.append(name)
        
        end_time = time.time()
        elapsed = end_time - start_time
        
        if len(frozen_names) > 0:
            print(f"[LoRAFreezeController] Frozen Parameters Sample (Total {len(frozen_names)}):")
            for i, n in enumerate(frozen_names[:5]):
                print(f"  - {n}")
            if len(frozen_names) > 5:
                print(f"  - ... and {len(frozen_names)-5} more.")
        else:
            print("[LoRAFreezeController] ⚠️ WARNING: 0 parameters were frozen!")
            print("Possible reasons: 1. Regex mismatch. 2. Config mismatch. 3. Already frozen.")

        print(f"[LoRAFreezeController] Successfully froze {count} parameters.")
        print(f"[LoRAFreezeController] Freeze operation overhead: {elapsed:.6f} seconds\n")

    def _save_csv(self):
        csv_path = os.path.join(self.save_dir, 'performance_log.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Step', 'PPL', 'Loss'])
            for s, p, l in zip(self.history['step'], self.history['ppl'], self.history['loss']):
                writer.writerow([s, p, l])

    def _plot_performance(self, current_step):
        steps = self.history['step']
        ppls = self.history['ppl']
        losses = self.history['loss']
        
        if len(steps) < 2: return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12), sharex=True)
        
        status = "Frozen" if self.is_frozen else ("Pending" if self.enable_freeze else "Disabled")
        fig.suptitle(f'Training Monitor (Freeze: {status}) - Step {current_step}', fontsize=14)

        ax1.plot(steps, losses, 'b-o', label='Eval Loss')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.plot(steps, ppls, 'g-s', label='Perplexity')
        ax2.set_ylabel('PPL')
        ax2.set_xlabel('Global Step')
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        if self.enable_freeze:
            for ax in [ax1, ax2]:
                ax.axvline(x=self.freeze_step, color='r', linestyle='--', linewidth=2, label=f'Freeze Start ({self.freeze_step})')
                if current_step >= self.freeze_step:
                    ax.text(self.freeze_step, ax.get_ylim()[0], ' Freezing Active', color='r', rotation=90, verticalalignment='bottom')

        plt.tight_layout()
        save_path = os.path.join(self.save_dir, 'eval_performance.png')
        plt.savefig(save_path, dpi=150)
        plt.close(fig)