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
                 total_layers=24):
        """
        :param output_dir: 根输出目录
        :param freeze_config: 冻结配置字典，例如 {'Bottom': ['Q', 'K'], 'Mid': 'V'}
        :param enable_freeze: 是否开启
        :param freeze_step: 触发步数
        :param model_type: 模型类型
        :param total_layers: 总层数
        """
        # 1. 生成带时间戳的保存目录
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(output_dir, 'freeze_eval', f"{model_type}_{self.timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.enable_freeze = enable_freeze
        self.freeze_step = freeze_step
        self.model_type = model_type
        self.total_layers = total_layers
        self.is_frozen = False
        
        # 2. 处理冻结配置 (标准化为字典: Group -> Set of Components)
        # 默认配置：冻结 Bottom 层的 Q 和 K
        if freeze_config is None:
            freeze_config = {'Bottom': ['Q', 'K']}
            
        self.freeze_targets = defaultdict(set)
        for group, components in freeze_config.items():
            if isinstance(components, str):
                components = [components]
            # 统一转大写存储，方便匹配
            self.freeze_targets[group] = set(c.upper() for c in components)

        # 3. 预计算层级分割点
        self.split_size = total_layers // 3
        
        # 4. 性能优化：预编译正则
        # 匹配 .layers.12. 或 .blocks.12. 等常见层结构
        self.layer_pattern = re.compile(r'\.(?:layers|h|blocks|decoder\.layers)\.(\d+)\.')

        # 数据记录
        self.history = {'step': [], 'ppl': [], 'loss': []}
        
        # 打印初始化信息
        if self.enable_freeze:
            print(f"[LoRAFreezeController] Initialized. Target Step: {self.freeze_step}")
            print(f"  - Output Dir: {self.save_dir}")
            print(f"  - Targets: {dict(self.freeze_targets)}")

    def _map_component_name(self, param_name):
        """根据参数名映射到标准组件名 (Q, K, V, Gate, Up, Down, FC1...)"""
        name = param_name.lower()
        if 'fc1' in name: return "FC1"
        if 'fc2' in name: return "FC2"
        if 'q_proj' in name: return "Q"
        if 'k_proj' in name: return "K"
        if 'v_proj' in name: return "V"
        if 'o_proj' in name or 'out_proj' in name: return "O"
        if 'gate_proj' in name or 'w1' in name: return "GATE"
        if 'up_proj' in name or 'w3' in name: return "UP"
        if 'down_proj' in name or 'w2' in name: return "DOWN"
        return "OTHER"

    def _get_layer_group(self, layer_idx):
        """根据层索引判断 Bottom/Mid/Top"""
        if layer_idx < self.split_size: return "Bottom"
        elif layer_idx < 2 * self.split_size: return "Mid"
        else: return "Top"

    def update_and_monitor(self, model, current_step, ppl, loss):
        """在 Rank 0 调用：记录数据、绘图"""
        self.history['step'].append(current_step)
        self.history['ppl'].append(ppl)
        self.history['loss'].append(loss)
        
        self._save_csv()
        self._plot_performance(current_step)
        
        # 更新显示状态
        if self.enable_freeze and not self.is_frozen and current_step >= self.freeze_step:
            self.is_frozen = True

    def execute_freeze(self, model):
        """执行冻结操作（需在所有 Rank 上调用）"""
        print(f"\n[LoRAFreezeController] Triggered at Step {self.freeze_step}!")
        print(f"[LoRAFreezeController] Executing freeze based on config: {dict(self.freeze_targets)}...")
        
        # === [耗时计时开始] ===
        start_time = time.time()
        
        count = 0
        frozen_names = [] 

        # 遍历所有参数
        for name, param in model.named_parameters():
            # 只处理 LoRA 参数且当前是活跃的参数
            if not param.requires_grad or 'lora' not in name:
                continue
            
            # 1. 提取层号
            match = self.layer_pattern.search(name)
            if not match:
                continue
            layer_idx = int(match.group(1))
            
            # 2. 判断层级组 (Bottom/Mid/Top)
            group = self._get_layer_group(layer_idx)
            
            # 3. 快速过滤：如果该组不在配置中，直接跳过
            if group not in self.freeze_targets:
                continue
                
            # 4. 映射组件名 (Q, K, V...)
            comp = self._map_component_name(name)
            
            # 5. 精确匹配：判断组件是否在该组的冻结列表中
            # self.freeze_targets[group] 是一个 Set，查找速度 O(1)
            if comp in self.freeze_targets[group]:
                param.requires_grad = False
                param.grad = None # 清空梯度，节省显存
                count += 1
                frozen_names.append(name)
        
        # === [耗时计时结束] ===
        end_time = time.time()
        elapsed = end_time - start_time
        
        # 打印被冻结的参数名 (简略打印)
        if len(frozen_names) > 0:
            print(f"[LoRAFreezeController] Frozen Parameters Sample (Total {len(frozen_names)}):")
            for i, n in enumerate(frozen_names[:5]): # 只打前5个防止刷屏
                print(f"  - {n}")
            if len(frozen_names) > 5:
                print(f"  - ... and {len(frozen_names)-5} more.")
        else:
            print("[LoRAFreezeController] Warning: No parameters matched the freeze criteria!")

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