# lora_change_tracker/tracker_qkv.py

import torch
import torch.distributed as dist
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import csv
import numpy as np
from collections import defaultdict
import re
import time 

HAS_DEEPSPEED = False
try:
    from deepspeed.utils import safe_get_full_grad
    HAS_DEEPSPEED = True
except ImportError:
    pass

class LoRAChangeTracker:
    def __init__(self, output_dir, 
                 model_name="LoRA_Model", 
                 enabled=True, 
                 monitor_mode='gradient_norm', 
                 abs_threshold=1e-5, rel_threshold=1e-4, 
                 plot_interval=200, measure_interval=50):
        
        self.enabled = enabled
        if not self.enabled:
            return 

        self.output_dir = output_dir
        self.model_name = model_name
        self.monitor_mode = monitor_mode
        self.plot_interval = plot_interval
        self.measure_interval = measure_interval
        
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        os.makedirs(self.output_dir, exist_ok=True)
        self.prev_params = {}
        
        self.history = {
            'l2_abs': defaultdict(list), 'l2_rel': defaultdict(list),
            'l1_abs': defaultdict(list), 'l1_rel': defaultdict(list)
        }
        self.steps = [] 
        
        # === [视觉编码配置] ===
        self.comp_colors = {
            # Attention Group
            'Q': '#17becf',      # Cyan
            'K': '#9467bd',      # Purple
            'V': '#bcbd22',      # Olive
            'O': '#e377c2',      # Pink 
            
            # MLP Group (Llama/Mistral)
            'Gate': '#d62728',   # Red 
            'Up': '#ff7f0e',     # Orange 
            'Down': '#1f77b4',   # Blue 

            # MLP Group (OPT/Legacy)
            'FC1': '#ffbb78',    # Light Orange
            'FC2': '#aec7e8',    # Light Blue 
            
            'Other': '#c7c7c7'   # Light Gray
        }
        
        self.group_styles = {'Bottom': '-', 'Mid': '--', 'Top': ':'}
        self.layer_groups = ['Bottom', 'Mid', 'Top']
        
        self.initialized = False
        self.total_layers = 0
        self.split_size = 0
        self.categories = [] 
        self.active_components = set()

    def _inspect_model_structure(self, model):
        max_layer_idx = -1
        found_components = set()
        layer_pattern = re.compile(r'\.(?:layers|h|blocks|decoder\.layers)\.(\d+)\.')
        
        for name, param in model.named_parameters():
            if not param.requires_grad: continue
            
            match = layer_pattern.search(name)
            if match:
                max_layer_idx = max(max_layer_idx, int(match.group(1)))
            
            comp = self._map_component_name(name)
            if comp != 'Other': found_components.add(comp)

        if max_layer_idx == -1:
            self.total_layers, self.split_size = 1, 1
        else:
            self.total_layers = max_layer_idx + 1
            self.split_size = self.total_layers // 3 + 1
            
        def component_sort_key(comp_name):
            order = {
                'Q': 1, 'K': 2, 'V': 3, 'O': 4,           
                'Gate': 5, 'Up': 6, 'Down': 7,            
                'FC1': 8, 'FC2': 9,                       
                'Other': 99
            }
            return order.get(comp_name, 50)

        self.active_components = sorted(list(found_components), key=component_sort_key)
        self.categories = [f"{g}_{c}" for g in self.layer_groups for c in self.active_components]
        
        if dist.is_initialized() and dist.get_rank() == 0:
            print(f"[Tracker] Model: {self.model_name} | Layers: {self.total_layers} | Components: {self.active_components}")

        self.initialized = True

    def _map_component_name(self, param_name):
        name = param_name.lower()
        
        if 'fc1' in name: return "FC1"
        if 'fc2' in name: return "FC2"
        if 'q_proj' in name: return "Q"
        if 'k_proj' in name: return "K"
        if 'v_proj' in name: return "V"
        if 'o_proj' in name or 'out_proj' in name: return "O"
        if 'gate_proj' in name or 'w1' in name: return "Gate"
        if 'up_proj' in name or 'w3' in name: return "Up"
        if 'down_proj' in name or 'w2' in name: return "Down"
        return "Other"

    def _get_category(self, param_name):
        match = re.search(r'\.(?:layers|h|blocks|decoder\.layers)\.(\d+)\.', param_name)
        if not match: return 'Other'
        layer_idx = int(match.group(1))
        
        if layer_idx < self.split_size: group = "Bottom"
        elif layer_idx < 2 * self.split_size: group = "Mid"
        else: group = "Top"
        
        comp = self._map_component_name(param_name)
        if comp == 'Other': return 'Other'
        return f"{group}_{comp}"

    def _get_tensor_norm(self, tensor, p=2):
        if tensor is None: return 0.0
        return torch.norm(tensor, p=p).item()

    def step(self, model, global_step):
        if not self.enabled: return

        if not self.initialized:
            self._inspect_model_structure(model)

        if global_step % self.measure_interval != 0: return
        
        # 开始计时
        start_time = time.time()
        
        acc_vals = {
            'l2_abs': defaultdict(float), 'l2_rel': defaultdict(float),
            'l1_abs': defaultdict(float), 'l1_rel': defaultdict(float)
        }
        counts = defaultdict(int)
        
        # 移除之前的 Gathering 打印，合并到最后统一输出
        # if dist.is_initialized() and dist.get_rank() == 0:
        #     print(f"[Tracker] {self.model_name} Step {global_step}: Gathering...")
        
        if dist.is_initialized(): dist.barrier()
        
        processed_count = 0
        with torch.no_grad():
            for name, param in model.named_parameters():
                #
                if 'lora' not in name: continue  #lora微调时请开启
                if not param.requires_grad: continue
                
                cat = self._get_category(name)
                if cat == 'Other': continue

                curr_data = param.detach().float()
                target_data = None
                ref_data = curr_data
                
                if self.monitor_mode == 'weight_change':
                    if name in self.prev_params:
                        prev_data = self.prev_params[name]
                        if prev_data.device != curr_data.device: prev_data = prev_data.to(curr_data.device)
                        target_data = curr_data - prev_data
                        ref_data = prev_data
                    self.prev_params[name] = curr_data.clone()
                elif self.monitor_mode == 'gradient_norm':
                    grad_tensor = None
                    if HAS_DEEPSPEED:
                        try: grad_tensor = safe_get_full_grad(param)
                        except: pass
                    if grad_tensor is None: grad_tensor = param.grad
                    
                    if grad_tensor is not None:
                        target_data = grad_tensor.detach().float()
                        if target_data.device != curr_data.device: target_data = target_data.to(curr_data.device)

                if target_data is not None:
                    l2_val = self._get_tensor_norm(target_data, 2)
                    l2_ref = self._get_tensor_norm(ref_data, 2)
                    l1_val = self._get_tensor_norm(target_data, 1)
                    l1_ref = self._get_tensor_norm(ref_data, 1)
                    
                    acc_vals['l2_abs'][cat] += l2_val
                    acc_vals['l2_rel'][cat] += l2_val / (l2_ref + 1e-9)
                    acc_vals['l1_abs'][cat] += l1_val
                    acc_vals['l1_rel'][cat] += l1_val / (l1_ref + 1e-9)
                    counts[cat] += 1

                processed_count += 1
                if dist.is_initialized() and processed_count % 100 == 0: dist.barrier()

        if dist.is_initialized(): dist.barrier()
        
        # 只有在有数据时才记录和绘图
        has_data = any(counts.values())
        if has_data:
            self.steps.append(global_step)
            for cat in self.categories:
                if counts[cat] > 0:
                    for key in self.history: self.history[key][cat].append(acc_vals[key][cat] / counts[cat])
                else:
                    for key in self.history: self.history[key][cat].append(0.0)
            
            if len(self.steps) > 0 and len(self.steps) % (self.plot_interval // self.measure_interval) == 0:
                if not dist.is_initialized() or dist.get_rank() == 0:
                    self._plot_changes()
                    self._save_csv()

        # 结束计时并打印阻塞时间
        overhead = time.time() - start_time
        if dist.is_initialized() and dist.get_rank() == 0:
            status = "Analyzed" if has_data else "Skipped (No Grad)"
            print(f"[Tracker] {self.model_name} Step {global_step}: {status}. Overhead: {overhead:.4f}s")

    def finalize(self, close_writer=False):
        if not self.enabled: return
        
        if not dist.is_initialized() or dist.get_rank() == 0:
            self._plot_changes()
            self._save_csv()
            print(f"[{self.model_name}] Analysis Completed.")

    def _get_filename(self, suffix, ext):
        return f"{self.model_name}_{self.timestamp}_lora_{self.monitor_mode}_{suffix}.{ext}"

    def _plot_changes(self):
        if len(self.steps) <= 1: return
        steps_to_plot = self.steps[1:]
        fig_height = 16 if len(self.active_components) < 10 else 20
        
        for norm_type in ['l2', 'l1']:
            try:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, fig_height), sharex=True)
                norm_name = norm_type.upper()
                major_locator = ticker.LogLocator(base=10.0, numticks=12)
                minor_locator = ticker.LogLocator(base=10.0, subs=np.arange(1.0, 10.0) * 0.1, numticks=12)

                for ax, key_suffix in zip([ax1, ax2], ['abs', 'rel']):
                    data_key = f"{norm_type}_{key_suffix}"
                    for cat in self.categories:
                        values = self.history[data_key][cat]
                        if len(values) > 1 and sum(values[1:]) > 0:
                            group, comp = cat.split('_')
                            color = self.comp_colors.get(comp, '#333333')
                            style = self.group_styles.get(group, '-')
                            ax.plot(steps_to_plot, values[1:], label=cat, color=color, linestyle=style, alpha=0.8)
                    
                    ax.set_ylabel(f"{norm_name} {key_suffix.title()}")
                    ax.set_title(f'{self.model_name} - {norm_name} {key_suffix.title()}')
                    ax.set_yscale('log')
                    ax.grid(True, which='both', linestyle='--', alpha=0.3)
                    ax.yaxis.set_major_locator(major_locator)
                    ax.yaxis.set_minor_locator(minor_locator)
                    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', ncol=1, fontsize='small')

                ax2.set_xlabel('Global Step')
                plt.tight_layout()
                filename = self._get_filename(f"{norm_type}", "png")
                plt.savefig(os.path.join(self.output_dir, filename), dpi=150)
                plt.close(fig)
            except Exception as e:
                print(f"[Tracker ERROR] Plotting failed: {e}")

    def _save_csv(self):
        for norm_type in ['l2', 'l1']:
            filename = self._get_filename(f"{norm_type}", "csv")
            csv_path = os.path.join(self.output_dir, filename)
            
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                header = ['Step']
                for cat in self.categories:
                    header.append(f"{cat}_Abs")
                    header.append(f"{cat}_Rel")
                writer.writerow(header)
                
                for i, step in enumerate(self.steps):
                    row = [step]
                    for cat in self.categories:
                        try:
                            row.append(self.history[f"{norm_type}_abs"][cat][i])
                            row.append(self.history[f"{norm_type}_rel"][cat][i])
                        except IndexError:
                            row.append(0)
                            row.append(0)
                    writer.writerow(row)