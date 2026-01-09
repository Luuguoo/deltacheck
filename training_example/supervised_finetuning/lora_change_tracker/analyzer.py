import os
import csv
import torch
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np

class LoRAChangeTracker:
    def __init__(self, model, optimizer, save_dir="lora_change_data_analysis",
                 abs_thresh=1e-6, rel_thresh=1e-4, step_interval=1):
        """
        LoRA 参数变化追踪器（扩展支持优化器状态比较）
        :param model: PyTorch 模型对象
        :param optimizer: 优化器对象（用于追踪状态变化）
        :param save_dir: 保存分析文件的目录
        :param abs_thresh: 绝对变化阈值，小于该值认为不变
        :param rel_thresh: 相对变化阈值，小于该值认为不变
        :param step_interval: 对比间隔（默认逐步对比）
        """
        self.model = model
        self.optimizer = optimizer  # 新增：优化器对象
        self.abs_thresh = abs_thresh
        self.rel_thresh = rel_thresh
        self.step_interval = step_interval
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = save_dir
        self.csv_path = os.path.join(save_dir, f"lora_changes_{timestamp}.csv")
        self.fig_path = os.path.join(save_dir, f"lora_curve_{timestamp}.png")
        self.count_fig_path = os.path.join(save_dir, f"lora_change_count_{timestamp}.png")
        self.opt_count_fig_path = os.path.join(save_dir, f"optimizer_change_count_{timestamp}.png")  # 新增：优化器变化图
        # 每步的变化文件将放在这里
        self.step_changes_dir = os.path.join(save_dir, "step_changes")
        os.makedirs(self.step_changes_dir, exist_ok=True)
        # 初始化
        self.prev_params = self._collect_lora_params()
        self.prev_opt_states = self._collect_optimizer_states()  # 新增：初始优化器状态
        self.history = []
        self.step_buffer = {}  # 用于存储 step_idx -> 参数快照，支持任意间隔对比
        self.opt_step_buffer = {}  # 新增：用于存储 step_idx -> 优化器状态快照
        self.changed_count_history = []
        self.unchanged_count_history = []
        self.opt_changed_count_history = []  # 新增：优化器变化历史
        self.opt_unchanged_count_history = []  # 新增：优化器未变化历史
        self.steps_tracked = []
        # 初始化 CSV 写入器（扩展字段）
        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "step",
                "total_lora_params",
                "changed_lora_count",
                "unchanged_lora_count",
                "changed_lora_names",
                "unchanged_lora_names",
                "total_lora_change_L2",
                "total_opt_states",  # 新增
                "changed_opt_count",  # 新增
                "unchanged_opt_count",  # 新增
                "changed_opt_names",  # 新增
                "unchanged_opt_names",  # 新增
                "total_opt_change_L2",  # 新增
            ],
        )
        self.writer.writeheader()

    def _collect_lora_params(self):
        """收集当前所有 LoRA 参数的张量快照"""
        lora_params = {}
        for name, param in self.model.named_parameters():
            if "lora_" in name and param.requires_grad:
                lora_params[name] = param.detach().cpu().clone()
        return lora_params

    def _collect_optimizer_states(self):
        """收集当前优化器状态的快照（假设优化器如 Adam，有 'exp_avg'、'exp_avg_sq' 等状态）"""
        opt_states = {}
        for group in self.optimizer.param_groups:
            for param in group['params']:
                if param.requires_grad and 'lora_' in [n for n, p in self.model.named_parameters() if p is param][0]:
                    state = self.optimizer.state[param]
                    for key in state:  # 如 'exp_avg', 'exp_avg_sq', 'step'
                        if isinstance(state[key], torch.Tensor):
                            opt_states[f"{id(param)}_{key}"] = state[key].detach().cpu().clone()  # 使用 param id + key 作为唯一标识
        return opt_states

    def _compare_params(self, prev, curr):
        """对比两步之间参数变化"""
        total_diff = 0.0
        changed, unchanged = [], []
        for k in curr:
            if k not in prev:
                continue
            delta = curr[k] - prev[k]
            diff_norm = torch.norm(delta).item()
            base_norm = torch.norm(prev[k]).item() + 1e-12
            rel = diff_norm / base_norm
            total_diff += diff_norm
            if diff_norm > self.abs_thresh and rel > self.rel_thresh:
                changed.append(k)
            else:
                unchanged.append(k)
        return total_diff, changed, unchanged

    def _compare_optimizer_states(self, prev, curr):
        """对比两步之间优化器状态变化（类似参数比较）"""
        total_diff = 0.0
        changed, unchanged = [], []
        for k in curr:
            if k not in prev:
                continue
            delta = curr[k] - prev[k]
            diff_norm = torch.norm(delta).item()
            base_norm = torch.norm(prev[k]).item() + 1e-12
            rel = diff_norm / base_norm
            total_diff += diff_norm
            if diff_norm > self.abs_thresh and rel > self.rel_thresh:
                changed.append(k)
            else:
                unchanged.append(k)
        return total_diff, changed, unchanged

    def step(self, step_idx):
        """在每次训练 step 后调用"""
        curr_params = self._collect_lora_params()
        curr_opt_states = self._collect_optimizer_states()  # 新增：收集当前优化器状态
        self.step_buffer[step_idx] = curr_params
        self.opt_step_buffer[step_idx] = curr_opt_states  # 新增
        # 是否到达间隔，进行对比
        if step_idx % self.step_interval == 0:
            prev_step = max([s for s in self.step_buffer.keys() if s < step_idx], default=None)
            if prev_step is not None:
                prev_params = self.step_buffer[prev_step]
                prev_opt_states = self.opt_step_buffer[prev_step]  # 新增
                import time
                start_time = time.time()
                print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}]_compare_params开始")
                total_param_diff, changed_params, unchanged_params = self._compare_params(prev_params, curr_params)
                total_opt_diff, changed_opt, unchanged_opt = self._compare_optimizer_states(prev_opt_states, curr_opt_states)  # 新增：比较优化器状态
                print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}]_compare_params结束")
                print(f"_compare_params花费：{time.time()-start_time}\n")
                # 保存 .npy 文件（每步的变化参数名） - 可选扩展为优化器
                #np.save(
                #    os.path.join(self.step_changes_dir, f"step_{step_idx}_changed.npy"),
                #    np.array(changed_params, dtype=object),
                #)
                # 写入 CSV（扩展优化器字段）
                self.writer.writerow({
                    "step": step_idx,
                    "total_lora_params": len(curr_params),
                    "changed_lora_count": len(changed_params),
                    "unchanged_lora_count": len(unchanged_params),
                    "changed_lora_names": ";".join(changed_params),
                    "unchanged_lora_names": ";".join(unchanged_params),
                    "total_lora_change_L2": total_param_diff,
                    "total_opt_states": len(curr_opt_states),  # 新增
                    "changed_opt_count": len(changed_opt),  # 新增
                    "unchanged_opt_count": len(unchanged_opt),  # 新增
                    "changed_opt_names": ";".join(changed_opt),  # 新增
                    "unchanged_opt_names": ";".join(unchanged_opt),  # 新增
                    "total_opt_change_L2": total_opt_diff,  # 新增
                })
                self.csv_file.flush()
                # 记录历史变化
                self.history.append(total_param_diff)
                self.changed_count_history.append(len(changed_params))
                self.unchanged_count_history.append(len(unchanged_params))
                self.opt_changed_count_history.append(len(changed_opt))  # 新增
                self.opt_unchanged_count_history.append(len(unchanged_opt))  # 新增
                self.steps_tracked.append(step_idx)

    def finalize(self, close_writer=True):
        """保存变化曲线图（带动态横轴缩放），新增优化器变化图"""
        import numpy as np
        import matplotlib.pyplot as plt
        if not hasattr(self, "steps_tracked") or len(self.steps_tracked) == 0:
            print("无 step 数据可绘制。请确保在训练中调用了 tracker.step()。")
            return
        num_steps = len(self.steps_tracked)
        # === 动态调整图像宽度（每3000个step增加1英寸，最小12英寸）===
        width = max(12, num_steps / 3000)
        height = 8
        # ========== 图1：L2变化量曲线 ==========
        plt.figure(figsize=(width, height))
        plt.plot(self.steps_tracked, self.history, label="Total L2 Change", color="blue", linewidth=1.5)
        plt.xlabel("Training Step")
        plt.ylabel("Total LoRA Parameter Change (L2 Norm)")
        plt.title("LoRA Parameter Update Magnitude per Iteration")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        # 横坐标稀疏化（只显示约20个刻度）
        if num_steps > 20:
            interval = max(1, num_steps // 20)
            plt.xticks(
                np.arange(0, num_steps, interval),
                [str(s) for s in self.steps_tracked[::interval]],
                rotation=45,
                fontsize=8
            )
        plt.tight_layout()
        plt.savefig(self.fig_path, dpi=300)
        plt.close()
        # ========== 图2：LoRA变化与未变化数量曲线 ==========
        plt.figure(figsize=(width, height))
        #plt.plot(self.steps_tracked, self.changed_count_history, label="Changed Params", color="red", linewidth=1.5)
        plt.plot(self.steps_tracked, self.unchanged_count_history, label="Unchanged Params", color="green", linewidth=1.5)
        plt.xlabel("Training Step")
        plt.ylabel("Parameter Count")
        plt.title("Unchanged LoRA Parameter Count per Step")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        if num_steps > 20:
            interval = max(1, num_steps // 20)
            plt.xticks(
                np.arange(0, num_steps, interval),
                [str(s) for s in self.steps_tracked[::interval]],
                rotation=45,
                fontsize=8
            )
        plt.tight_layout()
        plt.savefig(self.count_fig_path, dpi=300)
        plt.close()
        # ========== 新增 图3：优化器状态变化与未变化数量曲线 ==========
        plt.figure(figsize=(width, height))
        #plt.plot(self.steps_tracked, self.opt_changed_count_history, label="Changed Opt States", color="purple", linewidth=1.5)
        plt.plot(self.steps_tracked, self.opt_unchanged_count_history, label="Unchanged Opt States", color="orange", linewidth=1.5)
        plt.xlabel("Training Step")
        plt.ylabel("Optimizer State Count")
        plt.title("Unchanged Optimizer State Count per Step")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        if num_steps > 20:
            interval = max(1, num_steps // 20)
            plt.xticks(
                np.arange(0, num_steps, interval),
                [str(s) for s in self.steps_tracked[::interval]],
                rotation=45,
                fontsize=8
            )
        plt.tight_layout()
        plt.savefig(self.opt_count_fig_path, dpi=300)
        plt.close()
        print(f"[✓] LoRA 参数与优化器状态变化跟踪完成")
        print(f"CSV 文件: {self.csv_path}")
        print(f"L2 变化曲线: {self.fig_path}")
        print(f"LoRA 变化/未变化数量曲线: {self.count_fig_path}")
        print(f"优化器变化/未变化数量曲线: {self.opt_count_fig_path}")
        print(f"逐步变化文件目录: {self.step_changes_dir}")
        if close_writer and self.csv_file:
            self.csv_file.close()
            self.writer = None