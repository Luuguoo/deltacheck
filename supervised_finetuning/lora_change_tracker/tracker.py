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
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(save_dir, timestamp)
        os.makedirs(self.save_dir, exist_ok=True)
        self.csv_path = os.path.join(self.save_dir, f"lora_changes_{timestamp}.csv")
        self.fig_path = os.path.join(self.save_dir, f"lora_curve_{timestamp}.png")
        #self.opt_fig_path = os.path.join(self.save_dir, f"optimizer_lora_curve_{timestamp}.png")
        self.count_fig_path = os.path.join(self.save_dir, f"lora_change_count_{timestamp}.png")
        self.opt_count_fig_path = os.path.join(self.save_dir, f"optimizer_change_count_{timestamp}.png")  # 新增：优化器变化图
        self.loss_fig_path = os.path.join(self.save_dir, f"loss_curve_{timestamp}.png")
        self.lr_fig_path = os.path.join(self.save_dir, f"lr_curve_{timestamp}.png")

        self.grad_norm_fig_path = os.path.join(self.save_dir, f"grad_norm_curve_{timestamp}.png")
        self.loss_scale_fig_path = os.path.join(self.save_dir, f"loss_scale_curve_{timestamp}.png")
        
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

        self.loss_history = [] 
        self.lr_history = []  
        self.grad_norm_history = []
        self.loss_scale_history = []
        self.loss_lr_interval = 1   #lr、loss保存间隔

        #验证集 ppl & eval_loss 历史
        self.ppl_history = []
        self.ppl_steps = []
        self.eval_loss_history = []
        self.eval_loss_steps = []
        self.ppl_fig_path = os.path.join(self.save_dir, f"ppl_curve_{timestamp}.png")
        self.eval_loss_fig_path = os.path.join(self.save_dir, f"eval_loss_curve_{timestamp}.png")


        # 初始化 CSV 写入器（扩展字段）
        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "step",
                "total_lora_params",
                "changed_lora_count",
                "unchanged_lora_count",
                #"changed_lora_names",
                #"unchanged_lora_names",
                "total_lora_change_L2",
                "total_opt_states",  # 新增
                "changed_opt_count",  # 新增
                "unchanged_opt_count",  # 新增
                "changed_opt_names",  # 新增
                "unchanged_opt_names",  # 新增
                "total_opt_change_L2",  # 新增
                "lr",
                "loss",
                "grad_norm",
                "loss_scale",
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
        """
        收集 DeepSpeed ZeRO-2 运行时可用的优化器状态
        - exp_avg_flat: 一阶动量（即使参数不变，也会衰减）
        - exp_avg_sq_flat: 二阶动量
        - step: 优化器步数
        注意：fp32_flat 在运行时不可用，仅在 checkpoint 保存时存在
        """
        opt_states = {}
        if self.optimizer is None:
            return opt_states

        try:
            ds_state = self.optimizer.state_dict()
            base_state = ds_state.get('base_optimizer_state', {})
            if not base_state:
                return opt_states

            state_dict = base_state.get('state', {})
            if not state_dict:
                return opt_states

            # 收集动量（每个 rank 持有部分）
            exp_avg_parts = []
            exp_avg_sq_parts = []

            for param_state in state_dict.values():
                if 'exp_avg' in param_state and isinstance(param_state['exp_avg'], torch.Tensor):
                    exp_avg_parts.append(param_state['exp_avg'].detach().cpu().clone())
                if 'exp_avg_sq' in param_state and isinstance(param_state['exp_avg_sq'], torch.Tensor):
                    exp_avg_sq_parts.append(param_state['exp_avg_sq'].detach().cpu().clone())

            if exp_avg_parts:
                opt_states['exp_avg_flat'] = torch.cat(exp_avg_parts)
            if exp_avg_sq_parts:
                opt_states['exp_avg_sq_flat'] = torch.cat(exp_avg_sq_parts)

            # 提取 step（所有参数共享）
            first_state = next(iter(state_dict.values()), {})
            if 'step' in first_state:
                opt_states['step'] = first_state['step']

            return opt_states

        except Exception as e:
            print(f"[Tracker ERROR] {e}")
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
            if diff_norm > self.abs_thresh or rel > self.rel_thresh:
                changed.append(k)
            else:
                unchanged.append(k)
        return total_diff, changed, unchanged

    def _compare_optimizer_states(self, prev, curr):
        abs_thresh = 1e-10
        rel_thresh = 1e-8
        total_diff = 0.0
        changed, unchanged = [], []

        for k in curr:
            if k not in prev:
                continue
            if not isinstance(prev[k], torch.Tensor) and not isinstance(curr[k], torch.Tensor):
                # 处理 step (int)
                if prev[k] != curr[k]:
                    changed.append(f"opt_{k}")
                else:
                    unchanged.append(f"opt_{k}")
                continue
            if not isinstance(prev[k], torch.Tensor) or not isinstance(curr[k], torch.Tensor):
                continue

            delta = curr[k] - prev[k]
            diff_norm = torch.norm(delta).item()
            base_norm = torch.norm(prev[k]).item() + 1e-12
            rel = diff_norm / base_norm
            total_diff += diff_norm

            if diff_norm > self.abs_thresh or rel > self.rel_thresh:
                changed.append(f"opt_{k}")
            else:
                unchanged.append(f"opt_{k}")

        return total_diff, changed, unchanged

    def step(self, step_idx ,loss = None, grad_norm=None, loss_scale=None):
        """在每次训练 step 后调用"""
        curr_params = self._collect_lora_params()
        curr_opt_states = self._collect_optimizer_states()  # 新增：收集当前优化器状态
        self.step_buffer[step_idx] = curr_params
        self.opt_step_buffer[step_idx] = curr_opt_states  

        # 只保留最近两个 step
        if len(self.step_buffer) > 2:
            oldest = sorted(self.step_buffer.keys())[0]
            del self.step_buffer[oldest]

        if len(self.opt_step_buffer) > 2:
            oldest = sorted(self.opt_step_buffer.keys())[0]
            del self.opt_step_buffer[oldest]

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

                # 写入 CSV（扩展优化器字段）
                self.writer.writerow({
                    "step": step_idx,
                    "total_lora_params": len(curr_params),
                    "changed_lora_count": len(changed_params),
                    "unchanged_lora_count": len(unchanged_params),
                    #"changed_lora_names": ";".join(changed_params),
                    #"unchanged_lora_names": ";".join(unchanged_params),
                    "total_lora_change_L2": total_param_diff,
                    "total_opt_states": len(curr_opt_states),  # 新增
                    "changed_opt_count": len(changed_opt),  # 新增
                    "unchanged_opt_count": len(unchanged_opt),  # 新增
                    "changed_opt_names": ";".join(changed_opt),  # 新增
                    "unchanged_opt_names": ";".join(unchanged_opt),  # 新增
                    "total_opt_change_L2": total_opt_diff,  # 新增
                    "lr": self.optimizer.param_groups[0]["lr"] if hasattr(self.optimizer, "param_groups") else None, 
                    "loss": loss if loss is not None else None, 
                    "grad_norm": grad_norm.item() if (grad_norm is not None and torch.is_tensor(grad_norm)) else grad_norm,
                    "loss_scale": loss_scale if loss_scale is not None else 0,
                })
                self.csv_file.flush()
                # 记录历史变化
                self.history.append(total_param_diff)
                self.changed_count_history.append(len(changed_params))
                self.unchanged_count_history.append(len(unchanged_params))
                self.opt_changed_count_history.append(len(changed_opt))  # 新增
                self.opt_unchanged_count_history.append(len(unchanged_opt))  # 新增
                self.steps_tracked.append(step_idx)

                # 记录 loss 与 lr 
                if loss is not None and (step_idx % self.loss_lr_interval == 0):
                    self.loss_history.append(float(loss))
                    lr_val = (self.optimizer.param_groups[0]["lr"]
                            if hasattr(self.optimizer, "param_groups") else None)
                    self.lr_history.append(lr_val)

                if grad_norm is not None:
                    val = grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
                    self.grad_norm_history.append(float(val))

                if loss_scale is not None:
                     self.loss_scale_history.append(float(loss_scale))


    def finalize(self, ppl=None, eval_loss=None, close_writer=True):
        """保存变化曲线图（带动态横轴缩放），新增优化器变化图"""
        import numpy as np
        import matplotlib.pyplot as plt

        # === 动态调整图像宽度（每3000个step增加1英寸，最小12英寸）===
        num_steps = len(self.steps_tracked)
        width = max(12, num_steps / 3000)
        height = 8
        
        # 统一的横坐标刻度设置函数
        def set_xticks_uniform(plt, steps_tracked, num_steps):
            """设置统一的横坐标刻度"""
            if num_steps > 20:
                interval = max(1, num_steps // 20)
                plt.xticks(
                    np.arange(0, num_steps, interval),
                    [str(s) for s in steps_tracked[::interval]],
                    rotation=45,
                    fontsize=8
                )
        
        def smooth_curve(values, weight=0.9):
            """
            Exponential Moving Average smoothing
            weight 越接近 1 越平滑，通常 0.8~0.95
            """
            smoothed = []
            last = values[0]
            for v in values:
                last = last * weight + (1 - weight) * v
                smoothed.append(last)
            return smoothed

        # 记录 ppl 和 eval_loss（若传入）
        if ppl is not None:
            self.ppl_history.append(float(ppl))
            if len(self.steps_tracked) > 0:
                self.ppl_steps.append(self.steps_tracked[-1])
            else:
                self.ppl_steps.append(0)  # 或者使用当前step数

        if eval_loss is not None:
            self.eval_loss_history.append(float(eval_loss))
            if len(self.steps_tracked) > 0:
                self.eval_loss_steps.append(self.steps_tracked[-1])
            else:
                self.eval_loss_steps.append(0)  # 或者使用当前step数

        # ============================================================
        # 验证集 ppl 曲线
        # ============================================================
        if len(self.ppl_history) > 0:
            plt.figure(figsize=(width, height))
            plt.plot(self.ppl_steps, self.ppl_history, label="ppl", linewidth=1.5)
            #plt.plot(range(len(self.ppl_history)), self.ppl_history, linewidth=1.5)
            plt.xlabel("Eval Event Index")
            plt.ylabel("PPL")
            plt.title("Validation Perplexity Curve")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.savefig(self.ppl_fig_path, dpi=300)
            plt.close()

        # ============================================================
        # 验证集 eval_loss 曲线
        # ============================================================
        if len(self.eval_loss_history) > 0:
            plt.figure(figsize=(width, height))
            plt.plot(self.eval_loss_steps, self.eval_loss_history, label="eval loss", linewidth=1.5)
            #plt.plot(range(len(self.eval_loss_history)), self.eval_loss_history, linewidth=1.5)
            plt.xlabel("Eval Event Index")
            plt.ylabel("Eval Loss")
            plt.title("Validation Loss Curve")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.savefig(self.eval_loss_fig_path, dpi=300)
            plt.close()

        print(f"PPL 曲线: {self.ppl_fig_path}")
        print(f"Eval Loss 曲线: {self.eval_loss_fig_path}")

        if not hasattr(self, "steps_tracked") or len(self.steps_tracked) == 0:
            print("无 step 数据可绘制。请确保在训练中调用了 tracker.step()。")
            return
        #num_steps = len(self.steps_tracked)
        # === 动态调整图像宽度（每3000个step增加1英寸，最小12英寸）===
        #width = max(12, num_steps / 3000)

        # ========== 图1：L2变化量曲线 ==========
        plt.figure(figsize=(width, height))
        plt.plot(self.steps_tracked, self.history, label="Total L2 Change", color="blue", linewidth=1.5)
        plt.xlabel("Training Step")
        plt.ylabel("Total LoRA Parameter Change (L2 Norm)")
        plt.title("LoRA Parameter Update Magnitude per Iteration")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        set_xticks_uniform(plt, self.steps_tracked, num_steps)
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
        set_xticks_uniform(plt, self.steps_tracked, num_steps)
        plt.tight_layout()
        plt.savefig(self.count_fig_path, dpi=300)
        plt.close()
        
        # ========== 图3：优化器状态变化与未变化数量曲线 ==========
        plt.figure(figsize=(width, height))
        #plt.plot(self.steps_tracked, self.opt_changed_count_history, label="Changed Opt States", color="purple", linewidth=1.5)
        plt.plot(self.steps_tracked, self.opt_unchanged_count_history, label="Unchanged Opt States", color="orange", linewidth=1.5)
        plt.xlabel("Training Step")
        plt.ylabel("Optimizer State Count")
        plt.title("Unchanged Optimizer State Count per Step")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        set_xticks_uniform(plt, self.steps_tracked, num_steps)
        plt.tight_layout()
        plt.savefig(self.opt_count_fig_path, dpi=300)
        plt.close()

        # ========== 【新增】绘制 Loss 曲线 ==========
        if len(self.loss_history) > 0:
            plt.figure(figsize=(width, height))  # 使用动态宽度
            # 平滑处理
            smooth_loss = smooth_curve(self.loss_history, weight=0.9)
            plt.plot(self.steps_tracked, smooth_loss, color="red", linewidth=1.8, label="Smoothed Loss")
            #plt.plot(self.steps_tracked, self.loss_history, linewidth=1.5, color="red")  # 添加颜色
            plt.xlabel("Training Step")
            plt.ylabel("Loss")
            plt.title("Training Loss Curve")
            plt.grid(True, linestyle="--", alpha=0.5)
            set_xticks_uniform(plt, self.steps_tracked, num_steps)  # 统一刻度设置
            plt.tight_layout()
            plt.savefig(self.loss_fig_path, dpi=300)
            plt.close()

        # ========== 【新增】绘制 LR 曲线 ==========
        if len(self.lr_history) > 0:
            plt.figure(figsize=(width, height))  # 使用动态宽度
            plt.plot(self.steps_tracked, self.lr_history, linewidth=1.5, color="purple")  # 添加颜色
            plt.xlabel("Training Step")
            plt.ylabel("Learning Rate")
            plt.title("Learning Rate Schedule")
            plt.grid(True, linestyle="--", alpha=0.5)
            set_xticks_uniform(plt, self.steps_tracked, num_steps)  # 统一刻度设置
            plt.tight_layout()
            plt.savefig(self.lr_fig_path, dpi=300)
            plt.close()

        # ========== 【新增 图6】绘制 Grad Norm 曲线 ==========
        if len(self.grad_norm_history) > 0:
            plt.figure(figsize=(width, height))
            # 平滑处理 Grad Norm
            smooth_grad_norm = smooth_curve(self.grad_norm_history, weight=0.9)
            plt.plot(self.steps_tracked, smooth_grad_norm, color="lime", linewidth=1.8, label="Smoothed Grad Norm")
            plt.xlabel("Training Step")
            plt.ylabel("Global Gradient Norm (L2)")
            plt.title("Global Gradient Norm per Iteration")
            plt.grid(True, linestyle="--", alpha=0.5)
            set_xticks_uniform(plt, self.steps_tracked, num_steps)
            plt.tight_layout()
            plt.savefig(self.grad_norm_fig_path, dpi=300) # 【修改点 3-a】
            plt.close() # 【修改点 3-b】
        
        # [修改 7] 在 finalize 末尾添加 Loss Scale 绘图
        if len(self.loss_scale_history) > 0:
            # 重新计算 width (因为前面的 width 是局部变量)
            num_steps = len(self.steps_tracked)
            width = max(12, num_steps / 3000)
            height = 8
            
            plt.figure(figsize=(width, height))
            plt.plot(self.steps_tracked, self.loss_scale_history, color="brown", linewidth=1.5, label="Loss Scale")
            plt.xlabel("Training Step")
            plt.ylabel("Loss Scale Value")
            plt.title("Dynamic Loss Scale Trajectory")
            plt.grid(True, linestyle="--", alpha=0.5)
            # 这是一个阶梯状的图，用 step 可能更好看，但 plot 也行
            if num_steps > 20:
                interval = max(1, num_steps // 20)
                plt.xticks(
                    np.arange(0, num_steps, interval),
                    [str(s) for s in self.steps_tracked[::interval]],
                    rotation=45,
                    fontsize=8
                )
            plt.tight_layout()
            plt.savefig(self.loss_scale_fig_path, dpi=300)
            plt.close()
            

        print(f"[✓] LoRA 参数与优化器状态变化跟踪完成")
        print(f"CSV 文件: {self.csv_path}")
        print(f"L2 变化曲线: {self.fig_path}")
        print(f"LoRA 变化/未变化数量曲线: {self.count_fig_path}")
        print(f"优化器变化/未变化数量曲线: {self.opt_count_fig_path}")
        print(f"Loss 曲线: {self.loss_fig_path}")
        print(f"LR 曲线: {self.lr_fig_path}")
        print(f"Grad Norm 曲线: {self.grad_norm_fig_path}")
        print(f"Loss Scale 曲线: {self.loss_scale_fig_path}")



        if close_writer and self.csv_file:
            self.csv_file.close()
            self.writer = None