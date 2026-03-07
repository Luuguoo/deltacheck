import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import sys
import os
import math

# ================= 1. 用户配置区域 (User Configuration) =================

# 1.1 文件列表 (支持任意数量)
FILES_CONFIG = [
    {"path": "../opt-1.3B_20260202_164404_lora_gradient_norm_l2.csv", "title": "OPT-1.3B"},
    #{"path": "../opt-1.3B_20251213_212417_lora_gradient_norm_l2.csv", "title": "OPT-1.3B"},
    #{"path": "../opt-2.7B_20251229_174658_lora_gradient_norm_l2.csv", "title": "OPT-2.7B"},
    #{"path": "../opt-6.7b_20251231_005041_lora_gradient_norm_l2.csv", "title": "OPT-6.7B"},
    #{"path": "../opt-13b_20260101_112900_lora_gradient_norm_l2.csv", "title": "OPT-13B"},
    #{"path":"../Qwen3-1.7B_20251226_232752_lora_gradient_norm_l2.csv", "title": "Qwen3-1.7B"},
    #{"path":"../Qwen3-4B_20251228_223048_lora_gradient_norm_l2.csv", "title": "Qwen3-4B"},
    #{"path":"../Qwen3-8B_20251227_185756_lora_gradient_norm_l2.csv", "title": "Qwen3-8B"},
    #{"path":"../llama3-1B_20251214_161518_lora_gradient_norm_l2_finegrained.csv", "title": "LLaMA-3.2-1B"},
    #{"path":"../Llama-3.2-3B_20260104_225502_lora_gradient_norm_l2.csv", "title": "LLaMA-3.2-3B"},
]

# 1.2 算法选择 (供对比实验使用)
# 稳定性检测算法: 'geometric_elbow' (推荐), 'kneedle_basic'
STABILITY_METHOD = 'geometric_elbow' 
# 阈值计算算法: 'max_gap' (推荐), 'percentile'
THRESHOLD_METHOD = 'max_gap'

# 1.3 一致性控制
# 若各模型计算出的稳定点/阈值差异小于此(CV < 5%)，则取平均值统一标准
CONSISTENCY_TOLERANCE = 0.05

# 1.4 通用算法参数
DATA_INTERVAL = 50 
GEOMETRY_START_RATIO = 0.05  # 几何计算忽略前 5% (去Warmup)
FORCE_MIN_RATIO = 0.15       # 强制稳定点必须在 15% 以后
SEARCH_QUANTILE = 0.5        # 找 Gap 时只看数值最小的前 50%
SAFETY_MARGIN = 0.2          # 阈值上浮 20%
VOLATILITY_REFERENCE_RANGE = 0.5  # 波动率基准取后 50%
RELATIVE_VOLATILITY_TOLERANCE = 3.0 # 允许波动率为基准的 3 倍

# ================= 2. 算法库 (Algorithm Library) =================

class StabilityAlgorithms:
    @staticmethod
    def geometric_elbow(y_values, step_series):
        """
        [核心算法] 对数几何肘部法 (带谷底截断优化)
        1. 寻找全局最低点(谷底)，截断后续的回升/漂移段。
        2. 在下降段进行对数变换。
        3. 计算几何最大距离点。
        """
        total_len = len(y_values)
        start_idx = int(total_len * GEOMETRY_START_RATIO)
        
        # --- 步骤 A: 寻找谷底 (防止U型曲线后半段干扰) ---
        # 忽略前 10% 防止初期震荡被误判为最低点
        search_min_start = int(total_len * 0.10)
        if search_min_start < total_len:
            local_min_idx = np.argmin(y_values[search_min_start:])
            global_min_idx = search_min_start + local_min_idx
        else:
            global_min_idx = total_len - 1

        # 谷底缓冲: 向后多看 10%，确保囊括平原区
        buffer_len = int(total_len * 0.10)
        end_idx = min(total_len, global_min_idx + buffer_len)
        
        # 保护机制: 如果截断后太短，就用全长
        if end_idx < start_idx + 50: end_idx = total_len
        
        y_seg = y_values[start_idx:end_idx]
        x_seg = np.arange(start_idx, end_idx)
        
        if len(y_seg) < 10: return step_series.iloc[0], 0.0
        
        # --- 步骤 B: 对数空间几何计算 ---
        y_log = np.log(y_seg + 1e-9)
        
        # 归一化
        y_norm = (y_log - y_log.min()) / (y_log.max() - y_log.min())
        x_norm = (x_seg - x_seg.min()) / (x_seg.max() - x_seg.min())
        
        # 向量投影计算距离
        vec_line = np.array([x_norm[-1], y_norm[-1]]) - np.array([x_norm[0], y_norm[0]])
        distances = []
        for i in range(len(x_norm)):
            vec_p = np.array([x_norm[i], y_norm[i]]) - np.array([x_norm[0], y_norm[0]])
            d = np.abs(vec_p[0]*vec_line[1] - vec_p[1]*vec_line[0]) / np.linalg.norm(vec_line)
            distances.append(d)
            
        # --- 步骤 C: 强制位置约束 ---
        min_allowed_idx = int(total_len * FORCE_MIN_RATIO)
        for i in range(len(distances)):
            abs_idx = start_idx + i
            if abs_idx < min_allowed_idx: distances[i] = -1.0
            
        best_local_idx = np.argmax(distances)
        best_global_idx = start_idx + best_local_idx
        
        # 返回 Step 值 和 比例
        final_step = step_series.iloc[best_global_idx]
        final_ratio = best_global_idx / total_len
        return final_step, final_ratio

    @staticmethod
    def kneedle_basic(y_values, step_series):
        """基础 Kneedle (不带谷底截断，仅作对比)"""
        # 简化的实现，仅用于对比实验
        return StabilityAlgorithms.geometric_elbow(y_values, step_series) # 暂时复用逻辑

class ThresholdAlgorithms:
    @staticmethod
    def max_gap_log(values, sorted_modules):
        """
        对数空间最大间隙法
        在 Log 空间计算 Gap，避免大数值主导排序和间隙计算。
        """
        # 1. 转换到对数空间 (防止 0 值报错)
        log_values = np.log(values + 1e-12)
        
        limit_idx = int(len(values) * SEARCH_QUANTILE)
        if limit_idx < 2: limit_idx = len(values) - 1
        
        # 2. 计算对数域的差分
        gaps = np.diff(log_values[:limit_idx+1])
        
        if len(gaps) == 0: return values[0] * 1.1, [sorted_modules[0]['name']]
        
        max_idx = np.argmax(gaps)
        candidates = [m['name'] for m in sorted_modules[:max_idx+1]]
        
        # 3. 在对数域计算阈值
        log_v_low = log_values[max_idx]
        log_v_high = log_values[max_idx+1]
        
        # 阈值设在对数间隙的 SAFETY_MARGIN 处
        log_thresh = log_v_low + (log_v_high - log_v_low) * SAFETY_MARGIN
        
        # 4. 还原回线性空间
        thresh = np.exp(log_thresh)
        return thresh, candidates

    @staticmethod
    def percentile(values, sorted_modules):
        """简单分位数法 (Bottom 10%)"""
        idx = int(len(values) * 0.10)
        candidates = [m['name'] for m in sorted_modules[:idx+1]]
        thresh = values[idx] * 1.2
        return thresh, candidates

# ================= 3. 核心处理逻辑 (Core Logic) =================

def load_data(path):
    if not os.path.exists(path): return None, None, None
    df = pd.read_csv(path)
    if 'Step' not in df.columns: df['Step'] = df.index * DATA_INTERVAL
    print(f"[{path}] 数据已加载. 总行数: {len(df)}")
    
    # 剔除 Step 0
    df = df.iloc[1:].reset_index(drop=True) 
    rel_cols = [c for c in df.columns if 'Rel' in c and ('Bottom' in c or 'Mid' in c or 'Top' in c)]
    
    # 平滑处理
    df_smooth = df.copy()
    w = max(7, int(len(df)/40))
    if w % 2 == 0: w += 1
    for c in rel_cols:
        try: df_smooth[c] = savgol_filter(df[c], w, 3)
        except: df_smooth[c] = df[c].rolling(10).median().bfill().ffill()
    return df, df_smooth, rel_cols

def filter_volatility_log(df_smooth, candidates, rel_cols, stable_step): 
    """
    独立封装波动过滤 (对数空间 Jitter)
    将波动评估对齐到 Log 语义：计算 log(series) - log(trend) 的标准差。
    这直接反映了"倍数级"的波动，而非绝对数值的波动。
    """
    total = len(df_smooth)
    ref_df = df_smooth.iloc[int(total*(1-VOLATILITY_REFERENCE_RANGE)):]
    
    def get_log_jitter(s):
        # 1. 转换到对数域
        s_log = np.log(s + 1e-12)
        
        # 2. 在对数域提取趋势
        w = max(5, int(len(s)*0.05))
        # 使用新版 Pandas 写法
        t_log = s_log.rolling(w, center=True).mean().bfill().ffill()
        
        # 3. 计算对数残差的标准差 (无需再除以均值，Log差值本身即相对比例)
        return (s_log - t_log).std()

    # 计算全局基准 (在对数域)
    all_jitters = [get_log_jitter(ref_df[c]) for c in rel_cols]
    
    # 设定限制
    limit = np.median(all_jitters) * RELATIVE_VOLATILITY_TOLERANCE
    limit = max(limit, 0.05) # [修改] 对数域的 0.05 大约对应 5% 的相对波动
    
    eval_df = df_smooth[df_smooth['Step'] >= stable_step]
    final = []
    rejected = []
    
    for c in candidates:
        # 对每个候选模块计算 Log Jitter
        if get_log_jitter(eval_df[c]) <= limit: 
            final.append(c)
        elif len(final)==0 and c==candidates[0]: 
            final.append(c) # 强制保留最小的
        else:
            rejected.append(c)
            
    return final, rejected

def run_pipeline_single_file(df, df_smooth, rel_cols, total_steps):
    """
    [关键] 执行完整的 4 步检测流程
    1. 全局粗测 -> 2. 间隙初选 -> 3. 波动过滤 -> 4. 稳定点精修
    """
    # --- 1. 全局粗略稳定性检测 (Pass 1) ---
    y_mean = df_smooth[rel_cols].mean(axis=1).values
    
    # 根据配置选择算法
    if STABILITY_METHOD == 'geometric_elbow':
        rough_step, _ = StabilityAlgorithms.geometric_elbow(y_mean, df_smooth['Step'])
    else:
        rough_step, _ = StabilityAlgorithms.kneedle_basic(y_mean, df_smooth['Step'])
        
    # --- 2. 阈值计算 & 候选初选 (Pass 2) ---
    # 使用粗略稳定点之后的数据
    stable_data = df_smooth[df_smooth['Step'] >= rough_step]
    if len(stable_data) < 5: stable_data = df_smooth.iloc[-10:]
    
    mod_vals = [{'name': c, 'value': stable_data[c].median()} for c in rel_cols]
    sorted_mods = sorted(mod_vals, key=lambda x: x['value'])
    vals = np.array([m['value'] for m in sorted_mods])
    
    if THRESHOLD_METHOD == 'percentile':
        thresh, candidates = ThresholdAlgorithms.percentile(vals, sorted_mods)
    else:
        thresh, candidates = ThresholdAlgorithms.max_gap_log(vals, sorted_mods)

    # --- 3. 波动过滤 (Pass 3) ---
    final_candidates, rejected = filter_volatility_log(df_smooth, candidates, rel_cols, rough_step)
    
    # --- 4. [恢复的关键步骤] 稳定点精修 (Pass 4) ---
    # 只使用 final_candidates 的曲线来重新计算几何肘部
    if final_candidates:
        target_trend = df_smooth[final_candidates].mean(axis=1).values
        if STABILITY_METHOD == 'geometric_elbow':
            refined_step, refined_ratio = StabilityAlgorithms.geometric_elbow(target_trend, df_smooth['Step'])
        else:
            refined_step, refined_ratio = StabilityAlgorithms.kneedle_basic(target_trend, df_smooth['Step'])
    else:
        refined_step = rough_step
        refined_ratio = rough_step / total_steps

    # 重新计算稳定后的中位数
    final_stable_data = df_smooth[df_smooth['Step'] >= refined_step]
    if len(final_stable_data) < 5: final_stable_data = df_smooth.iloc[-10:]
    
    all_mod_stats = []
    for c in rel_cols:
        val = final_stable_data[c].median()
        all_mod_stats.append({'name': c, 'value': val})
    
    # 按梯度从小到大排序
    full_ranking = sorted(all_mod_stats, key=lambda x: x['value'])

    return {
        'stable_step': refined_step,
        'stable_ratio': refined_ratio,
        'threshold': thresh,
        'final_candidates': final_candidates,
        'rejected': rejected,
        'full_ranking': full_ranking 
    }

def main():
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 动态布局计算
    N = len(FILES_CONFIG)
    cols = min(N, 2)
    rows = math.ceil(N / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9*cols, 6*rows), constrained_layout=True)
    if N > 1: axes = axes.flatten()
    else: axes = [axes]

    # 2. 批处理分析

    # 定义 Log 文件路径
    LOG_FILE = "analysis_result.log"

    results = []
    dfs_cache = [] 
    
    print(f"=== 开始批处理分析 | 算法: {STABILITY_METHOD} + {THRESHOLD_METHOD} ===")
    
    for conf in FILES_CONFIG:
        df, dfs_smooth, rcols = load_data(conf['path'])
        if df is None: 
            results.append(None); dfs_cache.append(None)
            continue
            
        total_steps = df['Step'].max()
        
        # 执行完整 Pipeline
        res = run_pipeline_single_file(df, dfs_smooth, rcols, total_steps)
        res['total_steps'] = total_steps
        
        results.append(res)
        dfs_cache.append((df, dfs_smooth, rcols))
        print(f"  > {conf['title']}: 稳定点={res['stable_step']} ({res['stable_ratio']:.1%}), 阈值={res['threshold']:.2e}")
        # 输出 Log 文件 (追加模式)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*30}\n")
            f.write(f"Title: {conf['title']}\n")
            f.write(f"Date: {pd.Timestamp.now()}\n")
            f.write(f"{'-'*30}\n")
            f.write(f"Stable Step:  {res['stable_step']}\n")
            f.write(f"Stable Ratio: {res['stable_ratio']:.2%}\n")
            f.write(f"Threshold:    {res['threshold']:.6e}\n")
            f.write(f"Selected Modules ({len(res['final_candidates'])}): {res['final_candidates']}\n")
            f.write(f"Rejected Modules ({len(res['rejected'])}): {res['rejected']}\n")
            f.write(f"{'-'*30}\n")
            f.write(f"Full Gradient Norm Ranking (Ascending):\n")
            
            # 输出所有模块的排序 (Name: Value)
            for rank, item in enumerate(res['full_ranking'], 1):
                # 标记是否被选中
                status = "[SELECTED]" if item['name'] in res['final_candidates'] else ""
                f.write(f"  {rank:02d}. {item['name']:<20} : {item['value']:.4e} {status}\n")
            f.write(f"{'='*30}\n")

    # 3. 一致性检查 (Consistency Check)
    valid_results = [r for r in results if r is not None]
    if len(valid_results) > 1:
        ratios = [r['stable_ratio'] for r in valid_results]
        threshs = [r['threshold'] for r in valid_results]
        
        cv_ratio = np.std(ratios) / np.mean(ratios)
        cv_thresh = np.std(threshs) / np.mean(threshs)
        
        print(f"\n=== 一致性检查 (容忍度 CV < {CONSISTENCY_TOLERANCE:.0%}) ===")
        print(f"  > 稳定比例 CV: {cv_ratio:.2%} | 均值: {np.mean(ratios):.1%}")
        print(f"  > 阈值 CV:    {cv_thresh:.2%} | 均值: {np.mean(threshs):.2e}")
        
        if cv_ratio < CONSISTENCY_TOLERANCE and cv_thresh < CONSISTENCY_TOLERANCE:
            print("  >>> 检查通过: 参数一致，将应用均值统一展示。")
            unified_ratio = np.mean(ratios)
            unified_thresh = np.mean(threshs)
            
            for res in results:
                if res:
                    res['stable_step'] = int(res['total_steps'] * unified_ratio)
                    res['stable_ratio'] = unified_ratio 
                    res['threshold'] = unified_thresh
        else:
            print("  >>> 检查未通过: 保持各模型独立参数。")

    # 4. 绘图
    print("\n=== 开始绘图 ===")
    for i, res in enumerate(results):
        ax = axes[i]
        if res is None: 
            ax.text(0.5, 0.5, "Data Error", ha='center'); continue
            
        df, df_smooth, _ = dfs_cache[i]
        title = FILES_CONFIG[i]['title']
        
        # 绘制曲线
        for col in df_smooth.columns:
            if 'Rel' not in col: continue
            clean = col.replace('_Rel', '')
            if col in res['final_candidates']:
                ax.plot(df_smooth['Step'], df_smooth[col], label=clean, lw=2.5, alpha=1.0, zorder=10)
            elif col in res['rejected']:
                ax.plot(df_smooth['Step'], df_smooth[col], ls=':', lw=1.5, c='#d62728', alpha=0.8)
            else:
                ax.plot(df_smooth['Step'], df_smooth[col], c='#C0C0C0', lw=1.0, alpha=0.2)
        
        # 绘制稳定点
        step_val = res['stable_step']
        ratio_val = res['stable_ratio']
        thresh_val = res['threshold']
        
        ax.axvline(step_val, c='#333333', ls='--')
        # 文本显示百分比
        ax.text(step_val + df['Step'].max()*0.02, thresh_val*5, 
                f"Stability\n{step_val}\n({ratio_val:.1%})", 
                fontsize=9, fontweight='bold', color='#333333')
        
        # 绘制阈值
        ax.hlines(thresh_val, 0, df['Step'].max(), colors='red', linestyles='-.')
        ax.text(df['Step'].max(), thresh_val*1.1, f"Limit: {thresh_val:.1e}", 
                ha='right', color='red', fontweight='bold')
        
        ax.set_title(title, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.2)
        
        h, l = ax.get_legend_handles_labels()
        filt_h, filt_l = [], []
        for hh, ll in zip(h, l):
            if not ll.startswith('_'): filt_h.append(hh); filt_l.append(ll)
        ax.legend(filt_h, filt_l, loc='upper right', fontsize=8, title='Candidates')

    for j in range(i+1, len(axes)): axes[j].axis('off')
    
    # 按方法名动态命名图片
    out_file = f"new_analysis_{STABILITY_METHOD}_{THRESHOLD_METHOD}20260210.png"
    plt.savefig(out_file, dpi=300)
    print(f"\n>>> 结果已保存至: {out_file}")

if __name__ == "__main__":
    main()