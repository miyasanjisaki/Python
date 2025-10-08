import pandas as pd
import numpy as np

# 读取文件
file_path = r"C:\Users\SA_LINK\Desktop\20G.xlsx"
df = pd.read_excel(file_path)

# 参数
threshold = 1.0
gap_limit = 0.002
spike_std_factor = 3.0

results = []

# 每三列为一组：时间、电流、浓度
for i in range(0, df.shape[1], 3):
    time_col, current_col, label_col = df.columns[i:i + 3]
    time = df[time_col].dropna().values
    current = df[current_col].dropna().values

    # 浓度标签
    label = str(df[label_col].iloc[0]) if not pd.isna(df[label_col].iloc[0]) else f"group_{i // 3 + 1}"

    # 取绝对值再过滤
    current_abs = np.abs(current)
    valid_mask = current_abs > threshold
    time = time[valid_mask]
    current_abs = current_abs[valid_mask]

    if len(current_abs) == 0:
        results.append((np.nan, label))
        continue

    # 去掉尖峰：超过均值±3σ（使用绝对值）
    mean_val = np.mean(current_abs)
    std_val = np.std(current_abs)
    spike_mask = (current_abs > mean_val - spike_std_factor * std_val) & (
                current_abs < mean_val + spike_std_factor * std_val)
    time = time[spike_mask]
    current_abs = current_abs[spike_mask]

    if len(current_abs) == 0:
        results.append((np.nan, label))
        continue

    # 找连续段：时间间隔小于 gap_limit
    segments = []
    start = 0
    for j in range(1, len(time)):
        if time[j] - time[j - 1] > gap_limit:
            segments.append(current_abs[start:j])
            start = j
    segments.append(current_abs[start:])

    # 每段均值
    seg_means = [np.mean(seg) for seg in segments if len(seg) > 0]

    # 整体取这些段的平均
    overall_mean = np.mean(seg_means) if len(seg_means) > 0 else np.nan
    results.append((overall_mean, label))

# 输出结果
out_df = pd.DataFrame(results, columns=["平均电流(绝对值)", "浓度"])
output_path = "processed_20G_abs.xlsx"
out_df.to_excel(output_path, index=False)

output_path
