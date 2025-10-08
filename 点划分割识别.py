#!/usr/bin/env python3
import pandas as pd

def runs_from_binary(seq):
    """提取 (value, length, start_index, end_index) 的 runs 列表"""
    runs = []
    if len(seq) == 0:
        return runs
    cur = seq[0]
    start_idx = 0
    cnt = 1
    for i, x in enumerate(seq[1:], start=1):
        if x == cur:
            cnt += 1
        else:
            runs.append((cur, cnt, start_idx, i))  # [start_idx, i)
            cur = x
            start_idx = i
            cnt = 1
    runs.append((cur, cnt, start_idx, len(seq)))  # 最后一段
    return runs

def preprocess(csv_path, out_path):
    # 读取原始数据
    df = pd.read_csv(csv_path, header=None)
    results = []

    # 只处理第1列和第3列（索引 0 和 2）
    signal_cols = [0, 2]

    for col in signal_cols:
        # 只处理 0/1 数据
        seq = df[col].dropna()
        seq = pd.to_numeric(seq, errors="coerce").dropna().astype(int).tolist()

        runs = runs_from_binary(seq)
        for val, length, start, end in runs:
            if val == 1:  # 只统计 1 的片段
                if col == 0:
                    label = '.'   # 第1列 → 点
                elif col == 2:
                    label = '-'   # 第3列 → 杠
                else:
                    label = '?'   # 其他列未知
                results.append({
                    "column": col,
                    "start_row": start,
                    "end_row": end-1,  # 包含的最后一行
                    "length": length,
                    "label": label
                })

    # 保存到新 CSV
    out_df = pd.DataFrame(results)
    out_df.to_csv(out_path, index=False)
    print(f"已生成训练集：{out_path}, 共 {len(results)} 条样本")

if __name__ == "__main__":
    preprocess("E:/Python/XLJ2.csv", "E:/Python/morse_labeled.csv")
