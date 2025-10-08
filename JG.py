#!/usr/bin/env python3
# coding: utf-8
"""
extract_zero_runs.py

按列统计连续的 0 段长度，并按列输出到 CSV。

用法：
  python extract_zero_runs.py --input ansn.csv --output zero_runs.csv

参数：
  --input            输入 CSV（默认无 header）
  --output           输出 CSV，列名 col0, col1, ...
  --min-run-length   只保留长度 >= 指定值的段（默认 1）
  --silent           不打印详细信息
  --treat-nonzero-as-nonzero  默认行为：任何非 0 值视为非 0；若为 False 可以将非数字视为 0（慎用）

注意：
  默认将非数值或缺失用 0 填充（如需改行为，把 fillna(0) 改为 fillna(1)）
"""
import argparse
import pandas as pd
import numpy as np
import sys
from typing import List

def extract_zero_runs_from_series(col_values: List[int], min_run_length: int = 1) -> List[int]:
    """返回该列中所有连续 0 段的长度（只返回 >= min_run_length 的段）"""
    runs = []
    cnt = 0
    for v in col_values:
        if v == 0:
            cnt += 1
        else:
            if cnt >= min_run_length:
                runs.append(int(cnt))
            cnt = 0
    # 尾段
    if cnt >= min_run_length:
        runs.append(int(cnt))
    return runs

def extract_zero_runs(input_csv: str, output_csv: str, min_run_length: int = 1,
                      verbose: bool = True, treat_non_numeric_as_zero: bool = True):
    # 读取 CSV，默认无 header，保持原样
    try:
        df = pd.read_csv(input_csv, header=None, dtype=str)
    except Exception as e:
        print(f"[error] 读取文件失败: {e}", file=sys.stderr)
        raise

    nrows, ncols = df.shape
    if verbose:
        print(f"[info] 载入 {input_csv}: {nrows} 行 × {ncols} 列")

    all_runs = []
    max_runs = 0

    for c in range(ncols):
        # 尝试把列转为数值，非数值根据 treat_non_numeric_as_zero 决定如何处理
        col_raw = df.iloc[:, c].values
        # 先转为数值，非数字会变为 NaN
        col_num = pd.to_numeric(pd.Series(col_raw), errors='coerce')
        if treat_non_numeric_as_zero:
            col_num = col_num.fillna(0)
        else:
            # 将 NaN 替为 1（认为非数字不是 0）
            col_num = col_num.fillna(1)
        # 再转成 int（可能将浮点 0.0/1.0 转为 0/1）
        try:
            col_int = col_num.astype(int).tolist()
        except Exception:
            # 兜底：把接近 0 的视为 0，其它视为 1
            col_int = [0 if (isinstance(x, (int, float)) and abs(x) < 1e-9) else 1 for x in col_num]

        runs = extract_zero_runs_from_series(col_int, min_run_length=min_run_length)
        all_runs.append(runs)
        max_runs = max(max_runs, len(runs))
        if verbose:
            total_zeros = sum(runs)
            print(f"[col {c}] 找到 {len(runs)} 段 0（总长度 {total_zeros}），段长列表（前 20）: {runs[:20]}")

    # 对齐长度并输出
    out_dict = {}
    for c, runs in enumerate(all_runs):
        padded = runs + [None] * (max_runs - len(runs))
        out_dict[f"col{c}"] = padded

    out_df = pd.DataFrame(out_dict)
    # 将 None 保持为空单元格保存
    out_df.to_csv(output_csv, index=False, header=True, encoding='utf-8-sig')

    if verbose:
        print(f"[info] 已保存到 {output_csv} (每列为原始列的 0 段长度，空白为无更多段)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按列统计连续 0 段长度并逐列输出")
    parser.add_argument("--input", required=True, help="输入 CSV 文件路径（默认无 header）")
    parser.add_argument("--output", required=True, help="输出 CSV 文件路径")
    parser.add_argument("--min-run-length", type=int, default=1,
                        help="只保留长度 >= 此值 的 0 段，默认 1")
    parser.add_argument("--silent", dest="silent", action="store_true", help="静默模式，不打印信息")
    parser.add_argument("--treat-non-numeric-as-zero", dest="treat_non_numeric_as_zero",
                        action="store_true", help="把非数值/缺失视为 0（默认开启）")
    parser.set_defaults(treat_non_numeric_as_zero=True)
    args = parser.parse_args()

    extract_zero_runs(args.input, args.output, min_run_length=args.min_run_length,
                      verbose=not args.silent,
                      treat_non_numeric_as_zero=args.treat_non_numeric_as_zero)
