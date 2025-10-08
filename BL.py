#!/usr/bin/env python3
"""
morse_cluster_threshold_v2.py

用途：
  - 读取竖列 CSV（每列为一段序列，第一行如果是标签会被自动忽略）
  - 对每列提取连续 '1' 段长度并自动判定点/划阈值（可选 global/per-column/hybrid）
  - 合并短间隙：如果两个连续的 '1' 段间隙小于一定阈值（如 3），合并它们
  - 输出每列 dot/dash 统计，并把每列对应的 . / - 序列保存到输出 CSV

用法示例：
  python morse_cluster_threshold_v2.py --csv "E:/data/morse.csv" --out morse_parsed.csv --method per-column --factor 1.0

依赖：
  pip install numpy pandas scikit-learn
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

EPS = 1e-9

def to_numeric_series(s):
    # 将列转换为数值，非数值 -> NaN，然后 dropna
    return pd.to_numeric(s, errors='coerce').dropna().values

def binarize_signal(vals, threshold=None):
    """如果 vals 只有 0/1 或只有两类，直接返回二值。
       否则用 KMeans(k=2) 把背景/信号分开，返回 0/1 序列。
       如果传入 threshold，则直接按阈值 binarize。
    """
    vals = np.asarray(vals)
    if vals.size == 0:
        return np.array([], dtype=int)
    uniq = np.unique(vals)
    if set(uniq).issubset({0,1}):
        return vals.astype(int)
    # 如果基本是两峰但不是 0/1，用 KMeans 分为两簇
    if threshold is not None:
        return (vals > threshold).astype(int)
    X = vals.reshape(-1, 1)
    try:
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
        centers = km.cluster_centers_.ravel()
        active_label = int(np.argmax(centers))  # 振幅大的那簇视为“有信号”
        return (km.labels_ == active_label).astype(int)
    except Exception:
        # 万一 KMeans 失败，用简单阈值：mean + std*0.2
        thr = np.mean(vals) + 0.2 * np.std(vals)
        return (vals > thr).astype(int)

def merge_short_gaps(seq, max_gap_len=3):
    """合并短间隙：如果两个连续的 '1' 段间隙小于 max_gap_len（默认为 3），合并它们"""
    new_seq = []
    i = 0
    while i < len(seq):
        if seq[i] == 1:
            # 查找连续的 '1' 段
            start = i
            while i < len(seq) and seq[i] == 1:
                i += 1
            new_seq.extend([1] * (i - start))
        else:
            # 查找间隔的 '0' 段
            start = i
            while i < len(seq) and seq[i] == 0:
                i += 1
            gap_len = i - start
            # 如果 gap_len 小于 max_gap_len，则合并为 '1'
            if gap_len <= max_gap_len:
                new_seq.append(1)
            else:
                new_seq.extend([0] * gap_len)
    return new_seq

def runs_from_binary(seq):
    """从二值序列提取 (value, length) 的 runs 列表"""
    if len(seq) == 0:
        return []
    runs = []
    cur = seq[0]
    cnt = 1
    for x in seq[1:]:
        if x == cur:
            cnt += 1
        else:
            runs.append((int(cur), int(cnt)))
            cur = x
            cnt = 1
    runs.append((int(cur), int(cnt)))
    return runs

def fit_2cluster_log(lengths):
    """对正整数长度做 log 后用 GMM(2) 拟合，返回阈值等信息。
       若样本过少或 GMM 失败返回 None
    """
    lengths = np.array(lengths, dtype=float)
    if lengths.size < 4:
        return None
    X = np.log(lengths + EPS).reshape(-1, 1)
    try:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(X)
        labels = gmm.predict(X)
        means_log = gmm.means_.ravel()
        means = np.exp(means_log)
        # 把小/大 mean 排序，计算阈值为两均值中点（原尺度）
        idx_sorted = np.argsort(means)
        small_mean = means[idx_sorted[0]]
        large_mean = means[idx_sorted[1]]
        sizes = np.bincount(labels, minlength=2)
        sil = silhouette_score(X, labels) if len(X) > 2 else 0.0
        thresh = (small_mean + large_mean) / 2.0
        return {"thresh": float(thresh), "means": means.tolist(), "sizes": sizes.tolist(), "sil": float(sil), "model": gmm}
    except Exception:
        return None

def choose_threshold_from_lengths(all_lengths, fallback_quantile=0.75):
    """尝试 GMM -> KMeans -> quantile 回退，返回 thresh 和 info dict"""
    info = {}
    if len(all_lengths) == 0:
        return None, {"reason": "no_lengths"}
    # Prefer GMM on log
    res = fit_2cluster_log(all_lengths)
    if res is None:
        # fallback: quantile
        q = np.quantile(np.array(all_lengths), fallback_quantile)
        return float(q), {"reason": "quantile_fallback", "quantile": float(q)}
    res["reason"] = "gmm_ok"
    return float(res["thresh"]), res

def classify_runs_by_threshold(runs, thresh):
    """给一列 runs（list of (val,len)），以 thresh 判定 ones-runs 为 '.' 或 '-'；
       返回序列（例如 ['.','-','.',... ]）和统计
    """
    seq = []
    dots = dashes = 0
    for v, l in runs:
        if v == 1:
            if l <= thresh:
                seq.append('.'); dots += 1
            else:
                seq.append('-'); dashes += 1
        else:
            # skip zeros
            pass
    return seq, {"dots": dots, "dashes": dashes}


def process_file(csv_path, output_csv, method="per-column", factor=1.0, fallback_quantile=0.75, merge_gap=3, verbose=True):
    print("Start!\n")
    df = pd.read_csv(csv_path, header=None)
    ncols = df.shape[1]
    # collect per-column numeric arrays (drop NaN and non-numeric header automatically)
    col_vals = []
    for c in range(ncols):
        vals = to_numeric_series(df[c])
        col_vals.append(vals)

    # convert each column to binary (0/1) using amplitude KMeans if necessary
    bin_cols = []
    for vals in col_vals:
        bin_cols.append(binarize_signal(vals))

    # apply gap merging
    bin_cols = [merge_short_gaps(seq, max_gap_len=merge_gap) for seq in bin_cols]

    # extract ones-run lengths per column and overall
    col_runs = []
    col_one_lengths = []
    for seq in bin_cols:
        runs = runs_from_binary(seq)
        col_runs.append(runs)
        ones = [l for v, l in runs if v == 1]
        col_one_lengths.append(ones)

    all_lengths = [l for ones in col_one_lengths for l in ones]

    # compute global threshold
    global_thresh, global_info = choose_threshold_from_lengths(all_lengths, fallback_quantile=fallback_quantile)
    if verbose:
        print("全局 thresh:", global_thresh, "info:", global_info)
    if global_thresh is None:
        if verbose:
            print("没有可用的 '1' 段，无法计算阈值，终止。")
        return

    # 初始化结果列表
    results = []

    # 处理每列的数据
    for idx, runs in enumerate(col_runs):
        ones = col_one_lengths[idx]
        used_thresh = None
        info = {}
        if method == "global":
            used_thresh = global_thresh
            info["method"] = "global"
        elif method == "per-column":
            t, info2 = choose_threshold_from_lengths(ones, fallback_quantile=fallback_quantile)
            used_thresh = t if t is not None else global_thresh
            info.update(info2 if isinstance(info2, dict) else {"info": info2})
            info["method"] = "per-column"

        # 使用阈值对 runs 进行分类
        if used_thresh is None:
            seq, stats = [], {"dots": 0, "dashes": 0}
        else:
            seq, stats = classify_runs_by_threshold(runs, used_thresh)

        # 保存结果
        results.append({
            "column": idx,
            "dot_count": stats["dots"],
            "dash_count": stats["dashes"],
            "sequence": ''.join(seq),  # 将序列转换成字符串
            "threshold_used": used_thresh,
            "info": str(info)  # 将信息转为字符串格式
        })

    # 将结果转换为 DataFrame 并输出为 CSV
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    if verbose:
        print(f"结果已保存到 {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Morse dot/dash extractor from CSV columns")
    parser.add_argument("--csv", required=True, help="输入 CSV 文件路径")
    parser.add_argument("--out", required=True, help="输出解析后的 CSV 文件路径")
    parser.add_argument("--method", choices=["global", "per-column"], default="per-column", help="阈值判定方式")
    parser.add_argument("--factor", type=float, default=1.0, help="阈值缩放因子（当前未使用，保留以兼容旧用法）")
    parser.add_argument("--quantile", type=float, default=0.75, help="GMM 失败时的分位数回退阈值")
    parser.add_argument("--merge_gap", type=int, default=3, help="短间隙合并的最大长度（设为0禁用合并）")
    parser.add_argument("--verbose", action="store_true", help="打印处理过程信息")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    process_file(
        csv_path=args.csv,
        output_csv=args.out,
        method=args.method,
        factor=args.factor,
        fallback_quantile=args.quantile,
        merge_gap=args.merge_gap,
        verbose=args.verbose
    )
