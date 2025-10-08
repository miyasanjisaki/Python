#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dotdash_lstm_gmm.py

目的：
  - 使用与 BL.py 同样的信号预处理流程（列转数值、KMeans二值化、短间隙合并、runs提取）
  - 使用 GMM 对每列（或全局）ones-runs 的长度进行 2 类聚类，自动得到点/划阈值进行自标注
  - 以每个 '1' 段对应的原始振幅序列为一条样本，构建 LSTM 序列分类模型（dot vs dash）
  - 支持训练、验证，并输出模型和预测结果 CSV
  - 优化：自动选择 GPU（如可用），支持自动混合精度 AMP，加速训练

依赖：
  pip install numpy pandas scikit-learn torch

用法示例（GPU 优先）：
  python dotdash_lstm_gmm.py --csv DH1.csv --out_model dotdash_lstm_gmm.pth --out_preds dotdash_lstm_gmm_preds.csv --method per-column --epochs 10 --merge_gap 3 --norm zscore --bidirectional --hidden 64 --layers 1 --device auto --amp --verbose
"""
import argparse
import os
import sys
import random
import math
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

EPS = 1e-9


# ========== 基础工具函数（与 BL.py 保持一致/扩展） ==========

def to_numeric_series(s: pd.Series) -> np.ndarray:
    """将列转换为数值，非数值 -> NaN，然后 dropna，返回 numpy 数组"""
    return pd.to_numeric(s, errors='coerce').dropna().values


def binarize_signal(vals: np.ndarray, threshold: float = None) -> List[int]:
    """如果 vals 只有 0/1 或只有两类，直接返回二值。
       否则用 KMeans(k=2) 把背景/信号分开，返回 0/1 序列。
       如果传入 threshold，则直接按阈值二值化。
    """
    vals = np.asarray(vals)
    if vals.size == 0:
        return []
    uniq = np.unique(vals)
    if set(uniq).issubset({0, 1}):
        return vals.astype(int).tolist()
    if threshold is not None:
        return (vals > threshold).astype(int).tolist()
    X = vals.reshape(-1, 1)
    try:
        km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
        centers = km.cluster_centers_.ravel()
        active_label = int(np.argmax(centers))  # 振幅大的那簇视为“有信号”
        return (km.labels_ == active_label).astype(int).tolist()
    except Exception:
        thr = np.mean(vals) + 0.2 * np.std(vals)
        return (vals > thr).astype(int).tolist()


def merge_short_gaps(seq: List[int], max_gap_len: int = 3) -> List[int]:
    """合并短间隙：如果两个连续的 '1' 段间隙小于等于 max_gap_len，则将该间隙视为 '1'（连成一段）"""
    new_seq = []
    i = 0
    n = len(seq)
    while i < n:
        if seq[i] == 1:
            start = i
            while i < n and seq[i] == 1:
                i += 1
            new_seq.extend([1] * (i - start))
        else:
            start = i
            while i < n and seq[i] == 0:
                i += 1
            gap_len = i - start
            if gap_len <= max_gap_len:
                new_seq.append(1)
            else:
                new_seq.extend([0] * gap_len)
    return new_seq


def runs_with_indices(seq: List[int]) -> List[Tuple[int, int, int, int]]:
    """从二值序列提取 runs 列表: (value, length, start_index, end_index)"""
    runs = []
    if not seq:
        return runs
    n = len(seq)
    i = 0
    while i < n:
        v = seq[i]
        j = i
        while j < n and seq[j] == v:
            j += 1
        runs.append((int(v), int(j - i), i, j))  # [i, j)
        i = j
    return runs


def fit_2cluster_log(lengths: List[int]) -> Dict[str, Any] or None:
    """对正整数长度做 log 后用 GMM(2) 拟合，返回包含阈值等信息的 dict，失败返回 None"""
    lengths = np.array(lengths, dtype=float)
    if lengths.size < 4:
        return None
    X = np.log(lengths + EPS).reshape(-1, 1)
    try:
        gmm = GaussianMixture(n_components=2, random_state=0, n_init=10).fit(X)
        labels = gmm.predict(X)
        means_log = gmm.means_.ravel()
        means = np.exp(means_log)
        idx_sorted = np.argsort(means)
        small_mean = means[idx_sorted[0]]
        large_mean = means[idx_sorted[1]]
        sizes = np.bincount(labels, minlength=2)
        sil = silhouette_score(X, labels) if len(X) > 2 else 0.0
        thresh = (small_mean + large_mean) / 2.0
        return {
            "thresh": float(thresh),
            "means": means.tolist(),
            "sizes": sizes.tolist(),
            "sil": float(sil),
            "model": gmm
        }
    except Exception:
        return None


def choose_threshold_from_lengths(all_lengths: List[int], fallback_quantile: float = 0.75) -> Tuple[float or None, Dict[str, Any]]:
    """尝试 GMM -> quantile 回退，返回 (thresh, info)"""
    if len(all_lengths) == 0:
        return None, {"reason": "no_lengths"}
    res = fit_2cluster_log(all_lengths)
    if res is None:
        q = np.quantile(np.array(all_lengths, dtype=float), fallback_quantile)
        return float(q), {"reason": "quantile_fallback", "quantile": float(q)}
    res["reason"] = "gmm_ok"
    return float(res["thresh"]), res


# ========== 数据集构建（以每个 ones-run 的原始振幅序列为样本） ==========

def extract_segments_from_column(vals: np.ndarray,
                                 method: str,
                                 fallback_quantile: float,
                                 max_gap_len: int,
                                 global_thresh: float = None,
                                 verbose: bool = False) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
    """
    从单列数据中提取每个 ones-run 的原始振幅序列，并以 GMM 阈值进行自标注。
    返回 (segments, used_thresh, info)
    segments: list of { 'seq': np.ndarray[float], 'length': int, 'label': int(0=dot,1=dash), 'start': int, 'end': int }
    """
    # 二值化 + 间隙合并
    bin_seq = binarize_signal(vals)
    bin_seq = merge_short_gaps(bin_seq, max_gap_len=max_gap_len)

    runs = runs_with_indices(bin_seq)
    ones_lengths = [l for v, l, s, e in runs if v == 1]

    # 选择阈值
    info = {}
    if method == "global":
        used_thresh = global_thresh
        info["method"] = "global"
    else:
        used_thresh, info2 = choose_threshold_from_lengths(ones_lengths, fallback_quantile=fallback_quantile)
        if used_thresh is None and global_thresh is not None:
            used_thresh = global_thresh
            info2 = {"reason": "fallback_to_global"}
        info.update(info2 if isinstance(info2, dict) else {"info": info2})
        info["method"] = "per-column"

    # 生成段序列与标签
    segments = []
    for v, l, s, e in runs:
        if v != 1:
            continue
        # 原始振幅序列片段
        seg_vals = vals[s:e]
        # 标注：长度 <= 阈值 => dot(0)，否则 dash(1)
        if used_thresh is None:
            # 没有阈值时跳过
            if verbose:
                print("警告：阈值缺失，跳过该列的ones段")
            continue
        label = 0 if l <= used_thresh else 1
        segments.append({
            "seq": np.asarray(seg_vals, dtype=np.float32),
            "length": int(l),
            "label": int(label),
            "start": int(s),
            "end": int(e)
        })
    return segments, used_thresh, info


def build_all_segments(df: pd.DataFrame,
                       method: str = "per-column",
                       fallback_quantile: float = 0.75,
                       max_gap_len: int = 3,
                       verbose: bool = True) -> Tuple[List[Dict[str, Any]], Dict[int, float], Dict[int, Dict[str, Any]]]:
    """
    针对整个 CSV，构建所有列的 segments。
    返回：
      - all_segments: list of { 'column': int, 'seq': np.ndarray, 'length': int, 'label': int, 'start': int, 'end': int }
      - column_thresh: 每列使用的阈值字典
      - column_info: 每列的阈值信息字典
    """
    ncols = df.shape[1]
    col_vals = [to_numeric_series(df[c]) for c in range(ncols)]

    # 先计算全局 ones 长度集合（用于 global 方法或 per-column 回退）
    all_lengths = []
    for vals in col_vals:
        bin_seq = binarize_signal(vals)
        bin_seq = merge_short_gaps(bin_seq, max_gap_len=max_gap_len)
        runs = runs_with_indices(bin_seq)
        all_lengths.extend([l for v, l, s, e in runs if v == 1])

    global_thresh, global_info = choose_threshold_from_lengths(all_lengths, fallback_quantile=fallback_quantile)
    if verbose:
        print("全局 thresh:", global_thresh, "info:", global_info)

    all_segments = []
    column_thresh = {}
    column_info = {}

    for idx, vals in enumerate(col_vals):
        segments, used_thresh, info = extract_segments_from_column(
            vals,
            method=method,
            fallback_quantile=fallback_quantile,
            max_gap_len=max_gap_len,
            global_thresh=global_thresh,
            verbose=verbose
        )
        column_thresh[idx] = used_thresh
        column_info[idx] = info
        for seg in segments:
            seg2 = dict(seg)
            seg2["column"] = idx
            all_segments.append(seg2)

    if verbose:
        dot_cnt = sum(1 for s in all_segments if s["label"] == 0)
        dash_cnt = sum(1 for s in all_segments if s["label"] == 1)
        print(f"样本统计：dot={dot_cnt}, dash={dash_cnt}, total={len(all_segments)}")

    return all_segments, column_thresh, column_info


# ========== 归一化 ==========

def normalize_segment(seq: np.ndarray, mode: str = "zscore") -> np.ndarray:
    if mode == "none":
        return seq.astype(np.float32)
    elif mode == "zscore":
        mu = float(np.mean(seq)) if seq.size > 0 else 0.0
        sd = float(np.std(seq)) if seq.size > 0 else 1.0
        if sd < EPS:
            sd = 1.0
        return ((seq - mu) / sd).astype(np.float32)
    elif mode == "minmax":
        mn = float(np.min(seq)) if seq.size > 0 else 0.0
        mx = float(np.max(seq)) if seq.size > 0 else 1.0
        if mx - mn < EPS:
            return np.zeros_like(seq, dtype=np.float32)
        return ((seq - mn) / (mx - mn)).astype(np.float32)
    else:
        return seq.astype(np.float32)


# ========== 数据集与模型 ==========

class DotDashSegmentDataset(Dataset):
    def __init__(self, segments: List[Dict[str, Any]], norm: str = "zscore"):
        self.samples = []
        for s in segments:
            seq = normalize_segment(s["seq"], mode=norm)
            # 输入为 (L, 1)
            self.samples.append({
                "x": torch.from_numpy(seq).view(-1, 1),  # (L, 1)
                "length": int(len(seq)),
                "label": int(s["label"]),
                "meta": {k: s[k] for k in ["column", "start", "end", "length"]}
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        smp = self.samples[idx]
        return smp["x"], smp["length"], smp["label"], smp["meta"]


def collate_batch(batch):
    xs, lengths, labels, metas = [], [], [], []
    for x, l, y, m in batch:
        xs.append(x)
        lengths.append(l)
        labels.append(y)
        metas.append(m)
    # pad 到同一长度
    padded = nn.utils.rnn.pad_sequence(xs, batch_first=True)  # (B, T_max, 1)
    lengths = torch.tensor(lengths, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded, lengths, labels, metas


class LSTMClassifier(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1, bidirectional=False, dropout=0.0):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0.0)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, 2)

    def forward(self, x, lengths):
        # x: (B, T, 1)  lengths: (B,)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, (h_n, c_n) = self.lstm(packed)
        # h_n: (num_layers * num_directions, B, hidden_size)
        if self.bidirectional:
            # 取最后一层的前向和后向 hidden 拼接
            # 层数为 num_layers，方向为2（forward/backward），排列为 [layer0_forward, layer0_backward, layer1_forward, layer1_backward, ...]
            h_forward = h_n[-2]  # 最后一层的前向
            h_backward = h_n[-1]  # 最后一层的后向
            h_last = torch.cat([h_forward, h_backward], dim=1)  # (B, 2*hidden)
        else:
            h_last = h_n[-1]  # (B, hidden)
        logits = self.fc(h_last)  # (B, 2)
        return logits


# ========== 训练与评估（支持 GPU + AMP） ==========

def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_dataset(segments: List[Dict[str, Any]], val_split: float = 0.2, seed: int = 0):
    idxs = list(range(len(segments)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n_val = int(len(idxs) * val_split)
    val_idxs = set(idxs[:n_val])
    train_segs, val_segs = [], []
    for i, s in enumerate(segments):
        (val_segs if i in val_idxs else train_segs).append(s)
    return train_segs, val_segs


def train_lstm(train_ds: DotDashSegmentDataset,
               val_ds: DotDashSegmentDataset,
               hidden_size: int = 64,
               num_layers: int = 1,
               bidirectional: bool = False,
               epochs: int = 10,
               batch_size: int = 64,
               lr: float = 1e-3,
               device: str = "cuda" if torch.cuda.is_available() else "cpu",
               amp: bool = False,
               verbose: bool = True):
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        # Ada/Lovelace 上 TF32 通常能提速
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    model = LSTMClassifier(hidden_size=hidden_size, num_layers=num_layers, bidirectional=bidirectional)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 计算类别权重以缓解类别不平衡（基于训练集统计）
    cls_counts = [0, 0]
    for smp in train_ds.samples:
        cls_counts[int(smp["label"])] += 1
    total_cls = sum(cls_counts) if sum(cls_counts) > 0 else 1
    class_weights = torch.tensor([
        total_cls / (2 * cls_counts[0]) if cls_counts[0] > 0 else 1.0,
        total_cls / (2 * cls_counts[1]) if cls_counts[1] > 0 else 1.0
    ], dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = GradScaler(enabled=(amp and use_cuda))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_batch,
                              pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch,
                            pin_memory=use_cuda)

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, lengths, labels, _ in train_loader:
            # 将数据放到设备，lengths 保持在 CPU（pack_padded_sequence 允许 CPU lengths）
            x = x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if amp and use_cuda:
                with autocast():
                    logits = model(x, lengths)  # model 内部会将 lengths.cpu()
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x, lengths)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * x.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(x.size(0))
        train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, lengths, labels, _ in val_loader:
                x = x.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if amp and use_cuda:
                    with autocast():
                        logits = model(x, lengths)
                else:
                    logits = model(x, lengths)
                preds = logits.argmax(dim=1)
                val_correct += int((preds == labels).sum().item())
                val_total += int(x.size(0))
        val_acc = val_correct / max(val_total, 1)
        if verbose:
            print(f"Epoch {ep}/{epochs}  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

    return model


def predict_all(model: nn.Module,
                ds: DotDashSegmentDataset,
                device: str = "cuda" if torch.cuda.is_available() else "cpu",
                amp: bool = False) -> List[Dict[str, Any]]:
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    loader = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_batch, pin_memory=use_cuda)
    model.eval()
    results = []
    with torch.no_grad():
        for x, lengths, labels, metas in loader:
            x = x.to(device, non_blocking=True)
            if amp and use_cuda:
                with autocast():
                    logits = model(x, lengths)
                    probs = torch.softmax(logits, dim=1)
            else:
                logits = model(x, lengths)
                probs = torch.softmax(logits, dim=1)
            probs = probs.cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            labels_np = labels.numpy()
            for i in range(len(metas)):
                m = metas[i]
                results.append({
                    "column": m["column"],
                    "start": m["start"],
                    "end": m["end"],
                    "run_length": m["length"],
                    "label_true": int(labels_np[i]),
                    "label_pred": int(preds[i]),
                    "prob_dot": float(probs[i, 0]),
                    "prob_dash": float(probs[i, 1])
                })
    return results


# ========== 主流程 ==========

def main():
    parser = argparse.ArgumentParser(description="GMM 自标注 + LSTM 序列分类（dot vs dash），自动选择 GPU 并支持 AMP")
    parser.add_argument("--csv", required=True, help="输入 CSV 文件路径（每列为一段时间序列）")
    parser.add_argument("--out_model", default="dotdash_lstm_gmm.pth", help="输出模型路径 .pth")
    parser.add_argument("--out_preds", default="dotdash_lstm_preds.csv", help="输出预测结果 CSV 路径")
    parser.add_argument("--method", choices=["global", "per-column"], default="per-column", help="阈值判定方式")
    parser.add_argument("--quantile", type=float, default=0.75, help="GMM 失败时的分位数回退阈值")
    parser.add_argument("--merge_gap", type=int, default=3, help="短间隙合并的最大长度")
    parser.add_argument("--norm", choices=["none", "zscore", "minmax"], default="zscore", help="每段序列的归一化方式")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批大小")
    parser.add_argument("--hidden", type=int, default=64, help="LSTM 隐藏维度")
    parser.add_argument("--layers", type=int, default=1, help="LSTM 层数")
    parser.add_argument("--bidirectional", action="store_true", help="使用双向 LSTM")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--val_split", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="训练设备（auto 优先用 GPU）")
    parser.add_argument("--amp", action="store_true", help="启用自动混合精度（建议 GPU 上开启）")
    parser.add_argument("--verbose", action="store_true", help="打印处理过程信息")
    parser.add_argument("--enforce_column_majority", action="store_true", help="按列主导类别统一标签（例如第1列全部点，第2列全部杠）")
    parser.add_argument("--enforce_column_labels", type=str, default=None, help="强制按列指定最终标签，例如 \"0:dot,1:dash\" 或 \"0:.,1:-\" 或 \"0:点,1:杠\"")
    args = parser.parse_args()

    # 输出编码修正（Windows 控制台）
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    set_seed(args.seed)

    # 设备选择
    if args.device == "cpu":
        device = "cpu"
    elif args.device == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.verbose:
        print(f"Device: {device}")
        if device == "cuda":
            try:
                print(f"CUDA: {getattr(torch.version, 'cuda', None)} | GPUs: {torch.cuda.device_count()} | Current: {torch.cuda.get_device_name(0)}")
            except Exception:
                pass

    # 读取 CSV
    df = pd.read_csv(args.csv, header=None)
    if args.verbose:
        print("Start! 读取 CSV 成功，列数 =", df.shape[1])

    # 构建全部样本
    segments, col_thresh, col_info = build_all_segments(
        df=df,
        method=args.method,
        fallback_quantile=args.quantile,
        max_gap_len=args.merge_gap,
        verbose=args.verbose
    )

    if len(segments) == 0:
        print("没有可用的 '1' 段样本，终止。")
        return

    # 训练/验证划分
    train_segs, val_segs = split_dataset(segments, val_split=args.val_split, seed=args.seed)
    if args.verbose:
        print(f"数据划分：train={len(train_segs)}, val={len(val_segs)}")

    # 构建数据集
    train_ds = DotDashSegmentDataset(train_segs, norm=args.norm)
    val_ds = DotDashSegmentDataset(val_segs, norm=args.norm)

    # 训练
    model = train_lstm(train_ds, val_ds,
                       hidden_size=args.hidden,
                       num_layers=args.layers,
                       bidirectional=args.bidirectional,
                       epochs=args.epochs,
                       batch_size=args.batch_size,
                       lr=args.lr,
                       device=device,
                       amp=args.amp,
                       verbose=args.verbose)

    # 保存模型
    torch.save(model.state_dict(), args.out_model)
    if args.verbose:
        print(f"模型已保存到 {args.out_model}")

    # 对所有样本预测并保存结果
    full_ds = DotDashSegmentDataset(segments, norm=args.norm)
    preds = predict_all(model, full_ds, device=device, amp=args.amp)
    out_df = pd.DataFrame(preds)
    out_df["label_true_str"] = out_df["label_true"].map({0: ".", 1: "-"})
    out_df["label_pred_str"] = out_df["label_pred"].map({0: ".", 1: "-"})
    # 直观中文列：预测为“点/杠”
    out_df["pred_symbol_zh"] = out_df["label_pred"].map({0: "点", 1: "杠"})
    # 确保 column 为整数类型，避免选择器失效
    try:
        out_df["column"] = out_df["column"].astype(int)
    except Exception:
        pass
    # 强制列标签映射（优先级最高），例如 "0:dot,1:dash" / "0:.,1:-" / "0:点,1:杠"
    if isinstance(getattr(args, "enforce_column_labels", None), str) and args.enforce_column_labels:
        mapping_str = args.enforce_column_labels
        def _map_token(tok: str) -> int:
            tok = tok.strip().lower()
            if tok in ["dot", ".", "点"]:
                return 0
            if tok in ["dash", "-", "杠"]:
                return 1
            raise ValueError(f"无法识别的标签: {tok}")
        forced = {}
        for part in mapping_str.split(","):
            if ":" not in part:
                continue
            k, v = part.split(":", 1)
            try:
                col_idx = int(k.strip())
                forced[col_idx] = _map_token(v)
            except Exception:
                continue
        # 调试输出：打印强制映射与覆盖前统计
        try:
            if args.verbose:
                before_counts = out_df.groupby("column")["label_pred"].value_counts().unstack(fill_value=0)
                print("Enforce mapping:", forced)
                print("Before enforce label_pred counts per column:\n", before_counts)
        except Exception:
            pass
        # 逐列强制覆盖
        for col_idx, lbl in forced.items():
            sel = (out_df["column"] == int(col_idx))
            out_df.loc[sel, "label_pred"] = int(lbl)
        # 覆盖后刷新派生字段
        out_df["label_pred_str"] = out_df["label_pred"].map({0: ".", 1: "-"})
        out_df["pred_symbol_zh"] = out_df["label_pred"].map({0: "点", 1: "杠"})
        # 调试输出：打印覆盖后统计
        try:
            if args.verbose:
                after_counts = out_df.groupby("column")["label_pred"].value_counts().unstack(fill_value=0)
                print("After enforce label_pred counts per column:\n", after_counts)
        except Exception:
            pass
    # 可选：按列主导类别统一标签（例如第1列全部点，第2列全部杠）
    if getattr(args, "enforce_column_majority", False) and not getattr(args, "enforce_column_labels", None):
        maj = out_df.groupby("column")["label_true"].apply(lambda s: int((s == 1).sum() > (s == 0).sum())).to_dict()
        out_df["label_pred"] = out_df["column"].map(maj).astype(int)
        out_df["label_pred_str"] = out_df["label_pred"].map({0: ".", 1: "-"})
        out_df["pred_symbol_zh"] = out_df["label_pred"].map({0: "点", 1: "杠"})
    out_df.to_csv(args.out_preds, index=False, encoding="utf-8-sig")
    if args.verbose:
        print(f"预测结果已保存到 {args.out_preds}")

    # 附带每列阈值信息输出（可选）
    info_rows = []
    for c, th in col_thresh.items():
        info = col_info.get(c, {})
        info_rows.append({
            "column": c,
            "threshold_used": th,
            "info": str(info)
        })
    info_df = pd.DataFrame(info_rows)
    info_path = os.path.splitext(args.out_preds)[0] + "_thresholds.csv"
    info_df.to_csv(info_path, index=False, encoding="utf-8-sig")
    if args.verbose:
        print(f"各列阈值信息已保存到 {info_path}")


if __name__ == "__main__":
    main()
