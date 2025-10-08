#!/usr/bin/env python3
"""
Simple, self-contained PyTorch LSTM training script for local time-series data.

Features:
- Reads a local CSV file with one numeric column (header `value`) or a .npy array
- Builds sliding-window sequences of length `--seq-len`
- Allows you to specify `--dataset-size` to use only first N sequences (local adjustment)
- Supports regression (predict next value) and binary classification (thresholded)
- Training / validation split, checkpoint saving, and basic logging

Usage examples:
python lstm_timeseries_train.py --data-path data.csv --seq-len 20 --dataset-size 10000 --epochs 20

CSV format example (header+rows):
value
0.12
0.13
0.11
...

If you already have a numpy array of shape (T,), save with:
np.save('data.npy', arr)

Requires: torch, numpy, pandas
pip install torch numpy pandas

"""

import argparse
import os
import math
import random
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split


class SlidingWindowDataset(Dataset):
    """Create sliding-window sequences from a 1D numeric series.

    Each sample is (seq_tensor, target_tensor) where seq_tensor has shape (seq_len, 1)
    and target_tensor has shape (1,) for regression.

    You can limit the dataset size with `max_sequences` to simulate smaller/larger datasets.
    """

    def __init__(self, series: np.ndarray, seq_len: int = 20, max_sequences: int = None, task: str = 'regression', threshold: float = 0.0):
        assert series.ndim == 1, "series must be 1D"
        self.seq_len = seq_len
        self.task = task
        self.threshold = threshold

        total_seqs = len(series) - seq_len
        if total_seqs <= 0:
            raise ValueError(f"Series too short for seq_len={seq_len}. Need at least seq_len+1 points.")

        self.indices = list(range(total_seqs))
        if max_sequences is not None:
            self.indices = self.indices[:max_sequences]

        # Convert to float32 once
        self.series = series.astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        seq = self.series[i:i + self.seq_len]
        target = self.series[i + self.seq_len]
        seq = torch.from_numpy(seq).unsqueeze(-1)  # (seq_len, 1)
        target = torch.tensor([target], dtype=torch.float32)
        if self.task == 'classification':
            label = (target.item() > self.threshold)
            target = torch.tensor([1.0]) if label else torch.tensor([0.0])
        return seq, target


class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.1, bidirectional=False, task='regression'):
        super().__init__()
        self.task = task
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        if self.task == 'classification':
            # for binary classification, output logits
            pass

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, (hn, cn) = self.lstm(x)
        # take last timestep's output
        last = out[:, -1, :]  # (batch, hidden_size * num_directions)
        out = self.fc(last)
        if self.task == 'classification':
            return out.squeeze(1)  # logits
        else:
            return out.squeeze(1)  # regression value


def load_series(path: str) -> np.ndarray:
    """Load a 1D series from CSV (header 'value') or .npy file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        arr = np.load(path)
    else:
        df = pd.read_csv(path)
        if 'value' not in df.columns:
            # try first column
            arr = df.iloc[:, 0].values
        else:
            arr = df['value'].values
    arr = np.asarray(arr).squeeze()
    return arr


def train_one_epoch(model, loader, opt, loss_fn, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        out = model(x)
        if isinstance(loss_fn, nn.BCEWithLogitsLoss):
            loss = loss_fn(out, y)
        else:
            loss = loss_fn(out, y.squeeze(1))
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            if isinstance(loss_fn, nn.BCEWithLogitsLoss):
                loss = loss_fn(out, y)
            else:
                loss = loss_fn(out, y.squeeze(1))
            total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


def make_dataloaders(series: np.ndarray, seq_len: int, dataset_size: int, batch_size: int, val_split: float, task: str, threshold: float):
    dataset = SlidingWindowDataset(series, seq_len=seq_len, max_sequences=dataset_size if dataset_size > 0 else None, task=task, threshold=threshold)
    total = len(dataset)
    val_count = int(math.ceil(total * val_split))
    train_count = total - val_count
    if train_count <= 0:
        raise ValueError("Not enough sequences for training after split. Reduce val_split or increase dataset_size/series length.")
    train_ds, val_ds = random_split(dataset, [train_count, val_count])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-path', required=True, help='Path to CSV (with header `value`) or .npy file containing 1D series')
    p.add_argument('--seq-len', type=int, default=20)
    p.add_argument('--dataset-size', type=int, default=0, help='Maximum number of sliding-window sequences to use (0 => use all)')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hidden-size', type=int, default=64)
    p.add_argument('--num-layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--bidirectional', action='store_true')
    p.add_argument('--val-split', type=float, default=0.1)
    p.add_argument('--task', choices=['regression', 'classification'], default='regression')
    p.add_argument('--threshold', type=float, default=0.0, help='Threshold for binary classification (applied to next-step value)')
    p.add_argument('--save-dir', default='checkpoints')
    p.add_argument('--device', default='cpu')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    print(f"Using device: {device}")

    series = load_series(args.data_path)
    print(f"Loaded series with {len(series)} timesteps")

    train_loader, val_loader = make_dataloaders(series, args.seq_len, args.dataset_size, args.batch_size, args.val_split, args.task, args.threshold)
    print(f"Train sequences: {len(train_loader.dataset)}, Val sequences: {len(val_loader.dataset)}")

    model = LSTMModel(input_size=1, hidden_size=args.hidden_size, num_layers=args.num_layers, dropout=args.dropout, bidirectional=args.bidirectional, task=args.task).to(device)

    if args.task == 'classification':
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = nn.MSELoss()

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val = float('inf')

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, opt, loss_fn, device)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch}/{args.epochs}  Train loss: {train_loss:.6f}  Val loss: {val_loss:.6f}")
        # Save best
        if val_loss < best_val:
            best_val = val_loss
            ckpt_path = os.path.join(args.save_dir, f"best_epoch{epoch:03d}_val{val_loss:.6f}.pt")
            torch.save({'model_state': model.state_dict(), 'args': vars(args)}, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    print("Training finished.")


if __name__ == '__main__':
    main()
