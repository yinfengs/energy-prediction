import os
import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

CONFIG = {

    "batch_size": 64,
    "epochs": 50,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "early_stop_patience": 8,
    "early_stop_min_delta": 1e-5,


    "K": 50,
    "lambda_ord": 1.0,


    "branch_out_dim": 64,
    "fusion_hidden_dim": 128,
    "dropout": 0.30,

}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ZScoreScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.mean_ = np.nanmean(x, axis=0, keepdims=True)
        self.std_ = np.nanstd(x, axis=0, keepdims=True)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        return (x - self.mean_) / self.std_

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        return x * self.std_ + self.mean_


class DMTRNDataset(Dataset):
    def __init__(self, imu, phys, aux, y, soft_y):
        self.imu = torch.tensor(imu, dtype=torch.float32)
        self.phys = torch.tensor(phys, dtype=torch.float32)
        self.aux = torch.tensor(aux, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.soft_y = torch.tensor(soft_y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.imu[idx], self.phys[idx], self.aux[idx], self.y[idx], self.soft_y[idx]

def detect_feature_groups(df):
    feature_cols = [c for c in df.columns if c not in ["t", "EEM"]]

    emg_cols = [c for c in feature_cols if "EMG" in c.upper()]
    hr_cols = [
        c for c in feature_cols
        if c.upper() in ["HR", "RR"] or "HR" in c.upper() or "RR" in c.upper()
    ]

    imu1_cols, imu2_cols = [], []
    for c in feature_cols:
        cu = c.upper()
        if c in emg_cols or c in hr_cols:
            continue
        if "IMU1" in cu or cu.endswith("_X") or cu.endswith("_IMU1"):
            imu1_cols.append(c)
        elif "IMU2" in cu or cu.endswith("_Y") or cu.endswith("_IMU2"):
            imu2_cols.append(c)

    imu_cols = [c for c in feature_cols if c not in emg_cols and c not in hr_cols]

    if len(imu1_cols) == 0 and len(imu2_cols) == 0 and len(imu_cols) > 0:
        half = len(imu_cols) // 2
        imu1_cols = imu_cols[:half]
        imu2_cols = imu_cols[half:]

    groups = {
        "emg": [feature_cols.index(c) for c in emg_cols],
        "hr": [feature_cols.index(c) for c in hr_cols],
        "imu": [feature_cols.index(c) for c in imu_cols],
        "imu1": [feature_cols.index(c) for c in imu1_cols],
        "imu2": [feature_cols.index(c) for c in imu2_cols],
    }
    return feature_cols, groups


def build_sequences(df, seq_len, stride):
    X_all = df.drop(["t", "EEM"], axis=1).values.astype(np.float32)
    y_all = df["EEM"].values.astype(np.float32).reshape(-1, 1)
    t_all = df["t"].values.astype(np.float32)

    X_seq, y_seq, t_seq = [], [], []
    for i in range(0, len(X_all) - seq_len + 1, stride):
        X_seq.append(X_all[i:i + seq_len])
        y_seq.append(y_all[i + seq_len - 1])
        t_seq.append(t_all[i + seq_len - 1])

    if len(X_seq) == 0:
        raise ValueError(
            f"No sequences were built. Current seq_len={seq_len}. "
            "Please reduce CONFIG['seq_len']."
        )

    return np.stack(X_seq), np.stack(y_seq), np.asarray(t_seq, dtype=np.float32)

def extract_dmtrn_inputs(X, groups):

    imu_idx = groups.get("imu", [])
    emg_idx = groups.get("emg", [])
    hr_idx = groups.get("hr", [])

    if len(imu_idx) == 0:
        raise ValueError("No IMU channels detected. DMTRN needs a motion branch.")

    X_imu = X[:, :, imu_idx]


    if len(emg_idx) > 0:
        X_phys = X[:, :, emg_idx]
    elif len(hr_idx) > 0:
        warnings.warn("No EMG channels detected. Use HR/RR channels as physiological branch.")
        X_phys = X[:, :, hr_idx]
    else:
        warnings.warn("No EMG or HR/RR detected. Use a zero physiological branch.")
        X_phys = np.zeros((X.shape[0], X.shape[1], 1), dtype=np.float32)


    if len(hr_idx) > 0:
        hr_seq = X[:, :, hr_idx]
        aux_mean = np.mean(hr_seq, axis=1)
        aux_std = np.std(hr_seq, axis=1)
        aux_min = np.min(hr_seq, axis=1)
        aux_max = np.max(hr_seq, axis=1)
        X_aux = np.concatenate([aux_mean, aux_std, aux_min, aux_max], axis=1)
    else:
        X_aux = np.zeros((X.shape[0], 1), dtype=np.float32)

    return X_imu.astype(np.float32), X_phys.astype(np.float32), X_aux.astype(np.float32)


def make_soft_labels(y_scaled, y_min, y_max, K):
    y = np.asarray(y_scaled, dtype=np.float32).reshape(-1)
    denom = float(y_max - y_min + 1e-8)

    ranks = np.floor((K - 1) * (y - y_min) / denom).astype(int)
    ranks = np.clip(ranks, 0, K - 1)

    grid = np.arange(K, dtype=np.float32).reshape(1, -1)
    r = ranks.reshape(-1, 1).astype(np.float32)
    dist = np.abs(r - grid)

    soft = np.exp(-dist)
    soft = soft / (np.sum(soft, axis=1, keepdims=True) + 1e-8)
    return soft.astype(np.float32)

class ConvBranch(nn.Module):
    def __init__(self, in_channels, kernel_size, out_dim=64, dropout=0.30):
        super().__init__()
        pad = kernel_size // 2

        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(32, 32, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True),

            nn.Conv1d(32, 64, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(64, 64, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: [B, T, C]
        x = x.transpose(1, 2)  # [B, C, T]
        z = self.net(x)
        return self.fc(z)


class MultiBranchCNN(nn.Module):
    def __init__(self, in_channels, kernels, branch_out_dim=64, dropout=0.30):
        super().__init__()
        self.branches = nn.ModuleList([
            ConvBranch(in_channels, k, branch_out_dim, dropout)
            for k in kernels
        ])
        self.fuse = nn.Sequential(
            nn.Linear(branch_out_dim * len(kernels), branch_out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        feats = [branch(x) for branch in self.branches]
        z = torch.cat(feats, dim=1)
        return self.fuse(z)


class DMTRN(nn.Module):
    def __init__(self, imu_dim, phys_dim, aux_dim, K=50,
                 branch_out_dim=64, fusion_hidden_dim=128, dropout=0.30):
        super().__init__()

        self.motion_extractor = MultiBranchCNN(
            in_channels=imu_dim,
            kernels=[3, 5, 7],
            branch_out_dim=branch_out_dim,
            dropout=dropout,
        )
        self.phys_extractor = MultiBranchCNN(
            in_channels=phys_dim,
            kernels=[5, 7, 9],
            branch_out_dim=branch_out_dim,
            dropout=dropout,
        )

        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.feature_fusion = nn.Sequential(
            nn.Linear(branch_out_dim * 2 + 32, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Stage 1: ordinal distribution
        self.stage1 = nn.Linear(fusion_hidden_dim, K)

        # Stage 2: continuous regression from stage-1 output distribution/logits
        self.stage2 = nn.Sequential(
            nn.ReLU(),
            nn.Linear(K, 1),
        )

    def forward(self, x_imu, x_phys, x_aux):
        f_motion = self.motion_extractor(x_imu)
        f_phys = self.phys_extractor(x_phys)
        f_aux = self.aux_mlp(x_aux)

        feat = torch.cat([f_motion, f_phys, f_aux], dim=1)
        feat = self.feature_fusion(feat)

        logits = self.stage1(feat)
        y_hat = self.stage2(logits)
        return logits, y_hat

def dmtrn_loss(logits, y_hat, y, soft_y):
    log_probs = F.log_softmax(logits, dim=1)
    loss_ord = F.kl_div(log_probs, soft_y, reduction="batchmean")
    loss_reg = F.l1_loss(y_hat, y)
    return CONFIG["lambda_ord"] * loss_ord + loss_reg, loss_ord, loss_reg


def train_model(model, train_loader, val_loader, model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=CONFIG["device"]))
            print(f"Loaded model: {model_path}")
            return model
        except Exception as exc:
            print(f"Existing model cannot be loaded. Retraining. Reason: {exc}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )

    best_state = None
    best_val = float("inf")
    bad_count = 0

    for epoch in range(CONFIG["epochs"]):
        model.train()
        train_total = 0.0

        for imu, phys, aux, y, soft_y in train_loader:
            imu = imu.to(CONFIG["device"])
            phys = phys.to(CONFIG["device"])
            aux = aux.to(CONFIG["device"])
            y = y.to(CONFIG["device"])
            soft_y = soft_y.to(CONFIG["device"])

            optimizer.zero_grad()
            logits, y_hat = model(imu, phys, aux)
            loss, loss_ord, loss_reg = dmtrn_loss(logits, y_hat, y, soft_y)

            if torch.isnan(loss) or torch.isinf(loss):
                raise ValueError("Loss is NaN or Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_total += loss.item() * imu.size(0)

        train_loss = train_total / len(train_loader.dataset)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for imu, phys, aux, y, soft_y in val_loader:
                imu = imu.to(CONFIG["device"])
                phys = phys.to(CONFIG["device"])
                aux = aux.to(CONFIG["device"])
                y = y.to(CONFIG["device"])
                soft_y = soft_y.to(CONFIG["device"])

                logits, y_hat = model(imu, phys, aux)
                loss, _, _ = dmtrn_loss(logits, y_hat, y, soft_y)
                val_total += loss.item() * imu.size(0)

        val_loss = val_total / len(val_loader.dataset)
        print(f"Epoch {epoch+1:03d}/{CONFIG['epochs']} | train={train_loss:.6f} | val={val_loss:.6f}")

        if val_loss < best_val - CONFIG["early_stop_min_delta"]:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_count = 0
        else:
            bad_count += 1
            if bad_count >= CONFIG["early_stop_patience"]:
                print(f"Early stopping at epoch {epoch+1}. Best val={best_val:.6f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), model_path)
    print(f"Saved model: {model_path}")
    return model


def predict(model, imu, phys, aux, scaler_y):
    model.eval()

    preds = []
    batch_size = CONFIG["batch_size"]

    with torch.no_grad():
        for i in range(0, len(imu), batch_size):
            imu_b = torch.tensor(imu[i:i+batch_size], dtype=torch.float32, device=CONFIG["device"])
            phys_b = torch.tensor(phys[i:i+batch_size], dtype=torch.float32, device=CONFIG["device"])
            aux_b = torch.tensor(aux[i:i+batch_size], dtype=torch.float32, device=CONFIG["device"])

            _, y_hat = model(imu_b, phys_b, aux_b)
            preds.append(y_hat.cpu().numpy())

    y_scaled = np.concatenate(preds, axis=0)
    y = scaler_y.inverse_transform(y_scaled).reshape(-1)
    return y

