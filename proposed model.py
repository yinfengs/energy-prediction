import os
import math
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CONFIG = {

    "seq_len": 15,
    "stride": 1,
    "batch_size": 32,
    "epochs": 30,
    "lr": 1e-4,
    "hidden_dim": 64,
    "seed": 42,



    "mo_population_size": 18,
    "mo_iterations": 15,
    "mo_weights": (0.70, 0.30),
    "gate_bias_bound": 2.0,
    "temperature_bounds": (0.35, 3.0),


    "smooth_predictions": True,
    "smooth_window": 31,

    "smooth_uncertainty": False,
    "uncertainty_smooth_window": 7,

    "plot_time_max": None,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SimpleMinMaxScaler:
    def __init__(self):
        self.data_min_ = None
        self.data_max_ = None
        self.scale_ = None

    def fit(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.data_min_ = np.min(x, axis=0, keepdims=True)
        self.data_max_ = np.max(x, axis=0, keepdims=True)
        self.scale_ = self.data_max_ - self.data_min_
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        return (x - self.data_min_) / self.scale_

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

    def inverse_transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        return x * self.scale_ + self.data_min_

    def output_scale_value(self):
        return float(np.asarray(self.scale_).reshape(-1)[0])


class SequenceDataset(Dataset):
    def __init__(self, X, M, y):
        self.X = X
        self.M = M
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.M[idx], self.y[idx]


def detect_feature_groups(merged_df):
    feature_cols = [c for c in merged_df.columns if c not in ["t", "EEM"]]
    upper_cols = [c.upper() for c in feature_cols]

    emg_cols = [c for c in feature_cols if "EMG" in c.upper()]
    hr_cols = [c for c in feature_cols if c.upper() in ["HR", "RR"] or "HR" in c.upper() or "RR" in c.upper()]

    imu1_cols = []
    imu2_cols = []
    for c in feature_cols:
        cu = c.upper()
        if c in emg_cols or c in hr_cols:
            continue
        if "IMU1" in cu or cu.endswith("_X") or cu.endswith("_IMU1"):
            imu1_cols.append(c)
        elif "IMU2" in cu or cu.endswith("_Y") or cu.endswith("_IMU2"):
            imu2_cols.append(c)

    # 如果列名无法识别 IMU1 / IMU2，就把全部 IMU 特征平均拆成两个组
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

def build_sequences(merged_df, seq_len=15, stride=1):
    X_all = merged_df.drop(["t", "EEM"], axis=1).values.astype(np.float32)
    y_all = merged_df["EEM"].values.astype(np.float32).reshape(-1, 1)
    t_all = merged_df["t"].values.astype(np.float32)

    X_seq, y_seq, t_seq = [], [], []
    for i in range(0, len(X_all) - seq_len + 1, stride):
        X_seq.append(X_all[i:i + seq_len])
        y_seq.append(y_all[i + seq_len - 1])
        t_seq.append(t_all[i + seq_len - 1])

    return np.stack(X_seq), np.stack(y_seq), np.asarray(t_seq, dtype=np.float32)

class BaselineCNNLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden_dim, num_layers=2, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m):
        x_obs = x * m
        x_cat = torch.cat([x_obs, m], dim=-1)
        z = x_cat.transpose(1, 2)
        z = self.dropout(self.relu(self.conv1(z)))
        z = self.dropout(self.relu(self.conv2(z)))
        z = z.transpose(1, 2)
        _, (h_n, _) = self.lstm(z)
        return self.fc(h_n[-1])


class BaselineBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.bilstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=2,
                              batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m):
        x_obs = x * m
        x_cat = torch.cat([x_obs, m], dim=-1)
        _, (h_n, _) = self.bilstm(x_cat)
        h = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        h = self.dropout(h)
        return self.fc(h)


class BaselineTCN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m):
        x_obs = x * m
        x_cat = torch.cat([x_obs, m], dim=-1)
        z = x_cat.transpose(1, 2)
        z = self.dropout(self.relu(self.conv1(z)))
        z = self.dropout(self.relu(self.conv2(z)))
        z = self.dropout(self.relu(self.conv3(z)))
        z = torch.mean(z, dim=2)
        return self.fc(z)



def heteroscedastic_nll(mu, logvar, y):
    logvar = torch.clamp(logvar, min=-8.0, max=5.0)
    return 0.5 * torch.mean(torch.exp(-logvar) * (y - mu).pow(2) + logvar)


def entropy_regularization(alpha):
    entropy = -torch.sum(alpha * torch.log(alpha + 1e-8), dim=1).mean()

    return -entropy


def diversity_regularization(mu_stack):

    return -torch.mean(torch.var(mu_stack.squeeze(-1), dim=1))


def train_model(model, train_loader, model_path, config, model_name):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=config["device"]))
            print(f"Loaded {model_name}: {model_path}")
            return model
        except RuntimeError:
            print(f"Existing model incompatible, retraining {model_name}: {model_path}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    mse_loss = nn.MSELoss()
    is_moe = isinstance(model, ProposedMoE)

    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0

        for batch_X, batch_M, batch_y in train_loader:
            batch_X = batch_X.to(config["device"])
            batch_M = batch_M.to(config["device"])
            batch_y = batch_y.to(config["device"])

            optimizer.zero_grad()
            if is_moe:
                mu, logvar, aux = model(batch_X, batch_M, temperature=config["moe_temperature"], return_aux=True)
                loss = heteroscedastic_nll(mu, logvar, batch_y)
                loss = loss + config["entropy_reg_weight"] * entropy_regularization(aux["alpha"])
                loss = loss + config["diversity_reg_weight"] * diversity_regularization(aux["mu_stack"])
            else:
                pred = model(batch_X, batch_M)
                loss = mse_loss(pred, batch_y)

            if torch.isnan(loss) or torch.isinf(loss):
                raise ValueError(f"{model_name} loss 出现 NaN 或 Inf")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * batch_X.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"{model_name} | Epoch {epoch + 1}/{config['epochs']} | loss={epoch_loss:.6f}")

    torch.save(model.state_dict(), model_path)
    print(f"Saved {model_name}: {model_path}")
    return model


def predict_model(model, X_np, M_np, scaler_y, config, gate_bias=None, temperature=1.0, return_aux=False):
    model.eval()
    X_tensor = torch.tensor(X_np, dtype=torch.float32, device=config["device"])
    M_tensor = torch.tensor(M_np, dtype=torch.float32, device=config["device"])

    with torch.no_grad():
        if isinstance(model, ProposedMoE):
            mu_scaled, logvar_scaled, aux = model(
                X_tensor, M_tensor, gate_bias=gate_bias, temperature=temperature, return_aux=True
            )
            mu_scaled_np = mu_scaled.cpu().numpy()
            logvar_scaled_np = logvar_scaled.cpu().numpy()
            pred = scaler_y.inverse_transform(mu_scaled_np).reshape(-1)
            y_scale = scaler_y.output_scale_value()
            uncertainty = np.sqrt(np.exp(logvar_scaled_np).reshape(-1)) * y_scale
            alpha = aux["alpha"].cpu().numpy()
            if return_aux:
                return pred, uncertainty, alpha
            return pred
        else:
            pred_scaled = model(X_tensor, M_tensor).cpu().numpy()
            pred = scaler_y.inverse_transform(pred_scaled).reshape(-1)
            if return_aux:
                return pred, None, None
            return pred

