import os
import math
import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CONFIG = {

    "seq_len": 50,              # paper uses 50 inputs
    "stride": 1,
    "resample_rule": "200ms",   # keep your original code's resampling; change if needed

    "batch_size": 512,
    "epochs": 30,
    "lr": 0.028,
    "weight_decay": 0.0,
    "early_stop_patience": 5,
    "early_stop_min_delta": 1e-5,

    "hidden_dim": 2,            # paper initial hidden size
    "n_qubits": 6,              # paper evaluates 6-qubit circuit
    "vqc_depth": 1,             # paper initial depth
    "dropout": 0.0,

    "seed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "out_dir": "reproduce_pdf_eqlstml_four_conditions",

}

class ZScoreScaler:
    """Z-score normalization used in the PDF paper."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.mean_ = np.mean(x, axis=0, keepdims=True)
        self.std_ = np.std(x, axis=0, keepdims=True)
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


class SequenceDataset(Dataset):
    def __init__(self, X, M, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.M = torch.tensor(M, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.M[idx], self.y[idx]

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
            f"No sequences created. Current seq_len={seq_len}. "
            "Please reduce CONFIG['seq_len'] or check data length."
        )

    return np.stack(X_seq), np.stack(y_seq), np.asarray(t_seq, dtype=np.float32)

def simulate_condition(X_clean, groups, condition, rng, partial_ratio=0.5):
    X = X_clean.copy()
    M = np.ones_like(X, dtype=np.float32)

    emg_idx = groups.get("emg", [])
    imu1_idx = groups.get("imu1", [])
    imu2_idx = groups.get("imu2", [])
    imu_idx = groups.get("imu", [])

    if condition == "Full":
        return X, M

    if condition == "EMG-all-missing":
        if len(emg_idx) > 0:
            X[:, :, emg_idx] = 0.0
            M[:, :, emg_idx] = 0.0
        return X, M

    if condition == "EMG-partial-missing":
        if len(emg_idx) == 0:
            warnings.warn("No EMG channels detected; EMG-partial-missing unchanged.")
            return X, M

        n_seq = X.shape[0]
        if CONFIG["partial_emg_temporal_missing"] and n_seq > 1:
            miss_flag = np.zeros(n_seq, dtype=bool)

            total_len = int(round(CONFIG["partial_emg_temporal_missing_ratio"] * n_seq))
            total_len = max(1, min(total_len, n_seq))

            n_segments = int(CONFIG["partial_emg_num_missing_segments"])
            n_segments = max(1, min(n_segments, total_len))

            min_len = int(CONFIG["partial_emg_min_segment_len"])
            min_len = max(1, min(min_len, max(1, total_len // n_segments)))

            seg_lens = np.ones(n_segments, dtype=int) * min_len
            remaining = total_len - int(seg_lens.sum())
            for _ in range(max(0, remaining)):
                seg_lens[int(rng.integers(0, n_segments))] += 1

            anchors = np.linspace(0, max(0, n_seq - 1), n_segments + 2, dtype=int)[1:-1]

            for sid, slen in enumerate(seg_lens):
                center = int(anchors[sid])
                jitter = int(rng.integers(-max(1, n_seq // 12), max(2, n_seq // 12)))
                start = int(np.clip(center + jitter - slen // 2, 0, max(0, n_seq - slen)))
                end = min(n_seq, start + slen)
                miss_flag[start:end] = True

            missing_indices = np.where(miss_flag)[0]
            max_miss_n = max(1, int(round(len(emg_idx) * partial_ratio)))
            max_miss_n = min(max_miss_n, len(emg_idx))

            for i in missing_indices:
                if CONFIG["partial_emg_variable_missing_channels"]:
                    miss_n = int(rng.integers(1, max_miss_n + 1))
                else:
                    miss_n = max_miss_n
                chosen = rng.choice(emg_idx, size=miss_n, replace=False)
                X[i, :, chosen] = 0.0
                M[i, :, chosen] = 0.0

            return X, M

        miss_n = max(1, int(round(len(emg_idx) * partial_ratio)))
        miss_n = min(miss_n, len(emg_idx))
        for i in range(X.shape[0]):
            chosen = rng.choice(emg_idx, size=miss_n, replace=False)
            X[i, :, chosen] = 0.0
            M[i, :, chosen] = 0.0
        return X, M

    if condition == "EMG2+IMU1-missing":
        if len(emg_idx) > 0:
            miss_emg_n = min(2, len(emg_idx))
            miss_emg = rng.choice(emg_idx, size=miss_emg_n, replace=False)
            X[:, :, miss_emg] = 0.0
            M[:, :, miss_emg] = 0.0
        else:
            warnings.warn("No EMG channels detected.")

        candidate_imu_groups = [idx for idx in [imu1_idx, imu2_idx] if len(idx) > 0]
        if len(candidate_imu_groups) > 0:
            # The condition name says IMU1, but if the dataset cannot reliably label IMU1,
            # choose one detected IMU modality group. If imu1 exists, prioritize imu1.
            miss_imu = imu1_idx if len(imu1_idx) > 0 else candidate_imu_groups[0]
        else:
            miss_n = max(1, len(imu_idx) // 2)
            miss_imu = rng.choice(imu_idx, size=miss_n, replace=False) if len(imu_idx) > 0 else []

        if len(miss_imu) > 0:
            X[:, :, miss_imu] = 0.0
            M[:, :, miss_imu] = 0.0
        else:
            warnings.warn("No IMU channels detected.")

        return X, M

    raise ValueError(f"Unknown condition: {condition}")


class ClassicalLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=2, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, m):
        x_obs = x * m
        x_cat = torch.cat([x_obs, m], dim=-1)
        out, _ = self.lstm(x_cat)
        h = self.dropout(out[:, -1, :])
        return self.fc(h)


def make_vqc_torch_layer(n_qubits=6, depth=1):

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):

        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")


        for d in range(depth):
            for i in range(n_qubits):
                qml.RX(weights[d, i, 0], wires=i)
                qml.RY(weights[d, i, 1], wires=i)
                qml.RZ(weights[d, i, 2], wires=i)

            for i in range(n_qubits):
                qml.CRX(weights[d, i, 3], wires=[i, (i + 1) % n_qubits])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (depth, n_qubits, 4)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


class EQLSTMCell(nn.Module):

    def __init__(self, input_dim, hidden_dim=2, n_qubits=6, depth=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        q_dim = input_dim + hidden_dim

        # Separate pre-embedding layers
        self.pre_f = nn.Linear(q_dim, n_qubits)
        self.pre_i = nn.Linear(q_dim, n_qubits)
        self.pre_u = nn.Linear(q_dim, n_qubits)
        self.pre_o = nn.Linear(q_dim, n_qubits)

        # Four VQC blocks
        self.vqc_f = make_vqc_torch_layer(n_qubits, depth)
        self.vqc_i = make_vqc_torch_layer(n_qubits, depth)
        self.vqc_u = make_vqc_torch_layer(n_qubits, depth)
        self.vqc_o = make_vqc_torch_layer(n_qubits, depth)

        # Separate post-embedding layers
        self.post_f = nn.Linear(n_qubits, hidden_dim)
        self.post_i = nn.Linear(n_qubits, hidden_dim)
        self.post_u = nn.Linear(n_qubits, hidden_dim)
        self.post_o = nn.Linear(n_qubits, hidden_dim)

    def forward(self, x_t, h_prev, c_prev):
        q_t = torch.cat([h_prev, x_t], dim=-1)

        # Pre-embedding. tanh keeps angles numerically stable.
        z_f = torch.tanh(self.pre_f(q_t))
        z_i = torch.tanh(self.pre_i(q_t))
        z_u = torch.tanh(self.pre_u(q_t))
        z_o = torch.tanh(self.pre_o(q_t))

        # VQC + post linear, matching equations in the PDF.
        f_t = torch.sigmoid(self.post_f(self.vqc_f(z_f)))
        i_t = torch.sigmoid(self.post_i(self.vqc_i(z_i)))
        u_t = torch.tanh(self.post_u(self.vqc_u(z_u)))
        o_t = torch.sigmoid(self.post_o(self.vqc_o(z_o)))

        c_t = f_t * c_prev + i_t * u_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class EQLSTML(nn.Module):

    def __init__(self, input_dim, hidden_dim=2, n_qubits=6, depth=1, dropout=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = EQLSTMCell(input_dim, hidden_dim, n_qubits, depth)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, m):
        x_obs = x * m
        x_cat = torch.cat([x_obs, m], dim=-1)

        batch_size, seq_len, _ = x_cat.shape
        h = torch.zeros(batch_size, self.hidden_dim, device=x_cat.device)
        c = torch.zeros(batch_size, self.hidden_dim, device=x_cat.device)

        for t in range(seq_len):
            h, c = self.cell(x_cat[:, t, :], h, c)

        h = self.dropout(h)
        return self.fc(h)



def train_model(model, train_loader, val_loader, model_path, model_name):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=CONFIG["device"]))
            print(f"Loaded {model_name}: {model_path}")
            return model
        except Exception as exc:
            print(f"Cannot load existing model. Retraining {model_name}. Reason: {exc}")

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    loss_fn = nn.MSELoss()

    best_state = None
    best_val = float("inf")
    bad_count = 0

    for epoch in range(CONFIG["epochs"]):
        model.train()
        train_loss = 0.0

        for Xb, Mb, yb in train_loader:
            Xb = Xb.to(CONFIG["device"])
            Mb = Mb.to(CONFIG["device"])
            yb = yb.to(CONFIG["device"])

            optimizer.zero_grad()
            pred = model(Xb, Mb)
            loss = loss_fn(pred, yb)

            if torch.isnan(loss) or torch.isinf(loss):
                raise ValueError(f"{model_name}: loss is NaN/Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * Xb.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for Xb, Mb, yb in val_loader:
                Xb = Xb.to(CONFIG["device"])
                Mb = Mb.to(CONFIG["device"])
                yb = yb.to(CONFIG["device"])
                pred = model(Xb, Mb)
                loss = loss_fn(pred, yb)
                val_loss += loss.item() * Xb.size(0)

        val_loss /= len(val_loader.dataset)

        print(f"{model_name} | Epoch {epoch + 1:03d}/{CONFIG['epochs']} | train={train_loss:.6f} | val={val_loss:.6f}")

        if val_loss < best_val - CONFIG["early_stop_min_delta"]:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_count = 0
        else:
            bad_count += 1
            if bad_count >= CONFIG["early_stop_patience"]:
                print(f"{model_name}: early stopping at epoch {epoch + 1}. Best val={best_val:.6f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), model_path)
    print(f"Saved {model_name}: {model_path}")
    return model


def predict(model, X_np, M_np, scaler_y):
    model.eval()
    X_tensor = torch.tensor(X_np, dtype=torch.float32, device=CONFIG["device"])
    M_tensor = torch.tensor(M_np, dtype=torch.float32, device=CONFIG["device"])

    preds = []
    batch_size = max(16, min(CONFIG["batch_size"], len(X_np)))

    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            xb = X_tensor[i:i + batch_size]
            mb = M_tensor[i:i + batch_size]
            out = model(xb, mb).cpu().numpy()
            preds.append(out)

    pred_scaled = np.concatenate(preds, axis=0)
    pred = scaler_y.inverse_transform(pred_scaled).reshape(-1)
    return pred



