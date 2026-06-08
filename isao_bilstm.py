import os
import json
import copy
import math
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CONFIG = {
    "resample_rule": "200ms",
    "stride": 1,

    "run_isao": True,
    "window_seconds_bounds": [5.0, 10.0],
    "hidden_bounds": [32, 100],
    "lr_bounds": [1e-4, 1e-4],
    "isa_population_size": 10,
    "isa_max_iter": 20,
    "isa_threshold_window": 7,

    "fitness_epochs": 4,
    "fitness_batch_size": 32,

    "final_epochs": 30,
    "batch_size": 32,
    "dropout": 0.30,
    "fc_hidden": 64,
    "early_stop_patience": 20,
    "early_stop_min_delta": 1e-5,
    "weight_decay": 1e-5,

    "fixed_window_seconds": 42.0,
    "fixed_hidden_dim": 64,
    "fixed_lr": 5e-4,

}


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


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]




def parse_resample_seconds(rule: str) -> float:
    rule = str(rule).strip().lower()
    if rule.endswith("ms"):
        return float(rule.replace("ms", "")) / 1000.0
    if rule.endswith("s"):
        return float(rule.replace("s", ""))
    # fallback
    return 0.2


def seconds_to_seq_len(seconds: float) -> int:
    dt = parse_resample_seconds(CONFIG["resample_rule"])
    return max(2, int(round(float(seconds) / dt)))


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


def build_sequences_from_arrays(X_all, y_all, t_all, seq_len, stride=1):
    X_seq, y_seq, t_seq = [], [], []
    n = len(X_all)
    for i in range(0, n - seq_len + 1, stride):
        X_seq.append(X_all[i:i + seq_len])
        # The paper outputs average EE within each input window.
        y_seq.append(np.mean(y_all[i:i + seq_len], axis=0))
        t_seq.append(t_all[i + seq_len - 1])

    if len(X_seq) == 0:
        raise ValueError(f"No sequences built with seq_len={seq_len}.")
    return np.stack(X_seq), np.stack(y_seq), np.asarray(t_seq, dtype=np.float32)


def dataframe_to_arrays(df):
    X = df.drop(["t", "EEM"], axis=1).values.astype(np.float32)
    y = df["EEM"].values.astype(np.float32).reshape(-1, 1)
    t = df["t"].values.astype(np.float32)
    return X, y, t


class BiLSTMEE(nn.Module):

    def __init__(self, input_dim, hidden_dim=200, fc_hidden=256, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, 1),
        )

    def forward(self, x):
        out, _ = self.bilstm(x)
        # Use the last time step as sequence representation.
        h_last = out[:, -1, :]
        y = self.fc(h_last)
        return y


def make_model(input_dim, hidden_dim):
    return BiLSTMEE(
        input_dim=input_dim,
        hidden_dim=int(hidden_dim),
        fc_hidden=CONFIG["fc_hidden"],
        dropout=CONFIG["dropout"],
    ).to(CONFIG["device"])


def train_one_model(model, train_loader, val_loader, lr, max_epochs, patience=None, verbose=True):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=CONFIG["weight_decay"],
    )
    loss_fn = nn.MSELoss()

    best_state = None
    best_val = float("inf")
    bad_count = 0
    if patience is None:
        patience = CONFIG["early_stop_patience"]

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(CONFIG["device"])
            yb = yb.to(CONFIG["device"])

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)

            if torch.isnan(loss) or torch.isinf(loss):
                raise ValueError("Loss is NaN or Inf.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(CONFIG["device"])
                yb = yb.to(CONFIG["device"])
                pred = model(xb)
                loss = loss_fn(pred, yb)
                val_loss += loss.item() * xb.size(0)

        val_loss /= len(val_loader.dataset)

        if verbose:
            print(f"Epoch {epoch+1:03d}/{max_epochs} | train={train_loss:.6f} | val={val_loss:.6f}")

        if val_loss < best_val - CONFIG["early_stop_min_delta"]:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_count = 0
        else:
            bad_count += 1
            if bad_count >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1}; best val={best_val:.6f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val


def predict_model(model, X_scaled, scaler_y):
    model.eval()
    preds = []
    batch_size = CONFIG["batch_size"]

    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            xb = torch.tensor(X_scaled[i:i+batch_size], dtype=torch.float32, device=CONFIG["device"])
            out = model(xb).cpu().numpy()
            preds.append(out)

    y_scaled = np.concatenate(preds, axis=0)
    y = scaler_y.inverse_transform(y_scaled).reshape(-1)
    return y

def prepare_data_for_window(train_df, test_df, seq_len):
    X_train_all, y_train_all, t_train_all = dataframe_to_arrays(train_df)
    X_test_all, y_test_all, t_test_all = dataframe_to_arrays(test_df)

    X_train_seq, y_train_seq, t_train_seq = build_sequences_from_arrays(
        X_train_all, y_train_all, t_train_all, seq_len, CONFIG["stride"]
    )
    X_test_seq, y_test_seq, t_test_seq = build_sequences_from_arrays(
        X_test_all, y_test_all, t_test_all, seq_len, CONFIG["stride"]
    )
    return X_train_seq, y_train_seq, t_train_seq, X_test_seq, y_test_seq, t_test_seq


def split_train_val(X_seq, y_seq, seed):
    n = len(X_seq)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_val = max(1, int(0.15 * n))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    return tr_idx, val_idx


def standardize_train_val_test(X_train_seq, y_train_seq, X_test_seq, y_test_seq):
    scaler_X = ZScoreScaler()
    scaler_y = ZScoreScaler()

    X_train_scaled = scaler_X.fit_transform(
        X_train_seq.reshape(-1, X_train_seq.shape[-1])
    ).reshape(X_train_seq.shape)

    X_test_scaled = scaler_X.transform(
        X_test_seq.reshape(-1, X_test_seq.shape[-1])
    ).reshape(X_test_seq.shape)

    y_train_scaled = scaler_y.fit_transform(y_train_seq)
    y_test_scaled = scaler_y.transform(y_test_seq)

    return X_train_scaled, y_train_scaled, X_test_scaled, y_test_scaled, scaler_X, scaler_y


def evaluate_candidate(candidate, train_df, test_df, seed=42, verbose=False):

    window_seconds = float(candidate[0])
    hidden_dim = int(round(candidate[1]))
    lr = float(candidate[2])

    seq_len = seconds_to_seq_len(window_seconds)

    try:
        X_train_seq, y_train_seq, _, X_test_seq, y_test_seq, _ = prepare_data_for_window(
            train_df, test_df, seq_len
        )
    except ValueError:
        return 1e9


    X_train_scaled, y_train_scaled, _, _, _, scaler_y = standardize_train_val_test(
        X_train_seq, y_train_seq, X_test_seq, y_test_seq
    )

    tr_idx, val_idx = split_train_val(X_train_scaled, y_train_scaled, seed)

    train_loader = DataLoader(
        SeqDataset(X_train_scaled[tr_idx], y_train_scaled[tr_idx]),
        batch_size=min(CONFIG["fitness_batch_size"], len(tr_idx)),
        shuffle=True,
    )
    val_loader = DataLoader(
        SeqDataset(X_train_scaled[val_idx], y_train_scaled[val_idx]),
        batch_size=min(CONFIG["fitness_batch_size"], len(val_idx)),
        shuffle=False,
    )

    set_seed(seed)
    model = make_model(input_dim=X_train_scaled.shape[-1], hidden_dim=hidden_dim)

    model, _ = train_one_model(
        model,
        train_loader,
        val_loader,
        lr=lr,
        max_epochs=CONFIG["fitness_epochs"],
        patience=max(3, CONFIG["fitness_epochs"] // 2),
        verbose=False,
    )

    model.eval()
    preds_scaled = []
    y_val_scaled = y_train_scaled[val_idx]

    with torch.no_grad():
        for xb, _ in val_loader:
            xb = xb.to(CONFIG["device"])
            out = model(xb).cpu().numpy()
            preds_scaled.append(out)

    pred_scaled = np.concatenate(preds_scaled, axis=0)
    pred = scaler_y.inverse_transform(pred_scaled).reshape(-1)
    y_val = scaler_y.inverse_transform(y_val_scaled).reshape(-1)
    rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))

    if verbose:
        print(f"Candidate: W={window_seconds:.2f}s, H={hidden_dim}, LR={lr:.6f}, RMSE={rmse:.6f}")

    return rmse


def clamp_candidate(x, lb, ub):
    x = np.asarray(x, dtype=np.float64)
    x = np.maximum(np.minimum(x, ub), lb)
    return x


def improved_snow_ablation_optimizer(train_df, test_df):
    rng = np.random.default_rng(CONFIG["seed"] + 2025)

    N = int(CONFIG["isa_population_size"])
    tmax = int(CONFIG["isa_max_iter"])
    W = int(CONFIG["isa_threshold_window"])

    lb = np.array([
        CONFIG["window_seconds_bounds"][0],
        CONFIG["hidden_bounds"][0],
        CONFIG["lr_bounds"][0],
    ], dtype=np.float64)
    ub = np.array([
        CONFIG["window_seconds_bounds"][1],
        CONFIG["hidden_bounds"][1],
        CONFIG["lr_bounds"][1],
    ], dtype=np.float64)


    max_possible_seconds = (
        min(len(train_df), len(test_df)) - 2
    ) * parse_resample_seconds(CONFIG["resample_rule"])

    if max_possible_seconds < ub[0]:
        ub[0] = max(lb[0], max_possible_seconds)

    if max_possible_seconds < ub[0]:
        raise ValueError(
            "Data are too short for ISAO window optimization. "
            "Please reduce CONFIG['window_seconds_bounds'][0]."
        )

    ub[0] = min(ub[0], max_possible_seconds)

    # Initialization: X = L + r*(U-L)
    pop = lb + rng.random((N, 3)) * (ub - lb)
    fitness = np.zeros(N, dtype=np.float64)

    print("\n===== ISAO initialization =====")
    print("Bounds:")
    print("Window seconds:", [lb[0], ub[0]])
    print("Hidden neurons:", [lb[1], ub[1]])
    print("Learning rate:", [lb[2], ub[2]])

    for i in range(N):
        fitness[i] = evaluate_candidate(
            pop[i], train_df, test_df,
            seed=CONFIG["seed"] + i,
            verbose=False,
        )
        print(f"Init {i+1:02d}/{N}: candidate={pop[i]}, fitness RMSE={fitness[i]:.6f}")

    best_idx = int(np.argmin(fitness))
    best_x = pop[best_idx].copy()
    best_f = float(fitness[best_idx])

    Na = N // 2
    Nb = N - Na
    previous_best = best_f
    improvements = []

    history = []
    history.append({
        "iter": 0,
        "best_rmse": best_f,
        "window_seconds": float(best_x[0]),
        "hidden_dim": int(round(best_x[1])),
        "lr": float(best_x[2]),
        "Na": Na,
        "Nb": Nb,
    })

    print("\n===== ISAO optimization =====")
    for t in range(1, tmax + 1):
        order = rng.permutation(N)
        explore_idx = order[:Na]
        exploit_idx = order[Na:]

        X_mean = np.mean(pop, axis=0)
        elite_count = max(1, min(3, N))
        elite_indices = np.argsort(fitness)[:elite_count]

        new_pop = pop.copy()

        # DDF and temperature from the paper
        DDF = 0.35 + 0.25 * ((math.exp(t / tmax) - 1.0) / (math.e - 1.0))
        T = math.exp(-t / tmax)
        M = DDF * (T - 0.0)

        for idx in explore_idx:
            elite = pop[int(rng.choice(elite_indices))]
            BM = rng.normal(0.0, 1.0, size=3)
            r1 = rng.random()
            step = r1 * (best_x - pop[idx]) + (1.0 - r1) * (X_mean - pop[idx])
            new_x = elite + BM * step
            new_pop[idx] = clamp_candidate(new_x, lb, ub)

        for idx in exploit_idx:
            BM = rng.normal(0.0, 1.0, size=3)
            r2 = rng.uniform(-1.0, 1.0)
            step = r2 * (best_x - pop[idx]) + (1.0 - r2) * (X_mean - pop[idx])
            new_x = M * best_x + BM * step
            new_pop[idx] = clamp_candidate(new_x, lb, ub)

        new_fitness = fitness.copy()
        for i in range(N):
            f = evaluate_candidate(
                new_pop[i], train_df, test_df,
                seed=CONFIG["seed"] + 1000 + t * N + i,
                verbose=False,
            )
            # Greedy replacement
            if f < fitness[i]:
                new_fitness[i] = f
            else:
                new_pop[i] = pop[i]

        pop = new_pop
        fitness = new_fitness

        current_best_idx = int(np.argmin(fitness))
        current_best_f = float(fitness[current_best_idx])
        current_best_x = pop[current_best_idx].copy()

        if current_best_f < best_f:
            best_f = current_best_f
            best_x = current_best_x.copy()

        # Fitness improvement
        delta_f = previous_best - best_f
        improvements.append(delta_f)
        if len(improvements) < W:
            avg_delta = np.mean(improvements)
            std_delta = np.std(improvements)
        else:
            avg_delta = np.mean(improvements[-W:])
            std_delta = np.std(improvements[-W:])

        threshold = avg_delta - 0.3 * std_delta

        # Adaptive dual population mechanism
        if delta_f > threshold:
            Na = min(N, Na + 1)
        else:
            Na = max(0, Na - 1)
        Nb = N - Na

        previous_best = best_f

        info = {
            "iter": t,
            "best_rmse": best_f,
            "window_seconds": float(best_x[0]),
            "hidden_dim": int(round(best_x[1])),
            "lr": float(best_x[2]),
            "Na": int(Na),
            "Nb": int(Nb),
        }
        history.append(info)

        print(
            f"Iter {t:02d}/{tmax} | Best RMSE={best_f:.6f} | "
            f"W={best_x[0]:.2f}s | H={int(round(best_x[1]))} | LR={best_x[2]:.6f} | "
            f"Na={Na}, Nb={Nb}"
        )

    best_params = {
        "window_seconds": float(best_x[0]),
        "seq_len": seconds_to_seq_len(float(best_x[0])),
        "hidden_dim": int(round(best_x[1])),
        "lr": float(best_x[2]),
        "best_fitness_rmse": float(best_f),
    }

    return best_params, pd.DataFrame(history)

