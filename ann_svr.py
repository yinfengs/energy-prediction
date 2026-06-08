import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt, find_peaks

from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

CONFIG = {

    "resample_rule": "200ms",
    "segment_seconds": 4.0,
    "overlap": 0.0,


    "ann_hidden_neurons": 5,
    "ann_max_iter": 2000,
    "ann_random_state": 42,

    "svr_kernel": "poly",
    "svr_degree": 2,
    "svr_C": 10.0,
    "svr_epsilon": 0.1,

    "seed": 42,
    "out_dir": "reproduce_houssein_ann_svr_four_conditions_10s_results",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def parse_resample_seconds(rule: str) -> float:
    rule = str(rule).strip().lower()
    if rule.endswith("ms"):
        return float(rule.replace("ms", "")) / 1000.0
    if rule.endswith("s"):
        return float(rule.replace("s", ""))
    return 0.2


def ensure_files_exist(files):
    missing = [fp for fp in files.values() if not os.path.exists(fp)]
    if len(missing) > 0:
        raise FileNotFoundError(
            "Missing files:\n"
            + "\n".join(missing)
            + "\n\nPlease put these files in the same folder as this script, "
              "or modify CONFIG['train_files'] / CONFIG['test_files']."
        )


def safe_std(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    v = np.nanstd(x)
    return float(v) if np.isfinite(v) else 0.0


def safe_mean(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    v = np.nanmean(x)
    return float(v) if np.isfinite(v) else 0.0


def safe_min(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    v = np.nanmin(x)
    return float(v) if np.isfinite(v) else 0.0


def safe_max(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    v = np.nanmax(x)
    return float(v) if np.isfinite(v) else 0.0


def interdecile_range(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    p90 = np.nanpercentile(x, 90)
    p10 = np.nanpercentile(x, 10)
    return float(p90 - p10)


def estimate_frequency_from_peaks(signal, fs):

    x = np.asarray(signal, dtype=np.float32)
    if len(x) < 5:
        return 0.0

    x = np.nan_to_num(x, nan=safe_mean(x))
    x = x - np.mean(x)

    if np.std(x) < 1e-8:
        return 0.0

    min_distance = max(1, int(0.5 * fs))
    prominence = 0.15 * np.std(x)

    peaks, _ = find_peaks(x, distance=min_distance, prominence=prominence)

    if len(peaks) < 2:
        return 0.0

    intervals = np.diff(peaks) / fs
    intervals = intervals[intervals > 1e-6]

    if len(intervals) == 0:
        return 0.0

    freq_hz = 1.0 / np.mean(intervals)
    return float(freq_hz)


def butter_filter_segment(x, fs, mode="lowpass", cutoff=1.0, band=(0.25, 2.5), order=4):

    x = np.asarray(x, dtype=np.float32)
    if len(x) < max(10, order * 3):
        return x

    try:
        nyq = 0.5 * fs
        if mode == "lowpass":
            wn = min(float(cutoff) / nyq, 0.99)
            b, a = butter(order, wn, btype="low")
        elif mode == "bandpass":
            low = max(float(band[0]) / nyq, 1e-5)
            high = min(float(band[1]) / nyq, 0.99)
            if low >= high:
                return x
            b, a = butter(order, [low, high], btype="band")
        else:
            return x

        return filtfilt(b, a, x).astype(np.float32)
    except Exception:
        return x

def read_and_resample(file_path, resample_rule="200ms", decimal_places=1):
    df = pd.read_csv(file_path)
    if "t" not in df.columns:
        raise ValueError(f"{file_path} has no 't' column.")

    df["t"] = pd.to_timedelta(df["t"], unit="s")
    df.set_index("t", inplace=True)

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.resample(resample_rule).mean().reset_index()
    df["t"] = df["t"].dt.total_seconds().round(decimal_places)
    return df

def detect_feature_groups(df):
    feature_cols = [c for c in df.columns if c not in ["t", "EEM"]]

    emg_cols = [c for c in feature_cols if "EMG" in c.upper()]
    hr_cols = [
        c for c in feature_cols
        if c.upper() == "HR" or c.upper().endswith("_HR") or "HR" in c.upper()
    ]
    rr_cols = [
        c for c in feature_cols
        if c.upper() == "RR" or c.upper().endswith("_RR") or "RR" in c.upper()
    ]

    # HR group includes HR and RR because both are physiological monitor channels.
    hr_rr_cols = sorted(list(set(hr_cols + rr_cols)), key=lambda x: feature_cols.index(x))

    imu1_cols, imu2_cols = [], []
    for c in feature_cols:
        cu = c.upper()
        if c in emg_cols or c in hr_rr_cols:
            continue
        if "IMU1" in cu or cu.endswith("_X") or cu.endswith("_IMU1"):
            imu1_cols.append(c)
        elif "IMU2" in cu or cu.endswith("_Y") or cu.endswith("_IMU2"):
            imu2_cols.append(c)

    imu_cols = [c for c in feature_cols if c not in emg_cols and c not in hr_rr_cols]

    if len(imu1_cols) == 0 and len(imu2_cols) == 0 and len(imu_cols) > 0:
        half = len(imu_cols) // 2
        imu1_cols = imu_cols[:half]
        imu2_cols = imu_cols[half:]

    groups = {
        "emg": [feature_cols.index(c) for c in emg_cols],
        "hr": [feature_cols.index(c) for c in hr_cols],
        "rr": [feature_cols.index(c) for c in rr_cols],
        "hr_rr": [feature_cols.index(c) for c in hr_rr_cols],
        "imu": [feature_cols.index(c) for c in imu_cols],
        "imu1": [feature_cols.index(c) for c in imu1_cols],
        "imu2": [feature_cols.index(c) for c in imu2_cols],
    }

    return feature_cols, groups


def dataframe_to_arrays(df):
    feature_cols = [c for c in df.columns if c not in ["t", "EEM"]]
    X = df[feature_cols].values.astype(np.float32)
    y = df["EEM"].values.astype(np.float32).reshape(-1)
    t = df["t"].values.astype(np.float32)
    return X, y, t

def build_segments_from_arrays(X_all, y_all, t_all, seg_len, step_len):
    X_seg, y_seg, t_seg = [], [], []

    for start in range(0, len(X_all) - seg_len + 1, step_len):
        end = start + seg_len
        X_seg.append(X_all[start:end])
        y_seg.append(np.mean(y_all[start:end]))
        t_seg.append(t_all[end - 1])

    if len(X_seg) == 0:
        raise ValueError(
            f"No segments were built. seg_len={seg_len}, data length={len(X_all)}. "
            "Please reduce CONFIG['segment_seconds']."
        )

    return np.stack(X_seg), np.asarray(y_seg, dtype=np.float32), np.asarray(t_seg, dtype=np.float32)


def build_segments(df):
    X_all, y_all, t_all = dataframe_to_arrays(df)

    fs = 1.0 / parse_resample_seconds(CONFIG["resample_rule"])
    seg_len = max(2, int(round(CONFIG["segment_seconds"] * fs)))
    step_len = max(1, int(round(seg_len * (1.0 - CONFIG["overlap"]))))

    try:
        return build_segments_from_arrays(X_all, y_all, t_all, seg_len, step_len), fs, seg_len
    except ValueError:
        # Auto fallback for short data.
        fallback_seconds = max(3.0, min(10.0, 0.30 * len(X_all) / fs))
        seg_len = max(2, int(round(fallback_seconds * fs)))
        step_len = max(1, int(round(seg_len * (1.0 - CONFIG["overlap"]))))
        print(
            f"Segment length {CONFIG['segment_seconds']} s is too long for current data. "
            f"Automatically using {fallback_seconds:.2f} s."
        )
        return build_segments_from_arrays(X_all, y_all, t_all, seg_len, step_len), fs, seg_len


def simulate_condition_segments(X_clean, groups, condition, rng, partial_ratio=0.5):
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
            warnings.warn("No EMG channel detected. EMG-partial-missing unchanged.")
            return X, M

        n_seg = X.shape[0]

        if CONFIG["partial_emg_temporal_missing"] and n_seg > 1:
            miss_flag = np.zeros(n_seg, dtype=bool)
            total_len = int(round(CONFIG["partial_emg_temporal_missing_ratio"] * n_seg))
            total_len = max(1, min(total_len, n_seg))

            n_segments = int(CONFIG["partial_emg_num_missing_segments"])
            n_segments = max(1, min(n_segments, total_len))

            min_len = int(CONFIG["partial_emg_min_segment_len"])
            min_len = max(1, min(min_len, max(1, total_len // n_segments)))

            seg_lens = np.ones(n_segments, dtype=int) * min_len
            remaining = total_len - int(seg_lens.sum())
            for _ in range(max(0, remaining)):
                seg_lens[int(rng.integers(0, n_segments))] += 1

            anchors = np.linspace(0, max(0, n_seg - 1), n_segments + 2, dtype=int)[1:-1]

            for sid, slen in enumerate(seg_lens):
                center = int(anchors[sid])
                jitter = int(rng.integers(-max(1, n_seg // 12), max(2, n_seg // 12)))
                start = int(np.clip(center + jitter - slen // 2, 0, max(0, n_seg - slen)))
                end = min(n_seg, start + slen)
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
            warnings.warn("No EMG channel detected.")

        if len(imu1_idx) > 0:
            miss_imu = imu1_idx
        elif len(imu2_idx) > 0:
            miss_imu = imu2_idx
        else:
            miss_n = max(1, len(imu_idx) // 2)
            miss_imu = rng.choice(imu_idx, size=miss_n, replace=False) if len(imu_idx) > 0 else []

        if len(miss_imu) > 0:
            X[:, :, miss_imu] = 0.0
            M[:, :, miss_imu] = 0.0
        else:
            warnings.warn("No IMU channel detected.")

        return X, M

    raise ValueError(f"Unknown condition: {condition}")

def extract_rmp_like_features(segment, groups, fs):

    features = []

    rr_idx = groups.get("rr", [])
    emg_idx = groups.get("emg", [])

    # Prefer RR for respiratory-like features.
    source_idx = []
    if len(rr_idx) > 0:
        source_idx.extend(rr_idx)
    if len(emg_idx) > 0:
        source_idx.extend(emg_idx)

    if len(source_idx) == 0:
        return np.zeros(2, dtype=np.float32)

    for idx in source_idx:
        x = segment[:, idx]

        x_f = butter_filter_segment(x, fs, mode="lowpass", cutoff=1.1, order=4)
        features.extend([
            interdecile_range(x_f),
            estimate_frequency_from_peaks(x_f, fs),
            safe_mean(x_f),
            safe_std(x_f),
        ])

    return np.asarray(features, dtype=np.float32)


def extract_hr_features(segment, groups):

    features = []
    hr_idx = groups.get("hr", [])
    rr_idx = groups.get("rr", [])

    source_idx = hr_idx if len(hr_idx) > 0 else rr_idx

    if len(source_idx) == 0:
        return np.zeros(1, dtype=np.float32)

    for idx in source_idx:
        x = segment[:, idx]
        features.extend([
            safe_mean(x),
            safe_std(x),
        ])

    return np.asarray(features, dtype=np.float32)


def extract_acc_features(segment, groups, fs):

    imu_idx = groups.get("imu", [])

    if len(imu_idx) == 0:
        return np.zeros(1, dtype=np.float32)

    imu = segment[:, imu_idx]
    imu_f = np.zeros_like(imu, dtype=np.float32)

    for j in range(imu.shape[1]):
        imu_f[:, j] = butter_filter_segment(
            imu[:, j], fs, mode="bandpass", band=(0.25, 2.5), order=4
        )

    counts = np.sum(np.abs(imu_f), axis=0)
    magnitude_count = float(np.sqrt(np.sum(counts ** 2)))

    means = np.mean(imu_f, axis=0)
    stds = np.std(imu_f, axis=0)

    features = np.concatenate([
        counts.astype(np.float32),
        np.asarray([magnitude_count], dtype=np.float32),
        means.astype(np.float32),
        stds.astype(np.float32),
    ])

    return features.astype(np.float32)


def extract_feature_matrix(X_segments, groups, fs):
    rmp_list, hr_list, acc_list = [], [], []

    for i in range(X_segments.shape[0]):
        seg = X_segments[i]
        rmp_list.append(extract_rmp_like_features(seg, groups, fs))
        hr_list.append(extract_hr_features(seg, groups))
        acc_list.append(extract_acc_features(seg, groups, fs))

    # Pad variable feature length just in case.
    X_rmp = pad_feature_list(rmp_list)
    X_hr = pad_feature_list(hr_list)
    X_acc = pad_feature_list(acc_list)

    X_rmp_hr = np.concatenate([X_rmp, X_hr], axis=1)
    X_all = np.concatenate([X_rmp, X_hr, X_acc], axis=1)

    return {
        "RMP_like": X_rmp,
        "HR": X_hr,
        "Acc_IMU": X_acc,
        "RMP_like+HR": X_rmp_hr,
        "All": X_all,
    }


def pad_feature_list(feature_list):
    max_len = max(len(f) for f in feature_list)
    out = np.zeros((len(feature_list), max_len), dtype=np.float32)
    for i, f in enumerate(feature_list):
        f = np.asarray(f, dtype=np.float32).reshape(-1)
        out[i, :len(f)] = f
    return out



def build_ann_model():
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(CONFIG["ann_hidden_neurons"],),
            activation="tanh",
            solver="lbfgs",
            max_iter=CONFIG["ann_max_iter"],
            random_state=CONFIG["ann_random_state"],
            alpha=1e-4,
        ),
    )


def build_svr_model():
    return make_pipeline(
        StandardScaler(),
        SVR(
            kernel=CONFIG["svr_kernel"],
            degree=CONFIG["svr_degree"],
            C=CONFIG["svr_C"],
            epsilon=CONFIG["svr_epsilon"],
            coef0=1.0,
        ),
    )



