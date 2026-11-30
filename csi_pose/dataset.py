from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

from csi_pose.preprocess import process_sequence

CHANNELS = {
    "amp": ["amp"],
    "amp_raw_phase": ["amp", "phase_raw"],
    "amp_clean_phase": ["amp", "phase_clean"],
}
MODES = list(CHANNELS)


def load_sequence(seq_dir, kp_file=None):
    files = sorted((seq_dir / "wifi-csi").glob("frame*.mat"))
    amp, phase = [], []
    for f in files:
        m = loadmat(str(f))
        amp.append(m["CSIamp"])
        phase.append(m["CSIphase"])
    amp, phase = np.stack(amp), np.stack(phase)
    kp = np.load(seq_dir / (kp_file or "ground_truth.npy"))[..., :2]
    n = min(len(amp), len(kp))
    return amp[:n], phase[:n], kp[:n].astype(np.float32)


def build_cache(root, out_dir, env, subjects, actions, kp_file, fs, low, high):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in subjects:
        for a in actions:
            seq_dir = Path(root) / env / s / a
            if not (seq_dir / "wifi-csi").exists():
                print(f"skip {seq_dir}")
                continue
            amp, phase, kp = load_sequence(seq_dir, kp_file)
            arrays = process_sequence(amp, phase, fs, low, high)
            np.savez_compressed(out_dir / f"{env}_{s}_{a}.npz", kp=kp, **arrays)
            print(f"cached {env}_{s}_{a}: {len(kp)} frames")


def list_sequences(cache_dir):
    lengths = {}
    for f in sorted(Path(cache_dir).glob("*.npz")):
        with np.load(f) as d:
            lengths[f.stem] = int(d["kp"].shape[0])
    return lengths


def make_splits(lengths, mode, test_subjects):
    train, test = [], []
    for name, n in lengths.items():
        subject = name.split("_")[1]
        if mode == "subject":
            (test if subject in test_subjects else train).append((name, 0, n))
        else:
            train.append((name, 0, int(0.7 * n)))
            test.append((name, int(0.8 * n), n))
    return train, test


def stack_channels(arrays, mode, start, end):
    parts = [arrays[k][start:end] for k in CHANNELS[mode]]
    return np.concatenate(parts, axis=1).astype(np.float32)


class CSIPoseDataset(Dataset):
    def __init__(self, cache_dir, segments, mode, window, stride, scale=None):
        self.mode, self.window = mode, window
        self.data, self.index = {}, []
        for name, start, end in segments:
            if name not in self.data:
                with np.load(Path(cache_dir) / f"{name}.npz") as f:
                    self.data[name] = {k: f[k] for k in f.files}
            for s in range(start, end - window + 1, stride):
                self.index.append((name, s))
        if not self.index:
            raise ValueError("no windows; check split, window size and cache")
        if scale is None:
            rel = []
            for name, start, end in segments:
                kp = self.data[name]["kp"][start:end]
                rel.append(kp - kp[:, :1])
            scale = float(np.linalg.norm(np.concatenate(rel), axis=-1).mean())
        self.scale = scale
        first = self.data[self.index[0][0]]
        self.in_channels = sum(first[k].shape[1] for k in CHANNELS[mode])

    def pose(self, name, s):
        kp = self.data[name]["kp"][s : s + self.window]
        return ((kp - kp[:, :1]) / self.scale).astype(np.float32)

    def all_poses(self):
        return np.stack([self.pose(n, s) for n, s in self.index])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        name, s = self.index[i]
        x = stack_channels(self.data[name], self.mode, s, s + self.window)
        return torch.from_numpy(x), torch.from_numpy(self.pose(name, s))
