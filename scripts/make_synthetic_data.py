import argparse
from pathlib import Path

import numpy as np
from scipy.io import savemat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--frames", type=int, default=100)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    n = a.frames
    proj_a = rng.normal(size=(51, 3 * 114 * 10)) * 0.05
    proj_p = rng.normal(size=(51, 3 * 114 * 10)) * 0.05
    base = rng.normal(size=(17, 3))
    for s in ["S01", "S02", "S03", "S04"]:
        for act in ["A01", "A02"]:
            seq = Path(a.out) / "E01" / s / act
            (seq / "wifi-csi").mkdir(parents=True, exist_ok=True)
            phase0 = rng.uniform(0, 6.28, (17, 3))
            t = np.arange(n)[:, None, None]
            kp = base + 0.3 * np.sin(t * 0.2 + phase0)
            np.save(seq / "ground_truth.npy", kp.astype(np.float32))
            flat = kp.reshape(n, -1)
            amp = 20 + flat @ proj_a + rng.normal(size=(n, 3 * 114 * 10)) * 0.1
            amp = amp.reshape(n, 3, 114, 10)
            slope = rng.uniform(-0.3, 0.3, (n, 3, 1, 10))
            offset = rng.uniform(-3, 3, (n, 3, 1, 10))
            lin = slope * np.arange(114)[None, None, :, None] + offset
            pose_term = (flat @ proj_p).reshape(n, 3, 114, 10)
            phase = np.angle(np.exp(1j * (lin + pose_term)))
            for i in range(n):
                savemat(
                    str(seq / "wifi-csi" / f"frame{i + 1:03d}.mat"),
                    {"CSIamp": amp[i], "CSIphase": phase[i]},
                )


if __name__ == "__main__":
    main()
