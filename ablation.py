import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from csi_pose.dataset import MODES
from train import build_parser, run


def main():
    parser = build_parser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    runs = {m: [] for m in MODES}
    for mode in MODES:
        for i, seed in enumerate(args.seeds):
            ckpt = Path(args.out) / f"{mode}.pt" if i == 0 else None
            runs[mode].append(run(args, mode, seed, ckpt))

    summary = {}
    for mode, rs in runs.items():
        errs = np.array([r["mpjpe"] for r in rs])
        base = np.array([r["mean_pose_baseline"] for r in rs])
        summary[mode] = {
            "mpjpe_mean": float(errs.mean()),
            "mpjpe_std": float(errs.std()),
            "mean_pose_baseline": float(base.mean()),
            "runs": rs,
        }
    (out / "ablation.json").write_text(json.dumps(summary, indent=2))

    print("\n| input | MPJPE (normalized) | mean-pose baseline |")
    print("|---|---|---|")
    for mode, s in summary.items():
        print(f"| {mode} | {s['mpjpe_mean']:.4f} ± {s['mpjpe_std']:.4f} | {s['mean_pose_baseline']:.4f} |")

    fig, ax = plt.subplots(figsize=(6, 4))
    means = [summary[m]["mpjpe_mean"] for m in MODES]
    stds = [summary[m]["mpjpe_std"] for m in MODES]
    ax.bar(MODES, means, yerr=stds, capsize=4, color=["#8d99ae", "#e76f51", "#2a9d8f"])
    ax.axhline(summary[MODES[0]]["mean_pose_baseline"], color="k", ls="--", lw=1, label="mean-pose baseline")
    ax.set_ylabel("test MPJPE (normalized, lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=150)


if __name__ == "__main__":
    main()
