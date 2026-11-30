import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from csi_pose.dataset import MODES, CSIPoseDataset, list_sequences, make_splits
from csi_pose.losses import mpjpe, pose_loss
from csi_pose.model import CSIPoseNet


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="data/cache")
    p.add_argument("--mode", default="amp_clean_phase", choices=MODES)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--bone-weight", type=float, default=0.5)
    p.add_argument("--split", default="temporal", choices=["temporal", "subject"])
    p.add_argument("--test-subjects", nargs="+", default=["S04"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints")
    return p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for x, y in loader:
        pred = model(x.to(device))
        total += mpjpe(pred, y.to(device)).item() * x.size(0)
        count += x.size(0)
    return total / count


def run(args, mode, seed, ckpt_path=None):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lengths = list_sequences(args.cache)
    train_seg, test_seg = make_splits(lengths, args.split, args.test_subjects)
    train_ds = CSIPoseDataset(args.cache, train_seg, mode, args.window, max(1, args.window // 2))
    test_ds = CSIPoseDataset(args.cache, test_seg, mode, args.window, args.window, scale=train_ds.scale)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=len(train_ds) >= args.batch)
    test_loader = DataLoader(test_ds, batch_size=args.batch)

    model = CSIPoseNet(train_ds.in_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss, l1, bone = pose_loss(model(x), y, args.bone_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
        sched.step()
        test_err = evaluate(model, test_loader, device)
        print(f"[{mode} seed={seed}] epoch {epoch + 1:02d} train_loss={running / len(train_loader):.4f} test_mpjpe={test_err:.4f}")

    mean_pose = train_ds.all_poses().mean(axis=(0, 1))
    baseline = float(np.linalg.norm(test_ds.all_poses() - mean_pose, axis=-1).mean())
    final = evaluate(model, test_loader, device)

    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "in_channels": train_ds.in_channels,
                "mode": mode,
                "window": args.window,
                "scale": train_ds.scale,
                "cache": str(args.cache),
                "test_segments": test_seg,
            },
            ckpt_path,
        )

    return {
        "mode": mode,
        "seed": seed,
        "mpjpe": final,
        "mean_pose_baseline": baseline,
        "mpjpe_dataset_units": final * train_ds.scale,
    }


if __name__ == "__main__":
    args = build_parser().parse_args()
    result = run(args, args.mode, args.seed, Path(args.out) / f"{args.mode}.pt")
    print(json.dumps(result, indent=2))
