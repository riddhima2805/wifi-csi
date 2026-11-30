from pathlib import Path

import numpy as np
import torch

from csi_pose.dataset import stack_channels
from csi_pose.model import CSIPoseNet


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = CSIPoseNet(ckpt["in_channels"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_segment(model, ckpt, name, start, end, device="cpu"):
    with np.load(Path(ckpt["cache"]) / f"{name}.npz") as f:
        arrays = {k: f[k] for k in f.files}
    window = ckpt["window"]
    end = start + (end - start) // window * window
    x = stack_channels(arrays, ckpt["mode"], start, end)
    x = torch.from_numpy(x).reshape(-1, window, *x.shape[1:]).to(device)
    pred = model(x).cpu().numpy().reshape(-1, 17, 2)
    kp = arrays["kp"][start:end]
    gt = ((kp - kp[:, :1]) / ckpt["scale"]).astype(np.float32)
    return pred, gt
