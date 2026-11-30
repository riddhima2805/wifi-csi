import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from csi_pose.inference import load_model, predict_segment
from csi_pose.losses import BONES

st.set_page_config(page_title="Wi-Fi CSI Pose", layout="wide")


@st.cache_resource
def get_model(path):
    return load_model(path)


@st.cache_data
def get_prediction(path, name, start, end):
    model, ckpt = get_model(path)
    return predict_segment(model, ckpt, name, start, end)


def draw(ax, pose, title, color, flip, lim):
    p = pose.copy()
    if flip:
        p[:, 1] = -p[:, 1]
    for a, b in BONES:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=color, lw=2.5)
    ax.scatter(p[:, 0], p[:, 1], c=color, s=22, zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")


st.title("Camera free pose estimation from Wifi")

ckpt_dir = st.sidebar.text_input("Checkpoint directory", "checkpoints")
ckpts = sorted(Path(ckpt_dir).glob("*.pt"))
if not ckpts:
    st.warning("No checkpoints found. Run train.py or ablation.py first.")
    st.stop()

ckpt_path = st.sidebar.selectbox("Model input mode", ckpts, format_func=lambda p: p.stem)
model, ckpt = get_model(str(ckpt_path))
segments = ckpt["test_segments"]
labels = [f"{n}  frames {a}-{b}" for n, a, b in segments]
idx = st.sidebar.selectbox("Test Wi-Fi sample", range(len(segments)), format_func=lambda i: labels[i])
flip = st.sidebar.checkbox("Flip Y axis", False)
fps = st.sidebar.slider("Playback FPS", 1, 20, 10)

name, start, end = segments[idx]
pred, gt = get_prediction(str(ckpt_path), name, start, end)
errors = np.linalg.norm(pred - gt, axis=-1).mean(axis=-1)
lim = float(np.abs(gt).max()) * 1.2

c1, c2, c3 = st.columns(3)
c1.metric("Sample", name)
c2.metric("Frames", len(pred))
c3.metric("Sequence MPJPE (normalized)", f"{errors.mean():.3f}")

frame = st.slider("Frame", 0, len(pred) - 1, 0)
play = st.button("Play from selected frame")
slot = st.empty()


def render(i):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    draw(axes[0], gt[i], "Ground truth", "#2a9d8f", flip, lim)
    draw(axes[1], pred[i], f"Prediction (MPJPE {errors[i]:.3f})", "#e76f51", flip, lim)
    slot.pyplot(fig)
    plt.close(fig)


if play:
    for i in range(frame, len(pred)):
        render(i)
        time.sleep(1 / fps)
else:
    render(frame)

st.subheader("Per-frame error")
st.line_chart(errors)
