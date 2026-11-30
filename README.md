# Camera-Free 2D Human Pose Estimation from Wi-Fi CSI

Predicts 17 body joints (x, y) from wifi channel state information, with no camera at inference time. It is trained and evaluated on a small subset of the public MMFI dataset.

## Pipeline

    raw CSI (.mat) -> preprocess.py (SciPy) -> cached npz -> windows of T frames
        -> per-frame ResNet encoder -> BiGRU over time -> 17 x 2 joints per frame

### Signal preprocessing (csi_pose/preprocess.py)

- Amplitude: log1p, 4th-order Butterworth bandpass over time (zero-phase), per-subcarrier standardization.
- Phase sanitization: np.unwrap across subcarriers, scipy.signal.detrend (linear) across subcarriers to remove the per-packet slope and offset caused by hardware timing and frequency errors, then the same bandpass over time.
- Filtering is applied on the full concatenated packet stream of a sequence, not per 10-packet frame, so the filter has enough samples.

### Model (csi_pose/model.py)

- Input per frame: C x 114 x 10 (C = 3 or 6 channels: antennas for amplitude and, optionally, phase; 114 subcarriers; 10 packets).
- Encoder: conv stem + 4 residual blocks + adaptive pooling + linear projection.
- Temporal: 1-layer bidirectional GRU over the window.
- Head: MLP to 17 x 2, root-relative (pelvis fixed at origin).

### Loss and metric (csi_pose/losses.py)

- Training: L1 on joint coordinates + bone_weight * L1 on bone lengths (16 bones, H36M-17 skeleton).
- Evaluation: MPJPE (mean Euclidean joint error) in pelvis-relative normalized units, plus a mean-pose baseline for reference.


## Ablation

ablation.py trains three input variants with identical settings and several seeds and writes results/ablation.json and results/ablation.png:

- amp: amplitude only
- amp_raw_phase: amplitude + raw wrapped phase
- amp_clean_phase: amplitude + sanitized phase
