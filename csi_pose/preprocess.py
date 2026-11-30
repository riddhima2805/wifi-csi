import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt


def to_time_major(x):
    n, a, s, p = x.shape
    return x.transpose(1, 2, 0, 3).reshape(a, s, n * p)


def from_time_major(x, packets):
    a, s, t = x.shape
    return x.reshape(a, s, t // packets, packets).transpose(2, 0, 1, 3)


def extract_amplitude(csi):
    amp = np.abs(csi) if np.iscomplexobj(csi) else csi
    return np.log1p(np.nan_to_num(amp).astype(np.float64))


def sanitize_phase(phase):
    unwrapped = np.unwrap(np.nan_to_num(phase), axis=1)
    return detrend(unwrapped, axis=1, type="linear")


def bandpass(x, fs, low, high, order=4):
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def standardize(x, eps=1e-6):
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + eps)


def process_sequence(amp, phase, fs=100.0, low=0.5, high=30.0):
    packets = amp.shape[-1]
    amp_t = to_time_major(extract_amplitude(amp))
    phase_t = to_time_major(np.nan_to_num(phase).astype(np.float64))
    out = {
        "amp": standardize(bandpass(amp_t, fs, low, high)),
        "phase_raw": standardize(phase_t),
        "phase_clean": standardize(bandpass(sanitize_phase(phase_t), fs, low, high)),
    }
    return {k: from_time_major(v, packets).astype(np.float16) for k, v in out.items()}
