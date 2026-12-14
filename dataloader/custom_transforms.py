"""Keep signed detail coefficients until the trainable model sees them."""
import cv2
import numpy as np
import pywt
import torch


def wavelet_input(image, size=(128, 128), wavelet="db2"):
    """OpenCV BGR input, output sizes are given as (height, width)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ll, details = pywt.dwt2(gray, wavelet)
    h, w = size

    def resize(band):
        return cv2.resize(band, (w, h), interpolation=cv2.INTER_LINEAR)

    # For orthogonal db2, constant input c gives LL = 2*c.
    return {
        "low_freq": torch.from_numpy(resize(ll)[None] / 2.0),
        "high_freq": torch.from_numpy(np.stack([resize(band) for band in details])),
    }
