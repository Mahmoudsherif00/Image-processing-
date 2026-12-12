import numpy as np

def separate_channels(image_bgr):
    image_bgr = np.asarray(image_bgr)

    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected an image of shape (H, W, 3)")

    B = image_bgr[:, :, 0].copy()
    G = image_bgr[:, :, 1].copy()
    R = image_bgr[:, :, 2].copy()

    return R, G, B
