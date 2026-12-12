import numpy as np

Median_kernel = 3


def median_filter(image, size=3):
    pad = size // 2 
    padded = np.pad(image, pad, mode="edge")  # to pad 
    out = np.empty_like(image)

    h, w = image.shape # to get the  shape ( row , column )

    for y in range(h):
        for x in range(w):
            window = padded[y:y + size, x:x + size]      # cut  
            out[y, x] = np.median(window, axis=(0, 1))  # median  
    return out