import numpy as np

SHAPES = ("Ellipse", "Rectangle", "Cross")


def make_kernel(shape="Ellipse", size=5):
    """Odd-sized boolean structuring element."""
    size = max(3, int(size))
    if size % 2 == 0:
        size += 1
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    if shape == "Rectangle":
        return np.ones((size, size), dtype=bool)
    if shape == "Ellipse":
        return x**2 + y**2 <= r**2
    if shape == "Cross":
        return (x == 0) | (y == 0)
    raise ValueError(f"Unsupported shape: {shape!r}")


def _slide(img, kernel, use_min):
    """Min (erosion) or max (dilation) of the pixels under the kernel."""
    r = kernel.shape[0] // 2
    h, w = img.shape
    p = np.pad(img, r, constant_values=255 if use_min else 0)
    out = None
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j]:
                win = p[i:i + h, j:j + w]
                if out is None:
                    out = win.copy()
                else:
                    out = np.minimum(out, win) if use_min else np.maximum(out, win)
    return out


def erode(img, k):
    return _slide(img, k, True)


def dilate(img, k):
    return _slide(img, k, False)


def load_gray(path):
    """Read an image as grayscale uint8 using Pillow. Returns None if it fails."""
    try:
        from PIL import Image
        return np.array(Image.open(path).convert("L"), dtype=np.uint8)
    except Exception:
        return None


def restore(gray, shape="Ellipse", open_size=5, close_size=7):
    """Task 1: opening removes bright specks, closing fills dark specks and cuts."""
    k_open = make_kernel(shape, open_size)
    k_close = make_kernel(shape, close_size)
    opened = dilate(erode(gray, k_open), k_open)
    return erode(dilate(opened, k_close), k_close)


def _otsu(img):
    """Threshold that best splits the histogram into two groups."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256)
    best_t, best_var = 0, -1.0
    for t in range(256):
        w0 = hist[:t + 1].sum()
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        m0 = (hist[:t + 1] * levels[:t + 1]).sum() / w0
        m1 = (hist[t + 1:] * levels[t + 1:]).sum() / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def _label(mask):
    """8-connected component labeling (flood fill). Returns (labels, count)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    count = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and labels[y, x] == 0:
                count += 1
                labels[y, x] = count
                stack = [(y, x)]
                while stack:
                    cy, cx = stack.pop()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                                labels[ny, nx] = count
                                stack.append((ny, nx))
    return labels, count


def segment(restored):
    """Task 2: Otsu threshold + connected components.
    Returns (binary_mask, colored_segmentation, num_objects)."""
    t = _otsu(restored)
    mask = restored > t
    labels, n = _label(mask)
    colors = np.random.RandomState(1).randint(60, 255, (n + 1, 3), dtype=np.uint8)
    colors[0] = 0  # background = black
    return mask.astype(np.uint8) * 255, colors[labels], n


def make_sample():
    """Synthetic degraded image: 3 shapes + noise + specks + cuts."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:300, 0:400]
    img = np.full((300, 400), 30, np.uint8)
    img[(xx - 95) ** 2 + (yy - 150) ** 2 <= 55 ** 2] = 215    # circle
    img[85:216, 175:266] = 215                                 # rectangle
    # triangle (335,80) (285,215) (385,215)
    top, bottom = 80, 215
    frac = (yy - top) / (bottom - top)
    left = 335 + (285 - 335) * frac
    right = 335 + (385 - 335) * frac
    img[(yy >= top) & (yy <= bottom) & (xx >= left) & (xx <= right)] = 215

    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    for _ in range(200):
        x, y, s = rng.integers(0, 395), rng.integers(0, 295), rng.integers(1, 4)
        img[y:y + s, x:x + s] = 245   # white specks
    for _ in range(200):
        x, y, s = rng.integers(0, 395), rng.integers(0, 295), rng.integers(2, 4)
        img[y:y + s, x:x + s] = 25    # dark specks
    img[149:152, 50:141] = 30         # cuts
    img[80:221, 219:222] = 30
    return img