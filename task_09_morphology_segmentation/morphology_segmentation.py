import numpy as np
from PIL import Image


def to_binary(path, threshold=128, invert=False):
    gray = np.array(Image.open(path).convert("L"))
    if invert:
        return (gray < threshold).astype(np.uint8)  
    return (gray > threshold).astype(np.uint8)          


def make_kernel(shape="rect", size=3):
    """shape: 'rect' | 'cross' | 'ellipse'   ,   size: رقم فردي (3, 5, 7, ...)"""
    k = np.zeros((size, size), dtype=np.uint8)
    r = size // 2

    if shape == "rect":
        k[:, :] = 1
    elif shape == "cross":
        k[r, :] = 1
        k[:, r] = 1
    elif shape == "ellipse":
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        k[(x**2 + y**2) <= r * r] = 1
    return k


def dilation(img, kernel):
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            found = False
            for dy in range(3):
                for dx in range(3):
                    if kernel[dy][dx] == 1 and img[i - 1 + dy, j - 1 + dx] == 1:
                        found = True
            if found:
                out[i, j] = 1
    return out


def erosion(img, kernel):
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            fits = True
            for dy in range(3):
                for dx in range(3):
                    if kernel[dy][dx] == 1 and img[i - 1 + dy, j - 1 + dx] == 0:
                        fits = False
            if fits:
                out[i, j] = 1
    return out


def opening(img, kernel):
    return dilation(erosion(img, kernel), kernel)    # erosion ثم dilation

def closing(img, kernel):
    return erosion(dilation(img, kernel), kernel)    # dilation ثم erosion



def save(img, name):
    Image.fromarray(img * 255).save(name)


if __name__ == "__main__":
    binary = to_binary("photo.jpg", threshold=128, invert=False)
    kernel = make_kernel(shape="rect", size=3)
    save(binary,                    "0_binary.png")
    save(erosion(binary, kernel),   "1_erosion.png")
    save(dilation(binary, kernel),  "2_dilation.png")
    save(opening(binary, kernel),   "3_opening.png")
    save(closing(binary, kernel),   "4_closing.png")

    print("Done! Check the output images.")