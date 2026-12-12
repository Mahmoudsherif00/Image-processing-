import numpy as np

def gray(image):
    return 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]

def convolve(img, k):
    h, w = img.shape
    result = np.zeros((h, w))
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            total = 0
            for dy in range(3):
                for dx in range(3):
                    total += img[i - 1 + dy, j - 1 + dx] * k[dy][dx]
            result[i, j] = total
    return result

def gradient(img, k):
    gx = convolve(img, k)
    gy = convolve(img, k.T)
    return np.sqrt(gx ** 2 + gy ** 2)

def sobel(image):
    img_gray = gray(image)
    k = np.array([[-1, 0, 1],
                  [-2, 0, 2],
                  [-1, 0, 1]])
    return gradient(img_gray, k)