from email.mime import image
from tkinter import Image

import numpy as np

Gaussian_sigma = 3


def average_blur(image):

    height, width, channels = image.shape

    result = np.zeros_like(image)

    for i in range(1, height - 1):
        for j in range(1, width - 1):
            for c in range(channels):

                region = image[i-1:i+2, j-1:j+2, c]

                result[i, j, c] = np.mean(region)

    return result

laplacian_kernel = [[0,  1, 0],
                    [1, -4, 1],
                    [0,  1, 0]]

def laplacian_sharpening(image , kernel):

    h, w = image.shape
    result = np.zeros((h, w))
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            total = 0
            for dy in range(3):
                for dx in range(3):
                    total += image[i - 1 + dy, j - 1 + dx] * kernel[dy][dx]
            result[i, j] = total
    return result

image = np.array(Image.open("photo.jpg").convert("RGB"))

blurred   = average_blur(image)
sharpened = laplacian_sharpening(blurred, laplacian_kernel)


