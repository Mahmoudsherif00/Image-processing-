import numpy as np

Weight_Red = 0.299
Weight_Green = 0.587
Weight_Blue = 0.114


def convert_to_grayscale(image):
    gray = (Weight_Red * image[:, :, 0]
            + Weight_Green * image[:, :, 1]
            + Weight_Blue * image[:, :, 2])

    return gray


