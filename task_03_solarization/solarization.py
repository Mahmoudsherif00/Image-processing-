
import numpy as np

Solarization_Threshold= 128


def solarize(image, threshold=Solarization_Threshold):
    # return np.where(image < threshold, 255, image)
    result = image.copy()

    mask = image > threshold

    result[mask] = 255 - image[mask]

    return result