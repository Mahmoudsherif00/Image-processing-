import numpy as np


def stretch_histogram(image):
    image_float = image.astype(float)

    min_value = image_float.min()
    max_value = image_float.max()

    if max_value == min_value:
        return image.copy()

    enhanced = (image_float - min_value) * (255 / (max_value - min_value))

    enhanced = enhanced.astype(np.uint8)
    return enhanced
