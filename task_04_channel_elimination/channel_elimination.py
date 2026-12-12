import numpy as np

Channels = {"Red": 0, "Green": 1, "Blue": 2}


def get_channels(image):

    R = image[:, :, 0]
    G = image[:, :, 1]
    B = image[:, :, 2]
    return R, G, B


def eliminate_channel(image, channel=0):
  
    new_image = image.copy()
    new_image[:, :, channel] = 0
    return new_image
