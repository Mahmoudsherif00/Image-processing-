import numpy as np

paper_prob = 0.05  # noise < 0.05  -> 0 (pepper)
salt_prob = 0.95    # noise > 0.95  -> 1 (salt)


def add_salt_and_pepper_noise(image):
 
    noisy_image = image.copy()

    noise = np.random.random(image.shape)

    noisy_image[noise < paper_prob] = 0
    noisy_image[noise > salt_prob] = 1

    return noisy_image
