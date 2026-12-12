
import numpy as np

def snr_db(signal_power, noise_power):
    if signal_power == 0:
        return float("nan")  
    if noise_power == 0:
        return float("inf") 
    return 10 * np.log10(signal_power / noise_power)


def calculate_snr(original, noisy, filtered):
    signal_power = np.mean(original ** 2)

    noise_power_before = np.mean((original - noisy) ** 2)
    noise_power_after = np.mean((original - filtered) ** 2)

    snr_before = snr_db(signal_power, noise_power_before)
    snr_after = snr_db(signal_power, noise_power_after)

    return snr_before, snr_after
