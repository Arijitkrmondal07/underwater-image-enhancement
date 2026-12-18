
import cv2
import numpy as np
import time


def calculate_uciqe(image):

    # Convert RGB image to CIELAB colour space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Convert OpenCV LAB values to standard CIELAB ranges
    L = lab[:, :, 0] * (100.0 / 255.0)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    # Calculate chroma
    chroma = np.sqrt(a ** 2 + b ** 2)

    # Calculate standard deviation of chroma
    mean_chroma = np.mean(chroma)
    sigma_chroma = np.sqrt(
        max(0.0, np.mean(chroma ** 2) - mean_chroma ** 2)
    )

    # Calculate luminance contrast
    contrast_luminance = np.max(L) - np.min(L)

    # Calculate saturation
    # Prevent division by extremely small luminance values
    safe_L = np.maximum(L, 1.0)
    saturation = chroma / safe_L
    mean_saturation = np.mean(saturation)
    

    # Calculate UCIQE
    uciqe = (
        0.4680 * sigma_chroma
        + 0.2745 * contrast_luminance
        + 0.2576 * mean_saturation
    )

    return float(uciqe)


def calculate_processing_time(function, image):

    start = time.perf_counter()
    result = function(image)
    end = time.perf_counter()

    processing_time = (end - start) * 1000

    return result, processing_time
