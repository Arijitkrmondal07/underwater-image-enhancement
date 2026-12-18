
import cv2
import numpy as np


# ==========================================
# 1. WHITE BALANCE
# ==========================================

def white_balance(image, strength=0.35):

    # Split the RGB image into three channels
    r, g, b = cv2.split(image)

    # Calculate average brightness of each channel
    avg_r = np.mean(r)
    avg_g = np.mean(g)
    avg_b = np.mean(b)

    # Calculate average brightness of all channels
    avg = (avg_r + avg_g + avg_b) / 3

    # Calculate limited correction values
    gain_r = np.clip(avg / (avg_r + 1e-6), 0.85, 1.20)
    gain_g = np.clip(avg / (avg_g + 1e-6), 0.85, 1.20)
    gain_b = np.clip(avg / (avg_b + 1e-6), 0.85, 1.20)

    # Correct each colour channel
    corrected_r = r * gain_r
    corrected_g = g * gain_g
    corrected_b = b * gain_b

    # Combine corrected channels
    corrected = cv2.merge((
        corrected_r,
        corrected_g,
        corrected_b
    ))

    # Blend original and corrected images
    result = (
        image.astype(np.float32) * (1 - strength)
        + corrected.astype(np.float32) * strength
    )

    # Keep pixel values between 0 and 255
    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)


# ==========================================
# 2. CLAHE - CONTRAST ENHANCEMENT
# ==========================================

def apply_clahe(image):

    # Convert RGB image into LAB colour space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    # Split LAB channels
    l, a, b = cv2.split(lab)

    # Create CLAHE object
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    # Apply CLAHE to brightness channel
    enhanced_l = clahe.apply(l)

    # Merge all channels
    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    # Convert LAB back to RGB
    result = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return result


# ==========================================
# 3. GAMMA CORRECTION
# ==========================================

def gamma_correction(image, gamma=0.8):

    # Convert image values into the range 0 to 1
    normalized = image.astype(np.float32) / 255.0

    # Apply gamma correction formula
    corrected = np.power(normalized, gamma)

    # Convert values back into the range 0 to 255
    result = np.clip(corrected * 255, 0, 255)

    return result.astype(np.uint8)


# ==========================================
# 4. NOISE REDUCTION
# ==========================================

def noise_reduction(image):

    # Apply bilateral filter to reduce noise
    result = cv2.bilateralFilter(
        image,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )

    return result


# ==========================================
# 5. COMBINED UNDERWATER ENHANCEMENT
# ==========================================

def enhance_underwater_image(image):

    # Step 1: Correct colour imbalance
    result = white_balance(image, strength=0.35)

    # Step 2: Improve image contrast
    result = apply_clahe(result)

    # Step 3: Adjust image brightness
    result = gamma_correction(result, gamma=0.95)

    # Step 4: Reduce unwanted noise
    result = noise_reduction(result)

    # Return final enhanced image
    return result
