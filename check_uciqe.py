
import cv2
import numpy as np

image = cv2.imread("dataset/original/2_img_.png")

if image is None:
    print("Image not found!")
    exit()

# Convert BGR to LAB
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

L = lab[:, :, 0] * (100.0 / 255.0)
a = lab[:, :, 1] - 128.0
b = lab[:, :, 2] - 128.0

chroma = np.sqrt(a ** 2 + b ** 2)

# Calculate saturation
saturation = chroma / np.maximum(L, 1e-6)

print("\nUCIQE Diagnostic Report")
print("=======================")
print("Minimum luminance:", np.min(L))
print("Maximum luminance:", np.max(L))
print("Mean luminance:", np.mean(L))
print("Pixels with luminance below 1:", np.sum(L < 1))
print("Pixels with luminance below 5:", np.sum(L < 5))
print("Maximum saturation:", np.max(saturation))
print("Mean saturation:", np.mean(saturation))
