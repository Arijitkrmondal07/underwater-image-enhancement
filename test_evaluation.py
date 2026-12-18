
import numpy as np

from evaluation import (
    calculate_uciqe,
    calculate_processing_time
)

from enhancement import enhance_underwater_image


# Create a sample RGB image
image = np.random.randint(
    0, 256,
    (300, 400, 3),
    dtype=np.uint8
)

# Calculate original image quality
original_score = calculate_uciqe(image)

# Calculate enhancement and processing time
enhanced_image, processing_time = calculate_processing_time(
    enhance_underwater_image,
    image
)

# Calculate enhanced image quality
enhanced_score = calculate_uciqe(enhanced_image)


# Display results
print("AquaVision Evaluation Test")
print("---------------------------")

print("Original UCIQE:", round(original_score, 4))

print("Enhanced UCIQE:", round(enhanced_score, 4))

print("Processing Time:", round(processing_time, 2), "ms")

print("Enhanced Image Shape:", enhanced_image.shape)

print("Evaluation Test Completed Successfully!")
