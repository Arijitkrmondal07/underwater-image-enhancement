
import os
import csv
import time
import cv2
import numpy as np

from PIL import Image

from enhancement import (
    white_balance,
    apply_clahe,
    gamma_correction,
    noise_reduction,
    enhance_underwater_image
)

from evaluation import calculate_uciqe


# ==========================================
# 1. FOLDER SETTINGS
# ==========================================

INPUT_FOLDER = "dataset/original"
OUTPUT_FOLDER = "results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==========================================
# 2. ENHANCEMENT TECHNIQUES
# ==========================================

techniques = {
    "White Balance": white_balance,

    "CLAHE": apply_clahe,

    "Gamma Correction": lambda img: gamma_correction(
        img, gamma=0.95
    ),

    "Noise Reduction": noise_reduction,

    "AquaVision Combined": enhance_underwater_image
}


# ==========================================
# 3. STORE EXPERIMENTAL RESULTS
# ==========================================

all_results = []

image_files = [
    file for file in os.listdir(INPUT_FOLDER)
    if file.lower().endswith(
        (".jpg", ".jpeg", ".png", ".webp", ".avif")
    )
]

image_files.sort()

if not image_files:
    print("No images found in dataset/original folder.")
    raise SystemExit


print("AquaVision Batch Evaluation")
print("============================")

print("Total Images:", len(image_files))


# ==========================================
# 4. PROCESS EACH IMAGE
# ==========================================

for image_number, filename in enumerate(image_files, start=1):

    image_path = os.path.join(INPUT_FOLDER, filename)

    # Read original image
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image)

    print("\nProcessing:", filename)

    # Evaluate original image
    original_score = calculate_uciqe(image_array)

    all_results.append({
        "Image": filename,
        "Technique": "Original Image",
        "UCIQE Score": round(original_score, 6),
        "Processing Time (ms)": 0
    })

    # Apply each enhancement technique
    for technique_name, technique_function in techniques.items():

        start_time = time.perf_counter()

        enhanced_image = technique_function(image_array)

        end_time = time.perf_counter()

        processing_time = (end_time - start_time) * 1000

        # Calculate enhanced image quality
        score = calculate_uciqe(enhanced_image)

        # Store results
        all_results.append({
            "Image": filename,
            "Technique": technique_name,
            "UCIQE Score": round(score, 6),
            "Processing Time (ms)": round(processing_time, 2)
        })

        print(
            technique_name,
            "| UCIQE:", round(score, 4),
            "| Time:", round(processing_time, 2), "ms"
        )

        # Save final combined enhanced image
        if technique_name == "AquaVision Combined":

            output_path = os.path.join(
                OUTPUT_FOLDER,
                f"enhanced_{filename.rsplit('.', 1)[0]}.png"
            )

            Image.fromarray(enhanced_image).save(output_path)


# ==========================================
# 5. SAVE INDIVIDUAL RESULTS TO CSV
# ==========================================

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "experimental_results.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "Image",
        "Technique",
        "UCIQE Score",
        "Processing Time (ms)"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)


# ==========================================
# 6. CALCULATE AVERAGE RESULTS
# ==========================================

summary = {}

for technique_name in [
    "Original Image",
    "White Balance",
    "CLAHE",
    "Gamma Correction",
    "Noise Reduction",
    "AquaVision Combined"
]:

    selected_results = [
        row for row in all_results
        if row["Technique"] == technique_name
    ]

    average_score = np.mean([
        row["UCIQE Score"] for row in selected_results
    ])

    average_time = np.mean([
        row["Processing Time (ms)"] for row in selected_results
    ])

    summary[technique_name] = {
        "Average UCIQE": round(float(average_score), 6),
        "Average Processing Time (ms)": round(float(average_time), 2)
    }


# ==========================================
# 7. SAVE AVERAGE RESULTS
# ==========================================

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "average_results.csv"
)

with open(summary_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Technique",
        "Average UCIQE",
        "Average Processing Time (ms)"
    ])

    for technique, values in summary.items():

        writer.writerow([
            technique,
            values["Average UCIQE"],
            values["Average Processing Time (ms)"]
        ])


# ==========================================
# 8. DISPLAY FINAL SUMMARY
# ==========================================

print("\n\nAQUAVISION EXPERIMENTAL SUMMARY")
print("================================")

for technique, values in summary.items():

    print("\nTechnique:", technique)

    print(
        "Average UCIQE:",
        values["Average UCIQE"]
    )

    print(
        "Average Processing Time:",
        values["Average Processing Time (ms)"],
        "ms"
    )


print("\n================================")
print("Evaluation Completed Successfully!")

print("Individual Results:", csv_path)
print("Average Results:", summary_path)
print("Enhanced Images:", OUTPUT_FOLDER)
