# AquaVision – Underwater Image Enhancement System

## About the Project

AquaVision is a Python-based underwater image enhancement system developed as a BCA final-year project. It aims to improve the visual quality of underwater images that may suffer from colour distortion, low contrast, poor visibility and noise.

The application uses traditional digital image processing techniques to enhance underwater images. It provides a simple web interface where users can upload an image, apply different enhancement techniques, compare the results and download the enhanced image.

## Features

- Upload underwater images.
- Apply different image enhancement techniques.
- View individual enhancement results.
- Generate a combined enhanced image.
- Compare original and enhanced images.
- Calculate UCIQE image quality scores.
- Measure image processing time.
- Download the enhanced image.

## Image Enhancement Techniques

AquaVision implements the following techniques:

1. **White Balance:** Adjusts colour channels to reduce unwanted colour casts.
2. **CLAHE:** Improves local contrast and visibility.
3. **Gamma Correction:** Adjusts image brightness using a gamma transformation.
4. **Noise Reduction:** Uses bilateral filtering to reduce noise while preserving edges.
5. **Combined Enhancement:** Applies the selected techniques sequentially.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pillow
- Streamlit
- Pandas
- Matplotlib
- scikit-image

## Project Structure

```text
AquaVision/
│
├── app.py
├── enhancement.py
├── evaluation.py
├── batch_evaluation.py
├── requirements.txt
│
├── dataset/
│   └── original/
│
└── results/
    ├── enhanced images
    ├── experimental_results.csv
    └── average_results.csv
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/AquaVision.git
```

### 2. Open the project folder

```bash
cd AquaVision
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install the required packages

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Experimental Evaluation

The system was tested using 10 underwater images.

The evaluation includes:

- UCIQE (Underwater Colour Image Quality Evaluation) score.
- Image processing time.
- Comparison of individual enhancement techniques.
- Comparison between original images and the combined output.

In the reported experiment, CLAHE achieved the highest average UCIQE score among the tested enhancement techniques. The results also showed that enhancement performance varies depending on the input image.

## Project Limitations

- The experimental dataset contains only 10 images.
- Enhancement results may vary depending on underwater conditions.
- The combined pipeline does not always produce a higher UCIQE score.
- The system uses traditional image-processing methods rather than deep-learning models.

## Future Scope

- Test the system on a larger underwater image dataset.
- Explore additional image enhancement techniques.
- Include more image quality evaluation metrics.
- Improve the enhancement pipeline based on experimental results.

## Author

**Debabrata Pal**  
BCA Final Year  
Brainware University

## Project Title

**AquaVision – Underwater Image Enhancement System**
