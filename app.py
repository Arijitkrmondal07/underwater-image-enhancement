
import streamlit as st
import numpy as np
import io
import time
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
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AquaVision | Image Enhancement",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #f7f9fc;
    color: #263445;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */

h1 {
    color: #17365d !important;
    font-size: 2.2rem !important;
    font-weight: 700 !important;
}

h2 {
    color: #17365d !important;
    font-size: 1.55rem !important;
    font-weight: 650 !important;
}

h3 {
    color: #24476b !important;
    font-size: 1.15rem !important;
    font-weight: 600 !important;
}

/* Paragraphs */

p, label {
    color: #475569;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #17365d !important;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background-color: #ffffff;
    border: 1px solid #d8e1eb;
    border-radius: 8px;
    padding: 16px;
}

/* Images */

[data-testid="stImage"] img {
    border-radius: 6px;
}

/* Metric containers */

[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #64748b;
}

[data-testid="stMetricValue"] {
    color: #17365d;
}

/* Buttons */

.stDownloadButton button {
    background-color: #17365d;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
}

.stDownloadButton button:hover {
    background-color: #244d78;
    color: white;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 18px;
    border-bottom: 1px solid #dbe3ed;
}

.stTabs [data-baseweb="tab"] {
    color: #526477;
    font-weight: 500;
}

/* Dividers */

hr {
    border-color: #e2e8f0;
}

/* Footer */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. IMAGE PROCESSING FUNCTION
# ==========================================

@st.cache_data(show_spinner=False)
def process_image(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image_array = np.array(image)

    results = {}
    processing_times = {}

    # White Balance
    start = time.perf_counter()
    results["White Balance"] = white_balance(image_array)
    processing_times["White Balance"] = (
        time.perf_counter() - start
    ) * 1000

    # CLAHE
    start = time.perf_counter()
    results["CLAHE"] = apply_clahe(image_array)
    processing_times["CLAHE"] = (
        time.perf_counter() - start
    ) * 1000

    # Gamma Correction
    start = time.perf_counter()
    results["Gamma Correction"] = gamma_correction(
        image_array,
        gamma=0.95
    )
    processing_times["Gamma Correction"] = (
        time.perf_counter() - start
    ) * 1000

    # Noise Reduction
    start = time.perf_counter()
    results["Noise Reduction"] = noise_reduction(image_array)
    processing_times["Noise Reduction"] = (
        time.perf_counter() - start
    ) * 1000

    # Combined Enhancement
    start = time.perf_counter()
    results["AquaVision Combined"] = enhance_underwater_image(
        image_array
    )
    processing_times["AquaVision Combined"] = (
        time.perf_counter() - start
    ) * 1000

    # UCIQE Evaluation
    scores = {
        "Original Image": calculate_uciqe(image_array)
    }

    for technique, enhanced_image in results.items():
        scores[technique] = calculate_uciqe(enhanced_image)

    return (
        image_array,
        results,
        processing_times,
        scores,
        image.width,
        image.height
    )


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("AquaVision")

    st.caption("Underwater Image Enhancement System")

    st.divider()

    st.subheader("Project Information")

    st.write("Image Processing Project")

    st.write("BCA Final Year Project")

    st.divider()

    st.subheader("Enhancement Methods")

    st.write("01. White Balance")
    st.write("02. CLAHE")
    st.write("03. Gamma Correction")
    st.write("04. Noise Reduction")
    st.write("05. Combined Enhancement")

    st.divider()

    st.caption("Developed using Python, OpenCV and Streamlit.")


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.title("Underwater Image Enhancement")

st.write(
    "AquaVision is an image processing application designed "
    "to improve the visual quality of underwater photographs."
)

st.caption(
    "Upload an image to apply enhancement techniques "
    "and compare their results."
)

st.divider()


# ==========================================
# 6. IMAGE UPLOAD
# ==========================================

st.subheader("Upload Image")

uploaded_file = st.file_uploader(
    "Select an underwater image",
    type=["jpg", "jpeg", "png", "webp", "avif"],
    help="Supported formats: JPG, JPEG, PNG, WEBP and AVIF"
)


# ==========================================
# 7. IMAGE PROCESSING
# ==========================================

if uploaded_file is not None:

    try:

        image_bytes = uploaded_file.getvalue()

        with st.spinner("Processing image. Please wait..."):

            (
                image_array,
                results,
                processing_times,
                scores,
                image_width,
                image_height
            ) = process_image(image_bytes)

        st.success("Image processing completed.")

        # ======================================
        # IMAGE INFORMATION
        # ======================================

        st.subheader("Image Information")

        info1, info2, info3 = st.columns(3)

        with info1:
            st.metric("Image Width", f"{image_width} px")

        with info2:
            st.metric("Image Height", f"{image_height} px")

        with info3:
            st.metric("File Size", f"{len(image_bytes) / 1024:.2f} KB")

        st.divider()

        # ======================================
        # NAVIGATION TABS
        # ======================================

        result_tab, comparison_tab, evaluation_tab, download_tab = st.tabs(
            [
                "Enhancement Results",
                "Image Comparison",
                "Performance Evaluation",
                "Download"
            ]
        )

        # ======================================
        # TAB 1: ENHANCEMENT RESULTS
        # ======================================

        with result_tab:

            st.subheader("Original Image")

            st.image(
                image_array,
                caption="Original Underwater Image",
                use_container_width=True
            )

            st.divider()

            st.subheader("Individual Enhancement Results")

            techniques = [
                "White Balance",
                "CLAHE",
                "Gamma Correction",
                "Noise Reduction"
            ]

            col1, col2 = st.columns(2)

            for index, technique in enumerate(techniques):

                current_col = col1 if index % 2 == 0 else col2

                with current_col:

                    st.markdown(f"**{technique}**")

                    st.image(
                        results[technique],
                        use_container_width=True
                    )

                    st.caption(
                        f"UCIQE: {scores[technique]:.4f} | "
                        f"Time: {processing_times[technique]:.2f} ms"
                    )

            st.divider()

            st.subheader("AquaVision Combined Enhancement")

            st.write(
                "This result is produced by applying the four "
                "enhancement methods in sequence."
            )

            st.image(
                results["AquaVision Combined"],
                caption="Final Enhanced Image",
                use_container_width=True
            )

            st.caption(
                f"UCIQE: {scores['AquaVision Combined']:.4f} | "
                f"Processing Time: "
                f"{processing_times['AquaVision Combined']:.2f} ms"
            )

        # ======================================
        # TAB 2: IMAGE COMPARISON
        # ======================================

        with comparison_tab:

            st.subheader("Original and Enhanced Image")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Original Image**")

                st.image(
                    image_array,
                    use_container_width=True
                )

                st.caption(
                    f"UCIQE Score: {scores['Original Image']:.4f}"
                )

            with col2:

                st.markdown("**AquaVision Enhanced Image**")

                st.image(
                    results["AquaVision Combined"],
                    use_container_width=True
                )

                st.caption(
                    f"UCIQE Score: "
                    f"{scores['AquaVision Combined']:.4f}"
                )

            st.divider()

            st.subheader("Individual Method Comparison")

            for technique in techniques:

                with st.expander(technique):

                    left, right = st.columns(2)

                    with left:

                        st.image(
                            image_array,
                            caption="Original",
                            use_container_width=True
                        )

                    with right:

                        st.image(
                            results[technique],
                            caption=technique,
                            use_container_width=True
                        )

        # ======================================
        # TAB 3: PERFORMANCE EVALUATION
        # ======================================

        with evaluation_tab:

            st.subheader("Performance Evaluation")

            st.write(
                "The following table compares the UCIQE score "
                "and processing time of each method."
            )

            comparison_data = {
                "Technique": [
                    "Original Image",
                    "White Balance",
                    "CLAHE",
                    "Gamma Correction",
                    "Noise Reduction",
                    "AquaVision Combined"
                ],

                "UCIQE Score": [
                    round(scores["Original Image"], 4),
                    round(scores["White Balance"], 4),
                    round(scores["CLAHE"], 4),
                    round(scores["Gamma Correction"], 4),
                    round(scores["Noise Reduction"], 4),
                    round(scores["AquaVision Combined"], 4)
                ],

                "Processing Time (ms)": [
                    0,
                    round(processing_times["White Balance"], 2),
                    round(processing_times["CLAHE"], 2),
                    round(processing_times["Gamma Correction"], 2),
                    round(processing_times["Noise Reduction"], 2),
                    round(processing_times["AquaVision Combined"], 2)
                ]
            }

            st.dataframe(
                comparison_data,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Performance Summary")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Original UCIQE",
                    f"{scores['Original Image']:.4f}"
                )

            with col2:

                st.metric(
                    "Combined UCIQE",
                    f"{scores['AquaVision Combined']:.4f}"
                )

            with col3:

                st.metric(
                    "Combined Processing Time",
                    f"{processing_times['AquaVision Combined']:.2f} ms"
                )

            st.divider()

            st.subheader("Processing Time by Method")

            time_data = {
                "Technique": techniques,
                "Processing Time (ms)": [
                    round(processing_times[t], 2)
                    for t in techniques
                ]
            }

            st.bar_chart(
                time_data,
                x="Technique",
                y="Processing Time (ms)"
            )

            st.caption(
                "Processing times may vary depending on image size "
                "and system performance."
            )

        # ======================================
        # TAB 4: DOWNLOAD
        # ======================================

        with download_tab:

            st.subheader("Download Enhanced Image")

            st.write(
                "Save the final AquaVision result to your computer "
                "in PNG format."
            )

            final_image = Image.fromarray(
                results["AquaVision Combined"]
            )

            buffer = io.BytesIO()

            final_image.save(
                buffer,
                format="PNG"
            )

            st.image(
                final_image,
                caption="Final Output Preview",
                use_container_width=True
            )

            st.download_button(
                label="Download Enhanced Image",
                data=buffer.getvalue(),
                file_name="AquaVision_Enhanced.png",
                mime="image/png"
            )

    except Exception as error:

        st.error(
            "Unable to process this image. "
            "Please check the image and try again."
        )

        with st.expander("Technical error details"):
            st.exception(error)


else:

    st.info(
        "Upload an underwater image to begin processing."
    )

    st.write(
        "The application will generate individual enhancement "
        "results, a combined output and a performance comparison."
    )

    st.caption("Supported image formats: JPG, JPEG, PNG, WEBP and AVIF")


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "AquaVision | Underwater Image Enhancement System"
)
