
from pathlib import Path

import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Cat & Dog Detector",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "cats_dogs_mobilenetv2.keras"
IMAGE_SIZE = (224, 224)


# ==================================================
# CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: #171916;
    color: #F1EDE4;
}

.block-container {
    max-width: 1400px;
    padding: 2rem 3rem 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #20231E;
    border-right: 1px solid #34372F;
}

[data-testid="stSidebar"] * {
    color: #EDE8DD;
}

/* Typography */

h1, h2, h3 {
    color: #F4EFE5 !important;
}

p, label {
    color: #B9B8AB;
}

/* Hero */

.hero {
    background: linear-gradient(115deg, #292C25, #38372D);
    border: 1px solid #48483B;
    border-radius: 24px;
    padding: 42px;
    margin-bottom: 30px;
}

.hero-tag {
    color: #D58A62;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.hero-title {
    font-size: 43px;
    font-weight: 800;
    color: #F4EFE5;
    margin: 18px 0 10px;
}

.hero-description {
    color: #C0BDAF;
    font-size: 16px;
    line-height: 1.7;
    max-width: 700px;
}

/* Cards */

.panel {
    background: #242720;
    border: 1px solid #393C32;
    border-radius: 20px;
    padding: 25px;
    min-height: 140px;
    margin-bottom: 16px;
}

.panel-heading {
    color: #F4EFE5;
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 7px;
}

.panel-description {
    color: #AAA99D;
    font-size: 13px;
}

/* Result */

.result-card {
    background: linear-gradient(130deg, #33372C, #3C352C);
    border: 1px solid #6D7254;
    border-radius: 18px;
    padding: 24px;
    margin: 18px 0;
}

.result-label {
    color: #D58A62;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.result-name {
    color: #F4EFE5;
    font-size: 34px;
    font-weight: 800;
    margin: 12px 0 5px;
}

.result-confidence {
    color: #A8B99A;
    font-size: 19px;
    font-weight: 700;
}

/* Statistics */

.metric-card {
    background: #242720;
    border: 1px solid #393C32;
    border-radius: 16px;
    padding: 22px 15px;
    min-height: 105px;
}

.metric-value {
    color: #D58A62;
    font-size: 25px;
    font-weight: 800;
}

.metric-label {
    color: #B5B4A7;
    font-size: 12px;
    margin-top: 7px;
}

/* Buttons */

.stButton > button {
    background: #C66B42;
    color: #FFFFFF;
    border: none;
    border-radius: 11px;
    min-height: 46px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #DB8057;
    color: white;
    transform: translateY(-2px);
    border: none;
}

/* Upload */

[data-testid="stFileUploader"] {
    background: #20231E;
    border: 1px dashed #8D795E;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stFileUploader"] * {
    color: #EDE8DD;
}

/* Image */

[data-testid="stImage"] {
    border-radius: 14px;
    overflow: hidden;
}

/* Progress */

.stProgress > div > div > div > div {
    background-color: #C66B42;
}

/* Dividers */

hr {
    border-color: #393C32;
}

/* Footer */

.footer {
    text-align: center;
    color: #8F9085;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

def prepare_image(image):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==================================================
# PREDICTION
# ==================================================

def predict_image(model, image):

    processed_image = prepare_image(image)

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    if np.asarray(prediction).size != 1:
        raise ValueError(
            "Expected a single sigmoid output from the model."
        )

    dog_probability = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    dog_probability = float(
        np.clip(dog_probability, 0, 1)
    )

    cat_probability = 1 - dog_probability

    if dog_probability >= 0.5:
        label = "Dog"
        confidence = dog_probability
    else:
        label = "Cat"
        confidence = cat_probability

    return {
        "label": label,
        "confidence": confidence,
        "cat": cat_probability,
        "dog": dog_probability
    }


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 🐾 PawVision")

    st.caption("IMAGE CLASSIFICATION STUDIO")

    st.divider()

    st.markdown("### Model Overview")

    st.write("**Architecture**")
    st.caption("MobileNetV2")

    st.write("**Learning Approach**")
    st.caption("Transfer Learning")

    st.write("**Input Resolution**")
    st.caption("224 × 224 RGB")

    st.write("**Classification Type**")
    st.caption("Binary Classification")

    st.divider()

    st.markdown("### Supported Classes")

    st.markdown("🐱 **Cat**")
    st.markdown("🐶 **Dog**")

    st.divider()

    st.caption("TensorFlow · Keras · Streamlit")


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI IMAGE ANALYSIS / 01</div>
    <div class="hero-title">Cat & Dog Detector</div>
    <div class="hero-description">
        A deep learning image classification system that
        identifies cats and dogs using a fine-tuned
        MobileNetV2 architecture.
        Upload an image and let the model do the analysis.
    </div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# MAIN WORKSPACE
# ==================================================

upload_col, result_col = st.columns(
    [1.05, 0.95],
    gap="large"
)


# ==================================================
# UPLOAD SECTION
# ==================================================

with upload_col:

    st.markdown("""
    <div class="panel">
        <div class="panel-heading">01 / Upload Image</div>
        <div class="panel-description">
            Choose a JPG, JPEG or PNG image for analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    image = None

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(image).convert("RGB")

            st.image(
                image,
                caption="Selected image",
                use_container_width=True
            )

        except Exception:
            st.error("Unable to process the uploaded image.")


# ==================================================
# RESULT SECTION
# ==================================================

with result_col:

    st.markdown("""
    <div class="panel">
        <div class="panel-heading">02 / AI Analysis</div>
        <div class="panel-description">
            Classification and prediction confidence.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if image is None:

        st.info("Your prediction will appear here after uploading an image.")

    else:

        if st.button(
            "Run Detection  →",
            use_container_width=True
        ):

            try:

                if not MODEL_PATH.exists():
                    st.error("Model file not found. Check the model filename.")

                else:

                    with st.spinner("Analyzing image..."):

                        model = load_model()
                        result = predict_image(model, image)

                    st.session_state["result"] = result
                    st.session_state["result_file"] = uploaded_file.name

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    result = st.session_state.get("result")
    result_file = st.session_state.get("result_file")

    # Only display a result for the currently uploaded file

    if uploaded_file is not None and result_file != uploaded_file.name:
        result = None

    if result is not None:

        emoji = "🐶" if result["label"] == "Dog" else "🐱"

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">PREDICTION COMPLETE</div>
                <div class="result-name">
                    {emoji} {result['label']} Detected
                </div>
                <div class="result-confidence">
                    {result['confidence'] * 100:.2f}% confidence
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Probability Distribution")

        st.write(
            f"🐱 Cat — {result['cat'] * 100:.2f}%"
        )
        st.progress(float(result["cat"]))

        st.write(
            f"🐶 Dog — {result['dog'] * 100:.2f}%"
        )
        st.progress(float(result["dog"]))


# ==================================================
# PERFORMANCE SECTION
# ==================================================

st.divider()

st.markdown("## Model Performance")

st.caption(
    "Evaluation metrics from the trained classification model."
)

metric1, metric2, metric3, metric4 = st.columns(4)

metrics = [
    ("98.58%", "Test Accuracy"),
    ("2", "Output Classes"),
    ("224 × 224", "Input Resolution"),
    ("MobileNetV2", "Architecture")
]

for col, (value, label) in zip(
    [metric1, metric2, metric3, metric4],
    metrics
):

    with col:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<div class="footer">
    PAWVISION · CAT & DOG DETECTOR<br>
    Powered by TensorFlow, Keras & MobileNetV2
</div>
""", unsafe_allow_html=True)
