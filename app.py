
from pathlib import Path

import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==================================================
# CONFIGURATION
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
# CUSTOM CSS - BLACK & TEAL
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #090D10;
    color: #EDF5F3;
}

.block-container {
    max-width: 1400px;
    padding: 2rem 3rem 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #11191C;
    border-right: 1px solid #26383A;
}

[data-testid="stSidebar"] * {
    color: #DCE9E6;
}

/* Headings */

h1, h2, h3 {
    color: #F2F8F6 !important;
}

p, label {
    color: #A9BBB7;
}

/* Hero */

.hero {
    background: linear-gradient(120deg, #142A2B, #172323);
    border: 1px solid #28504C;
    border-radius: 22px;
    padding: 42px;
    margin-bottom: 30px;
    position: relative;
}

.hero-tag {
    color: #00D6B2;
    font-size: 12px;
    font-weight: 750;
    letter-spacing: 3px;
}

.hero-title {
    color: #F2F8F6;
    font-size: 44px;
    font-weight: 800;
    margin: 17px 0 10px;
}

.hero-description {
    color: #AFC3BE;
    font-size: 16px;
    line-height: 1.7;
    max-width: 750px;
}

/* Panels */

.panel {
    background: #141D20;
    border: 1px solid #283B3C;
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 17px;
}

.panel-title {
    color: #F0F7F5;
    font-size: 21px;
    font-weight: 750;
}

.panel-subtitle {
    color: #91A6A2;
    font-size: 13px;
    margin-top: 6px;
}

/* Result card */

.result-card {
    background: linear-gradient(130deg, #123B36, #16302F);
    border: 1px solid #087C69;
    border-radius: 17px;
    padding: 24px;
    margin: 18px 0;
}

.result-tag {
    color: #68E8CF;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 2px;
}

.result-name {
    color: #F3FFFC;
    font-size: 32px;
    font-weight: 800;
    margin: 12px 0;
}

.result-confidence {
    color: #6EE5CD;
    font-size: 19px;
    font-weight: 700;
}

/* Metric cards */

.metric-card {
    background: #141D20;
    border: 1px solid #283B3C;
    border-radius: 15px;
    padding: 22px 15px;
    text-align: center;
    min-height: 105px;
}

.metric-value {
    color: #00D6B2;
    font-size: 25px;
    font-weight: 800;
}

.metric-label {
    color: #91A6A2;
    font-size: 12px;
    margin-top: 7px;
}

/* Buttons */

.stButton > button {
    background: #00BFA5;
    color: #071412;
    border: none;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 750;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #35E0C2;
    color: #071412;
    border: none;
    transform: translateY(-2px);
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: #101719;
    border: 1px dashed #347D73;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stFileUploader"] * {
    color: #E2EFEC;
}

/* Image */

[data-testid="stImage"] {
    border-radius: 14px;
    overflow: hidden;
}

/* Progress bars */

.stProgress > div > div > div > div {
    background-color: #00C9A7;
}

/* Dividers */

hr {
    border-color: #283B3C;
}

/* Footer */

.footer {
    text-align: center;
    color: #718681;
    padding: 20px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL LOADING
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

    return np.expand_dims(image_array, axis=0)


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
        raise ValueError("Expected a single sigmoid output.")

    dog_probability = float(
        np.clip(np.asarray(prediction).reshape(-1)[0], 0, 1)
    )

    cat_probability = 1 - dog_probability

    label = "Dog" if dog_probability >= 0.5 else "Cat"

    confidence = max(cat_probability, dog_probability)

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

    st.caption("AI IMAGE CLASSIFICATION")

    st.divider()

    st.markdown("### Model Information")

    st.write("**Architecture**")
    st.caption("MobileNetV2")

    st.write("**Learning Approach**")
    st.caption("Transfer Learning")

    st.write("**Input Resolution**")
    st.caption("224 × 224 RGB")

    st.write("**Classification**")
    st.caption("Binary Classification")

    st.divider()

    st.markdown("### Supported Classes")

    st.write("🐱 Cat")
    st.write("🐶 Dog")

    st.divider()

    st.caption("TensorFlow · Keras · Streamlit")


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
<div class="hero-tag">COMPUTER VISION / AI STUDIO</div>
<div class="hero-title">Cat & Dog Detector</div>
<div class="hero-description">
An intelligent image classification application powered by
MobileNetV2 and transfer learning. Upload an image to identify
whether it contains a cat or a dog.
</div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# MAIN DASHBOARD
# ==================================================

upload_col, result_col = st.columns(
    [1.05, 0.95],
    gap="large"
)


# ==================================================
# UPLOAD PANEL
# ==================================================

with upload_col:

    st.markdown("""
    <div class="panel">
    <div class="panel-title">01 / Image Upload</div>
    <div class="panel-subtitle">
    Select an image for AI-powered classification.
    </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload image",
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
                caption="Selected Image",
                use_container_width=True
            )

        except Exception:

            st.error("Unable to read this image.")


# ==================================================
# RESULT PANEL
# ==================================================

with result_col:

    st.markdown("""
    <div class="panel">
    <div class="panel-title">02 / Detection Results</div>
    <div class="panel-subtitle">
    Prediction and classification confidence.
    </div>
    </div>
    """, unsafe_allow_html=True)

    if image is None:

        st.info("Upload an image to start detection.")

    else:

        if st.button(
            "Analyze Image  →",
            use_container_width=True
        ):

            try:

                if not MODEL_PATH.exists():

                    st.error("Model file not found.")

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

    if uploaded_file and result_file != uploaded_file.name:
        result = None

    if result:

        emoji = "🐶" if result["label"] == "Dog" else "🐱"

        st.markdown(
            f"""
            <div class="result-card">
            <div class="result-tag">PREDICTION COMPLETE</div>
            <div class="result-name">
            {emoji} {result['label']} Detected
            </div>
            <div class="result-confidence">
            {result['confidence'] * 100:.2f}% Confidence
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Class Probabilities")

        st.write(
            f"🐱 Cat — {result['cat'] * 100:.2f}%"
        )
        st.progress(float(result["cat"]))

        st.write(
            f"🐶 Dog — {result['dog'] * 100:.2f}%"
        )
        st.progress(float(result["dog"]))


# ==================================================
# MODEL PERFORMANCE
# ==================================================

st.divider()

st.markdown("## Model Performance")

st.caption(
    "Evaluation metrics from the trained model."
)

columns = st.columns(4)

metrics = [
    ("98.58%", "Test Accuracy"),
    ("2", "Output Classes"),
    ("224 × 224", "Input Resolution"),
    ("MobileNetV2", "Architecture")
]

for col, (value, label) in zip(columns, metrics):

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
POWERED BY TENSORFLOW & MOBILENETV2
</div>
""", unsafe_allow_html=True)
