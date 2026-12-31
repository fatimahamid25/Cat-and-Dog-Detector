
# Cat & Dog Detector

An AI-powered image classification application that identifies cats and dogs using **MobileNetV2 Transfer Learning**, TensorFlow, and Streamlit.

## Overview

The application accepts an uploaded image and predicts whether it contains a cat or a dog. It displays the predicted class, confidence score, and class probabilities through an interactive dashboard.

## Model Performance

- **Architecture:** MobileNetV2
- **Approach:** Transfer Learning
- **Test Accuracy:** 98.58%
- **Input Size:** 224 × 224
- **Classes:** Cat and Dog

## Technologies

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit

## Project Structure

```text
Cat-and-Dog-Detector/
├── app.py
├── cats_dogs_mobilenetv2.keras
├── requirements.txt
└── README.md
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/fatimahamid25/Cat-and-Dog-Detector.git
cd Cat-and-Dog-Detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Features

- Cat and dog image classification
- MobileNetV2-based predictions
- Prediction confidence scores
- Class probability visualization
- Interactive Streamlit dashboard

---

**Developed as a Deep Learning and Computer Vision project.**
