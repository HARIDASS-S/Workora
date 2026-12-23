"""Streamlit image classifier for the trained Fashion-MNIST model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

HERE = Path(__file__).parent
MODEL_PATH = HERE / "fashion_mnist_model.keras"
INFO_PATH = HERE / "fashion_mnist_info.json"

st.set_page_config(page_title="Fashion-MNIST Classifier", layout="centered")


@st.cache_resource
def load_model() -> tf.keras.Model:
    """Load the model saved by task_7.py once per Streamlit process."""
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(image: Image.Image) -> np.ndarray:
    """Convert an uploaded image to the normalized 28 by 28 model input."""
    grayscale = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    return pixels.reshape(1, 28, 28)


st.title("Fashion-MNIST image classifier")
st.write(
    "Upload or capture an image of a clothing item to see which of the 10 "
    "Fashion-MNIST categories the model predicts."
)

if not MODEL_PATH.is_file() or not INFO_PATH.is_file():
    st.warning(
        "The Fashion-MNIST model has not been trained yet. From this folder, "
        "run `python task_7.py` and then refresh this page."
    )
    st.stop()

info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
model = load_model()
class_names = info["class_names"]

with st.sidebar:
    st.header("About the model")
    st.metric("Test accuracy", f"{info['test_accuracy']:.1%}")
    st.write(f"Dataset: {info['dataset']}")
    st.write(f"Training images: {info['train_images']:,}")
    st.write(f"Training epochs: {info['epochs']}")
    st.caption(
        "Accuracy is measured on the Fashion-MNIST test set. Predictions on "
        "real-world photos may be less reliable."
    )

upload_tab, camera_tab = st.tabs(["Upload an image", "Take a photo"])
with upload_tab:
    uploaded_image = st.file_uploader(
        "Choose a clothing image",
        type=["png", "jpg", "jpeg", "webp"],
    )
with camera_tab:
    camera_image = st.camera_input("Take a clothing photo")

image_file = uploaded_image if uploaded_image is not None else camera_image
if image_file is not None:
    image = Image.open(image_file).copy()
    model_input = prepare_image(image)
    probabilities = model.predict(model_input, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    st.subheader("Prediction")
    image_column, result_column = st.columns([1, 1])
    with image_column:
        st.image(image, caption="Your image", use_container_width=True)
    with result_column:
        st.metric("Predicted category", class_names[predicted_index])
        st.metric("Model confidence", f"{probabilities[predicted_index]:.1%}")

    probability_table = pd.DataFrame(
        {"Category": class_names, "Confidence": probabilities}
    ).set_index("Category")
    st.subheader("Confidence by category")
    st.bar_chart(probability_table)
