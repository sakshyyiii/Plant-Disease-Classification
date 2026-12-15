
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
import numpy as np
import json

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Plant Disease Classifier",
    page_icon="🌱",
    layout="centered"
)

# LOAD MODEL
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.keras")

@st.cache_data
def load_class_names():
    with open("class_names.json", "r") as f:
        return json.load(f)

model = load_model()
class_names = load_class_names()

# TITLE
st.title("🌱 Plant Disease Classifier")

st.write(
    "Upload a plant leaf image to identify its "
    "most likely disease using MobileNetV2."
)

# IMAGE UPLOAD
uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Leaf",
            use_container_width=True
        )

        # PREPROCESSING
        image_resized = image.resize((224, 224))
        img_array = np.array(image_resized)

        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            img_array.astype(np.float32)
        )

        img_array = np.expand_dims(img_array, axis=0)

        # PREDICTION
        predictions = model.predict(img_array, verbose=0)[0]

        top_3_indices = np.argsort(predictions)[-3:][::-1]

        predicted_index = top_3_indices[0]
        predicted_class = class_names[predicted_index]
        raw_score = predictions[predicted_index] * 100

        # MAIN RESULT
        st.subheader("🔍 Prediction")

        st.success(
            f"Predicted Disease: {predicted_class.replace('__', ' ').replace('_', ' ')}"
        )

        st.metric("Raw Model Score", f"{raw_score:.2f}%")

        # TOP 3 RESULTS
        st.subheader("📊 Top 3 Predictions")

        for rank, index in enumerate(top_3_indices, start=1):

            disease = class_names[index]
            disease = disease.replace("__", " ").replace("_", " ")

            score = predictions[index] * 100

            st.write(f"**{rank}. {disease}**")

            st.progress(float(predictions[index]))
            st.caption(f"Raw model score: {score:.2f}%")

        # DISCLAIMER
        st.warning(
            "This model recognizes 15 PlantVillage classes. "
            "Predictions on unfamiliar images may be unreliable. "
            "Do not use this result as a substitute for expert diagnosis."
        )

        st.caption(
            "Model scores are raw Softmax outputs, not calibrated probabilities."
        )

    except (UnidentifiedImageError, OSError):
        st.error("Unable to read this image. Please upload a valid image.")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
