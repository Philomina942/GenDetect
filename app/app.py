
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from model import load_model
from preprocessing import preprocess_image


# Page configuration
st.set_page_config(
    page_title="GenDetect",
    page_icon="🔍",
    layout="centered"
)


# Load trained model only once
@st.cache_resource
def get_model():
    return load_model()


model = get_model()


# Application title
st.title("🔍 GenDetect")

st.subheader("AI-Generated Image Detection")

st.write(
    "Upload an image to check whether it is predicted "
    "to be AI-generated (FAKE) or authentic (REAL)."
)


# Image uploader
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# Image analysis
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Image selected for analysis",
        use_container_width=True
    )

    if st.button("Analyze Image"):

        with st.spinner("Analyzing image..."):

            # Preprocessing
            processed_image = preprocess_image(image)

            # Model prediction
            with torch.no_grad():

                outputs = model(processed_image)

                probabilities = F.softmax(outputs, dim=1)

                confidence, predicted_class = torch.max(
                    probabilities, dim=1
                )

            # Class mapping
            class_names = ["FAKE", "REAL"]

            prediction = class_names[predicted_class.item()]

            confidence_score = confidence.item() * 100

            fake_probability = probabilities[0][0].item() * 100
            real_probability = probabilities[0][1].item() * 100

        # Diagnostic information
        st.subheader("Model Diagnostic Information")

        st.write("Raw model outputs:", outputs.tolist())

        st.write(
            "Prediction probabilities:",
            probabilities.tolist()
        )

        st.write(
            f"FAKE probability: {fake_probability:.2f}%"
        )

        st.write(
            f"REAL probability: {real_probability:.2f}%"
        )

        # Final result
        st.subheader("Detection Result")

        if prediction == "FAKE":

            st.error("Prediction: AI-Generated Image (FAKE)")

        else:

            st.success("Prediction: Real Image (REAL)")

        st.metric(
            label="Model Confidence",
            value=f"{confidence_score:.2f}%"
        )

        st.caption(
            "This is a model prediction, not a guarantee "
            "of image authenticity."
        )
