import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image, ImageOps
import numpy as np

# ----------------------------
# Load the trained model
# ----------------------------
model = load_model("face_mask_Detection_cnn_model.h5")
classes = ["mask_weared_incorrect", "with_mask", "without_mask"]

# ----------------------------
# Streamlit App
# ----------------------------
st.title("Face Mask Detection App 😷")
st.write("Upload an image, and the model will predict if the person is wearing a mask correctly, incorrectly, or not wearing one.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and preprocess image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)  # ✅ fixed

    # Resize and normalize (fixed ANTIALIAS issue)
    img = ImageOps.fit(image, (150, 150), Image.Resampling.LANCZOS)  # ✅ fixed
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    confidence = prediction[0][class_idx]
    predicted_class = classes[class_idx]

    # Display result
    st.success(f"Prediction: **{predicted_class}** with confidence **{confidence*100:.2f}%**")
