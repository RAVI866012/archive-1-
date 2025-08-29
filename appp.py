import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Load the dummy model
model = tf.keras.models.load_model("sign_language_mlp1_model.h5")

# Set title
st.set_page_config(page_title="ISL Recognition")
st.markdown(
    """
    <h1 style='text-align: center;'>🤟 Indian Sign Language Recognition</h1>
    <h4 style='text-align: center;'>Show a sign to the webcam and get the predicted letter!</h4>
    """,
    unsafe_allow_html=True
)

# Webcam start
start_webcam = st.checkbox("📷 Start Webcam")

# Label map (A-Z)
labels = [chr(i) for i in range(65, 91)]  # A-Z

# Preprocess function (flatten to match the model's expected input)
def preprocess(frame):
    img = cv2.resize(frame, (64, 64))  # Resize image to match the model input size
    img = img / 255.0  # Normalize the image
    img = img.flatten()  # Flatten the image into a 1D array (12288 values)
    img = img[:42]  # Take the first 42 features (this step is optional, depending on your model)
    return np.expand_dims(img, axis=0)  # Add batch dimension

def show_webcam():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Could not open webcam.")
        return

    st.info("Webcam is active. Show a sign!")

    while True:
        ret, frame = cap.read()
        if not ret:
            st.warning("Failed to grab frame.")
            break

        # Flip the frame horizontally (for mirror effect)
        frame = cv2.flip(frame, 1)

        # Preprocess the frame
        processed = preprocess(frame)

        # Make prediction
        prediction = model.predict(processed)
        predicted_class = labels[np.argmax(prediction)]

        # Convert BGR to RGB for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Display the image
        st.image(frame_rgb, channels="RGB", caption=f"Predicted: {predicted_class}")
        
        # Break the loop if the user stops the webcam
        if not start_webcam:
            break

    cap.release()

if start_webcam:
    show_webcam()
