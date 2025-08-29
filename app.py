# app.py
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
import tensorflow as tf
from utils.hand_utils import extract_hand_landmarks

# Load model
model = tf.keras.models.load_model("sign_language_mlp1_model.h5")
labels = [chr(i) for i in range(65, 91)]  # A-Z

class VideoTransformer(VideoTransformerBase):
    def transform(self, frame):
        # Example: convert to grayscale
        import cv2
        img = frame.to_ndarray(format="bgr24")
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

st.title("🤟 Indian Sign Language Recognition")
st.markdown("Show a sign to the webcam and get the predicted letter!")


st.write("Show a sign to the webcam and get the predicted letter!")

webrtc_streamer(key="example", video_transformer_factory=VideoTransformer)


# Start webcam
run = st.checkbox("Start Webcam")
frame_window = st.image([])

cap = None

if run:
    cap = cv2.VideoCapture(1)
    while run:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        landmarks = extract_hand_landmarks(frame)

        if landmarks is not None:
            prediction = model.predict(np.expand_dims(landmarks, axis=0))
            class_idx = np.argmax(prediction)
            sign = labels[class_idx]
            prob = np.max(prediction)

            cv2.putText(frame, f"{sign} ({prob:.2f})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        frame_window.image(frame, channels="BGR")

if cap:
    cap.release()
