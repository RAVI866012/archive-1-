# utils/hand_utils.py
import mediapipe as mp
import numpy as np
import cv2

mp_hands = mp.solutions.hands

def extract_hand_landmarks(image):
    with mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5) as hands:
        results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0].landmark
            return np.array([[lm.x, lm.y] for lm in landmarks]).flatten()
    return None
