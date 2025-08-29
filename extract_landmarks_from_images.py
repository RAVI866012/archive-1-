import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# Paths
DATASET_PATH = "ISL_Dataset"
OUTPUT_X = "X_landmarks.npy"
OUTPUT_Y = "y_labels.npy"

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)

# Storage
X_data = []
y_data = []

# Label map A-Z -> 0-25
label_map = {chr(i + 65): i for i in range(26)}  # {'A': 0, 'B': 1, ..., 'Z': 25}

def extract_hand_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        landmarks = []
        for lm in hand.landmark:
            landmarks.extend([lm.x, lm.y])  # Only x and y
        return landmarks
    else:
        return None

# Loop through each class folder
for label in tqdm(os.listdir(DATASET_PATH)):
    class_dir = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(class_dir):
        continue

    for img_file in os.listdir(class_dir):
        if not img_file.endswith(".jpg"):
            continue

        img_path = os.path.join(class_dir, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        landmarks = extract_hand_landmarks(img)
        if landmarks and len(landmarks) == 42:  # 21 points × (x, y)
            X_data.append(landmarks)
            y_data.append(label_map[label.upper()])

# Convert to numpy arrays
X_data = np.array(X_data)
y_data = np.array(y_data)

print(f"Saved {len(X_data)} samples.")
np.save(OUTPUT_X, X_data)
np.save(OUTPUT_Y, y_data)
