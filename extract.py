import cv2
import mediapipe as mp
import os
import csv

# Setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Define the output CSV
output_file = 'sign_language_features.csv'

# Create the CSV file and write the header
with open(output_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    header = [f'{i}_{axis}' for i in range(42) for axis in ['x', 'y', 'z']] + ['label']
    writer.writerow(header)

# Folder containing ISL images, e.g., structure: dataset/A/img1.jpg, dataset/B/img2.jpg, ...
dataset_path = 'ISL_Dataset'  # Modify this path

# Loop through each label (A-Z)
for label in os.listdir(dataset_path):
    label_path = os.path.join(dataset_path, label)
    if not os.path.isdir(label_path):
        continue

    for img_file in os.listdir(label_path):
        img_path = os.path.join(label_path, img_file)
        image = cv2.imread(img_path)
        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        row = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])

        # Pad with zeros if only one hand is detected
        if len(row) < 63:  # 21 landmarks * 3 = 63 per hand, so 126 total for 2 hands
            row += [0.0] * (63 - len(row))

        if len(row) == 63:
            row += [0.0] * 63  # Ensure full 126 values for 2 hands

        if len(row) == 126:  # Now 2 hands detected (or padded), 42 points (x, y, z)
            with open(output_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row + [label])  # Append label at end

print(f"Features extracted and saved to {output_file}")
