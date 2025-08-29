# save_model.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
import numpy as np

# Dummy model with shape (64, 64, 3) input
model = Sequential([
    Input(shape=(64, 64, 3)),
    Flatten(),
    Dense(26, activation='softmax')  # 26 letters A-Z
])

# Save it
model.save("dummy_model.h5")
print("Dummy model saved.")
