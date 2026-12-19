
import numpy as np
import cv2
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Flatten, Dense
)
from tensorflow.keras.utils import to_categorical

print("Starting CNN training...")

data = []
labels = []

dataset_path = "dataset"

letters = sorted(
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
)

print("Letters found:", letters)

if not letters:
    print("No dataset found. Collect images first.")
    exit()

for idx, letter in enumerate(letters):

    folder = os.path.join(dataset_path, letter)
    count = 0

    for img_name in os.listdir(folder):

        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path, 0)

        if img is None:
            continue

        img = cv2.resize(img, (64, 64))

        data.append(img)
        labels.append(idx)
        count += 1

    print(letter, "images:", count)

if len(data) == 0:
    print("No valid images found.")
    exit()

print("Total images:", len(data))

data = np.array(data).reshape(-1, 64, 64, 1) / 255.0

labels = to_categorical(labels, num_classes=len(letters))

model = Sequential([
    Input(shape=(64, 64, 1)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(letters), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Starting model training...")

model.fit(data, labels, epochs=10)

print("Saving model...")

model.save("model.h5")

with open("labels.txt", "w") as f:
    f.write("\n".join(letters))

print("Model training complete!")
print("Model saved as model.h5")

