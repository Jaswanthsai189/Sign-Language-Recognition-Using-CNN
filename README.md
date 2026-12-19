
# Indian Sign Language Recognition Using CNN

## Project Overview

This project recognizes Indian Sign Language hand gestures using a Convolutional Neural Network (CNN).

It uses a webcam to capture hand gestures, predicts alphabet letters and converts the recognized letters into speech.

## Technologies Used

- Python
- OpenCV
- TensorFlow
- CNN (Convolutional Neural Network)
- NumPy
- pyttsx3

## Project Modules

1. Dataset Collection
2. CNN Model Training
3. Real-Time Gesture Detection
4. Text-to-Speech Conversion

## Project Structure

- collect_dataset.py - Collects hand gesture images.
- train_model.py - Trains the CNN model.
- main.py - Detects gestures and converts text into speech.
- labels.txt - Stores trained alphabet labels.
- model.h5 - Stores the trained model.

## Installation

Install the required libraries:

pip install -r requirements.txt

## How to Run

Step 1: Collect gesture images

python collect_dataset.py

Step 2: Train the CNN model

python train_model.py

Step 3: Run real-time detection

python main.py

## Features

- Real-time hand gesture recognition
- Alphabet prediction
- Sentence formation
- Text-to-speech conversion

## Author

Your Name
## Project Screenshot

![Sign Language Recognition](project-screenshot.png)
