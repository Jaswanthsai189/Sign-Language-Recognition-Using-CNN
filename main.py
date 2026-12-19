

import cv2
import numpy as np
import pyttsx3
import time

from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model.h5")

# Load alphabet labels
with open("labels.txt", "r") as f:
    labels = f.read().splitlines()

# Initialize speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# Open webcam
cap = cv2.VideoCapture(0)

sentence = ""
last_letter = ""
stable_count = 0
last_added_time = 0

CONFIDENCE_THRESHOLD = 0.80
STABLE_FRAMES = 8
LETTER_DELAY = 1.0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not detected")
        break

    roi = frame[100:400, 100:400]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))

    normalized = resized.astype("float32") / 255.0

    reshaped = np.reshape(
        normalized, (1, 64, 64, 1)
    )

    prediction = model.predict(reshaped, verbose=0)

    class_id = np.argmax(prediction)
    confidence = float(prediction[0][class_id])

    predicted_letter = labels[class_id]

    if confidence >= CONFIDENCE_THRESHOLD:

        if predicted_letter == last_letter:
            stable_count += 1
        else:
            last_letter = predicted_letter
            stable_count = 1

        if (stable_count >= STABLE_FRAMES
                and time.time() - last_added_time >= LETTER_DELAY):

            sentence += predicted_letter
            last_added_time = time.time()
            stable_count = 0

    else:
        last_letter = ""
        stable_count = 0

    # Display predicted letter
    cv2.putText(
        frame,
        "Letter: " + predicted_letter,
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display confidence
    cv2.putText(
        frame,
        "Confidence: " + str(round(confidence * 100, 1)) + "%",
        (50, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # Display sentence
    cv2.putText(
        frame,
        "Sentence: " + sentence,
        (50, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Draw hand detection area
    cv2.rectangle(
        frame,
        (100, 100),
        (400, 400),
        (255, 0, 0),
        2
    )

    cv2.imshow("ISL Detection", frame)

    # Speak sentence after 3 seconds without a new letter
    if sentence and time.time() - last_added_time > 3:
        print("Recognized:", sentence)
        engine.say(sentence)
        engine.runAndWait()
        sentence = ""

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
