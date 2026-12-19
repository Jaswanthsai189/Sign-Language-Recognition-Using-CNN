
import cv2
import os

label = input("Enter letter label (A-Z): ").upper()

if len(label) != 1 or label < "A" or label > "Z":
    print("Please enter a valid alphabet from A to Z")
    exit()

dataset_path = "dataset/" + label
os.makedirs(dataset_path, exist_ok=True)

cap = cv2.VideoCapture(0)
count = len(os.listdir(dataset_path))

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not detected")
        break

    roi = frame[100:400, 100:400]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))

    cv2.rectangle(frame, (100, 100), (400, 400),
                  (255, 0, 0), 2)

    cv2.imshow("Frame", frame)
    cv2.imshow("ROI", resized)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        cv2.imwrite(
            f"{dataset_path}/{count}.jpg", resized
        )
        count += 1
        print("Saved:", count)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
