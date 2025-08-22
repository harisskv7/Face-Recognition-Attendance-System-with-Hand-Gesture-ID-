
import cv2
import mediapipe as mp
import os
import time
import csv

# Setup
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

def detect_hand_number(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            finger_tips = [8, 12, 16, 20]
            thumb_tip = 4
            landmarks = handLms.landmark

            count = 0
            if landmarks[thumb_tip].x < landmarks[thumb_tip - 1].x:
                count += 1
            for tip in finger_tips:
                if landmarks[tip].y < landmarks[tip - 2].y:
                    count += 1
            return count
    return -1

print("✋ Show your hand with fingers as ID (e.g., 2 fingers = ID 2)...")

user_id = -1
start_time = time.time()
while time.time() - start_time < 10:
    success, frame = cap.read()
    if not success:
        break
    id_detected = detect_hand_number(frame)
    if id_detected > 0:
        user_id = id_detected
        break
    cv2.putText(frame, "Show hand sign (1-10)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.imshow("Hand ID Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

if user_id == -1:
    print("❌ Failed to detect hand sign ID.")
    exit()

name = input(f"Enter your name for ID {user_id}: ").strip()
folder = "dataset"
os.makedirs(folder, exist_ok=True)

# Save name to names.csv
with open("names.csv", "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([user_id, name])

cap = cv2.VideoCapture(0)
print("📸 Capturing images from multiple angles...")

count = 0
while count < 60:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        path = os.path.join(folder, f"{user_id}_{count}.jpg")
        cv2.imwrite(path, roi)
        count += 1
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Capturing Faces", frame)
    if cv2.waitKey(1) & 0xFF == ord('q') or count >= 60:
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Captured {count} images for ID {user_id}")
