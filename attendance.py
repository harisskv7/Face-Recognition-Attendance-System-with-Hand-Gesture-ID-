
import cv2
import numpy as np
import csv
import os
from datetime import datetime

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# Load names
names = {}
if os.path.exists("names.csv"):
    with open("names.csv", "r") as f:
        reader = csv.reader(f)
        for row in reader:
            names[int(row[0])] = row[1]

# Attendance log
attendance_file = "attendance.csv"
if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Name", "Time"])

attended = set()
cap = cv2.VideoCapture(0)
print("🎥 Starting camera... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        id_, conf = recognizer.predict(roi)
        if conf < 70:
            name = names.get(id_, f"User{id_}")
            if id_ not in attended:
                attended.add(id_)
                with open(attendance_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([id_, name, datetime.now().strftime("%H:%M:%S")])
                print(f"✅ Marked attendance for: {name} at {datetime.now().strftime('%H:%M:%S')}")
            cv2.putText(frame, name, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
        cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
    cv2.imshow("Attendance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("📁 Attendance session ended.")
