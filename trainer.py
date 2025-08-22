
import cv2
import numpy as np
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
faces = []
labels = []

for filename in os.listdir("dataset"):
    if filename.endswith(".jpg"):
        path = os.path.join("dataset", filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        label = int(filename.split("_")[0])
        faces.append(img)
        labels.append(label)

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")
print("✅ Model trained and saved as trainer.yml")
