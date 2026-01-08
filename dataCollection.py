import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math

cap = cv2.VideoCapture(1)
detector = HandDetector(maxHands=2)
# classifier = Classifier("./Model/keras_model.h5", "./Model/labels.txt")

from cvzone.ClassificationModule import Classifier

from cvzone.ClassificationModule import Classifier

# New paths for the model and labels files
model_path = "keras_model.h5"
labels_path = "labels.txt"

# Step 1: Load Model
def load_model(model_path):
    """
    Load the pre-trained model from the HDF5 file.
    Args:
        model_path (str): Path to the HDF5 file containing the model.
    Returns:
        object: Pre-trained model loaded from the HDF5 file.
    """
    from keras.models import load_model
    model = load_model(model_path)
    return model

# Step 2: Load Labels
def load_labels(labels_path):
    """
    Load the labels from the text file.
    Args:
        labels_path (str): Path to the text file containing the labels.
    Returns:
        list: List of labels.
    """
    with open(labels_path, 'r') as file:
        labels = file.read().splitlines()
    return labels

# Step 3: Instantiate Classifier
def create_classifier(model_path, labels_path):
    """
    Create the Classifier object using the loaded model and labels.
    Args:
        model_path (str): Path to the HDF5 file containing the model.
        labels_path (str): Path to the text file containing the labels.
    Returns:
        object: Classifier object.
    """
    model = load_model(model_path)
    labels = load_labels(labels_path)
    classifier = Classifier(model, labels)
    return classifier

# Usage:
classifier = create_classifier(model_path, labels_path)


offset = 20
imgSize = 300

counter = 0

labels = ["A", "B", "C","Hello","Thank_you"]

while True:
    success, img = cap.read()
    imgOutput = img.copy()
    hands, img = detector.findHands(img)
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]

        imgCropShape = imgCrop.shape

        aspectRatio = h / w

        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            imgResizeShape = imgResize.shape
            wGap = math.ceil((imgSize - wCal) / 2)
            imgWhite[:, wGap:wCal + wGap] = imgResize
            prediction, index = classifier.getPrediction(imgWhite, draw=False)
            print(prediction, index)

        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            imgResizeShape = imgResize.shape
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap:hCal + hGap, :] = imgResize
            prediction, index = classifier.getPrediction(imgWhite, draw=False)

        cv2.rectangle(imgOutput, (x - offset, y - offset-50),
                      (x - offset+160, y - offset-50+50), (0, 0, 0), cv2.FILLED)
        cv2.putText(imgOutput, labels[index], (x, y -26), cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
        cv2.rectangle(imgOutput, (x-offset, y-offset),
                      (x + w+offset, y + h+offset), (0, 0, 0), 3)


        # cv2.imshow("ImageCrop", imgCrop)
        # cv2.imshow("ImageWhite", imgWhite)
    key = cv2.waitKey(1)
    if key == ord("q"):
        break
    cv2.imshow("Image", imgOutput)
    cv2.waitKey(1)