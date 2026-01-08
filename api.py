from flask import Flask, request, jsonify
import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier

app = Flask(__name__)

# Initialize HandDetector and Classifier
detector = HandDetector(maxHands=2)
classifier = Classifier("keras_model.h5", "labels.txt")
# classifier = Classifier("Model/labels.txt")

# Constants
offset = 20
imgSize = 300
labels = ["A", "B", "C", "Hello", "Thank-you"]

# Function to process image and perform gesture recognition
def process_image(img):
    global detector, classifier, offset, imgSize, labels
    
    # Perform hand detection
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Prepare cropped hand image
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]

        # Resize and process hand image
        aspectRatio = h / w
        if aspectRatio > 1:
            k = imgSize / h
            wCal = int(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = (imgSize - wCal) // 2
            imgWhite[:, wGap:wCal + wGap] = imgResize
        else:
            k = imgSize / w
            hCal = int(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = (imgSize - hCal) // 2
            imgWhite[hGap:hCal + hGap, :] = imgResize

        # Get gesture prediction
        probabilities, index = classifier.getPrediction(imgWhite, draw=False)
        gesture = labels[index]
        
        return gesture, probabilities[index]

# API endpoint for processing image
@app.route('/process-image', methods=['POST'])
def process_image_route():
    try:
        # Get the Blob data from the request
        blob_data = request.get_data()

        # Decode the Blob data into an image format (e.g., BGR)
        nparr = np.frombuffer(blob_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Print message when a frame is received
        print("Received frame for processing...")

        # Perform image processing and gesture recognition
        gesture, probability = process_image(img)

        # Print gesture label and probability
        print("Predicted gesture:", gesture)
        # print("Probability:", probability)

        # Print message based on recognized gesture

        # Print message when processing is complete
        print("Image processing complete.")

        # Return the gesture as the response
        return jsonify({'textResponse': gesture}), 200
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return jsonify({'error': 'Failed to process image'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
