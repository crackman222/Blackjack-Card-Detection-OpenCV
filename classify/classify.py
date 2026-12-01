import cv2 as cv
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load the trained model
model = load_model('models/card_classifier_new.h5')

# Define card class names
card_labels = ['AC', 'AD', 'AH', 'AS', 
                '8C', '8D', '8H', '8S',
                '5C', '5D', '5H', '5S',
                '4C', '4D', '4H', '4S',
                'JC', 'JD', 'JH', 'JS',
                'JOKER',
                'KC', 'KD', 'KH', 'KS',
                '9C', '9D', '9H', '9S',
                'QC', 'QD', 'QH', 'QS',
                '7C', '7D', '7H', '7S',
                '6C', '6D', '6H', '6S',
                '10C', '10D', '10H', '10S',
                '3C', '3D', '3H', '3S',
                '2C', '2D', '2H', '2S']  

# Initialize webcam
cam = cv.VideoCapture(2)
if not cam.isOpened():
    print("Error opening camera")
    exit()

def DrawCircle(image, x, y):
    center_coor = (x, y)
    radius = 5
    color = (20, 0, 0)
    thickness = 2
    image = cv.circle(image, center_coor, radius, color, thickness)
    return image

lower = np.array([60-20, 100, 50])  
upper = np.array([60+20, 255, 255])

kernel = np.ones((7,7), np.uint8)

# open_windows = []
while True:
    ret, image = cam.read()
    if not ret:
        print("Error in retrieving frame")
        break

    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    maskinv = cv.bitwise_not(mask)
    
    mask = cv.erode(mask, kernel, iterations=8)
    mask = cv.dilate(mask, kernel, iterations=8)

    contours, _ = cv.findContours(maskinv, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    warpedCards = []
    

    for contour in contours:
        epsilon = 0.02 * cv.arcLength(contour, True)
        approx = cv.approxPolyDP(contour, epsilon, True)

        if len(approx) == 4:  # This assumes the detected contour is a quadrilateral (card)
            detected_cards = True  # Card detected
            # for point in approx:
            #     x, y = point.ravel()
            #     image = DrawCircle(image, x, y)

            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")

            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]

            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]

            (tl, tr, br, bl) = rect
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = max(int(heightA), int(heightB))

            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]
            ], dtype="float32")

            M = cv.getPerspectiveTransform(rect, dst)
            warped = cv.warpPerspective(image, M, (maxWidth, maxHeight))

            warped = cv.resize(warped, (224,224))
            warpedCards.append(warped)

            card_array = img_to_array(warped)  
            card_array = np.expand_dims(card_array, axis=0)  
            card_array = card_array / 255.0  

            prediction = model.predict(card_array)
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            predicted_class = card_labels[predicted_class_index]

            cv.putText(image, f'{predicted_class}', (int(tl[0]), int(tl[1]) - 10), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

    # if not detected_cards:
    #     for i in range(len(card_labels)):
    #         cv.destroyWindow(f'Predicted Card {i+1}')

    # if detected_cards:
    #     for i, card in enumerate(warpedCards):
    #         cv.imshow(f'Predicted Card {i+1}: {predicted_class}', card)

    # if len(warpedCards)==0:
    #     for i in open_windows:
    #         cv.destroyWindow(i)
    #     open_windows.clear()
    # else: 
    #     for i, card in enumerate(warpedCards):
    #         window_name = f'Warped Card {i+1}'
    #         cv.imshow(window_name, card)
    #         if window_name not in open_windows:
    #             open_windows.append(window_name)
    #     current_windows = [f'Warped Card {i+1}' for i in range(len(warpedCards))]
    #     for window in open_windows[:]:
    #         if window not in current_windows:
    #             cv.destroyWindow(window)
    #             open_windows.remove(window)

    cv.imshow('Original', image)

    if cv.waitKey(1) == ord('q'):
        break

cam.release()
cv.destroyAllWindows()
