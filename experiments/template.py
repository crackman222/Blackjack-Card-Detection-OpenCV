import cv2 as cv
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

def DrawCircle(image, x, y):
    center_coor = (x, y)
    radius = 5
    color = (20, 0, 0)
    thickness = 2
    image = cv.circle(image, center_coor, radius, color, thickness)
    return image

def T(r, r1, s1, r2, s2):
    s = np.zeros_like(r, dtype=np.uint8)
    
    cond = (r > 0) & (r < r1)
    cond1 = (r >= r1) & (r < r2)
    cond2 = (r >= r2) & (r <= 255)

    s[cond] = (s1 / r1 * r[cond]).astype(np.uint8)
    s[cond1] = ((s2 - s1) / (r2 - r1) * (r[cond1] - r1) + s1).astype(np.uint8)
    s[cond2] = ((255 - s2) / (255 - r2) * (r[cond2] - r2) + s2).astype(np.uint8)
    
    return s

r1 = 80
s1 = 0
r2 = 200
s2 = 255

# Load the trained model
model = load_model('card_classifier_new.h5')

# Define card class names (replace with actual class names used during training)
# card_labels = ['2C', '2D', '2H', '2S', 
#                 '3C', '3D', '3H', '3S',
#                 '4C', '4D', '4H', '4S',
#                 '5C', '5D', '5H', '5S',
#                 '6C', '6D', '6H', '6S',
#                 '7C', '7D', '7H', '7S',
#                 '8C', '8D', '8H', '8S',
#                 '9C', '9D', '9H', '9S',
#                 '10C', '10D', '10H', '10S',
#                 'AC', 'AD', 'AH', 'AS',
#                 'JC', 'JD', 'JH', 'JS',
#                 'KC', 'KD', 'KH', 'KS',
#                 'QC', 'QD', 'QH', 'QS']  
card_labels = ['AC', 'AD', 'AH', 'AS', 
                '8C', '8D', '8H', '8S',
                '5C', '5D', '5H', '5S',
                '4C', '4D', '4H', '4S',
                'JC', 'JD', 'JH', 'JS',
                'JOKER',
                'KC', 'KD', 'KH', 'KS',
                '9C', '9D', '9H', '9S',
                'QC', 'QD', 'QH', 'QS',
                '6C', '6D', '6H', '6S',
                '7C', '7D', '7H', '7S'
                '10C', '10D', '10H', '10S',
                '3C', '3D', '3H', '3S',
                '2C', '2D', '2H', '2S']  

cap = cv.VideoCapture(1)

lower = np.array([60-20, 100, 50])  
upper = np.array([60+20, 255, 255])
kernel = np.ones((7,7), np.uint8)

test = cv.imread("samples/homographytest.jpg", cv.IMREAD_COLOR)
test = cv.resize(test, (0, 0), fx=0.3, fy=0.3)

testhsv = cv.cvtColor(test, cv.COLOR_BGR2HSV)
mask1 = cv.inRange(testhsv, lower, upper)
maskinv1 = cv.bitwise_not(mask1)

mask1 = cv.erode(mask1,kernel,iterations=8)
mask1 = cv.dilate(mask1,kernel,iterations=8)

contours, _ = cv.findContours(maskinv1, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

warpedCards = []
warpedCardsBW = []

for contour in contours:
    epsilon = 0.02 * cv.arcLength(contour, True)
    approx = cv.approxPolyDP(contour, epsilon, True)

    if len(approx) == 4:  
        pts = approx.reshape(4, 2)
        rect = np.zeros((4, 2), dtype="float32")

        sum = pts.sum(axis=1)
        rect[0] = pts[np.argmin(sum)]
        rect[2] = pts[np.argmax(sum)]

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
        
        warped = cv.warpPerspective(test, M, (maxWidth, maxHeight))
        warped = cv.resize(warped, (200,200))
        warpedCards.append(warped)

        (h,s,v) = cv.split(warped)
        v[:] = 100
        warped = cv.merge((v,v,s))

        warpedbw = cv.cvtColor(warped, cv.COLOR_HSV2BGR)
        warpedbw = cv.cvtColor(warpedbw, cv.COLOR_BGR2GRAY)

        ret, threshold = cv.threshold(warpedbw, 150, 255, cv.THRESH_BINARY_INV) 
        warpedCardsBW.append(threshold)

# Classification of detected cards
for i, card in enumerate(warpedCards):
    # Resize the card to match the input size of the model (224x224)
    card_resized = cv.resize(card, (224, 224))

    # Convert the card image to a format suitable for the model
    card_array = image.img_to_array(card_resized)  # Convert image to array
    card_array = np.expand_dims(card_array, axis=0)  # Add batch dimension
    card_array = card_array / 255.0  # Normalize to [0, 1] range

    # Predict the class of the card
    prediction = model.predict(card_array)

    # Check the shape of the prediction
    print(f"Prediction shape for card {i+1}: {prediction.shape}")

    # Ensure the prediction array has values before accessing the predicted class index
    if prediction.size > 0:
        # Get the index of the class with the highest probability
        predicted_class_index = np.argmax(prediction, axis=1)[0]
        print(f"Predicted class index for card {i+1}: {predicted_class_index}")
        
        # Ensure predicted_class_index is within the valid range
        if 0 <= predicted_class_index < len(card_labels):
            predicted_class = card_labels[predicted_class_index]  # Get the class label
        else:
            predicted_class = "Unknown"  # Handle case where index is out of range
            print(f"Prediction index {predicted_class_index} is out of range.")
    else:
        predicted_class = "Unknown"  # Default class if prediction is invalid

    # Display the predicted class on the image
    cv.putText(card, predicted_class, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

    # Show the image with the predicted class
    cv.imshow(f'Predicted Card {i+1}: {predicted_class}', card)

# Display the original and mask images
cv.imshow('Original with Circles', test)
# cv.imshow('Mask', maskinv1)
cv.waitKey(0)
cv.destroyAllWindows()
