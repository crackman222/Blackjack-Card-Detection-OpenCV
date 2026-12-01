import cv2 as cv
import numpy as np
import random
import pygame
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

pygame.init()

screen = pygame.display.set_mode((800, 600))
pygame.display.set_caption("Game")
font = pygame.font.Font(None, 36)

model = load_model('models/card_classifier_new.h5')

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

card_values = {
    '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
    'J': 10, 'Q': 10, 'K': 10, 'A': 11, 'JOKER': 0
}

CARD_WIDTH, CARD_HEIGHT = 100, 150

deck = card_labels.copy()
random.shuffle(deck)

player_value = 0
dealer_value = 0
result=""
player_turn=True

GREEN = (34, 139, 34)

# Initialize webcam
cam = cv.VideoCapture(0)
if not cam.isOpened():
    print("Error opening camera")
    exit()

# def DrawCircle(image, x, y):
#     center_coor = (x, y)
#     radius = 5
#     color = (20, 0, 0)
#     thickness = 2
#     image = cv.circle(image, center_coor, radius, color, thickness)
#     return image

def draw():
    draw = deck.pop()
    rank = draw[:-1]
    value = card_values.get(rank, 0)
    return value

def dealer_turn():
    global dealer_value, player_value, result

    print("Dealer's turn...")
    while dealer_value < player_value and dealer_value <= 21:
        dealer_value += draw()
        print(f"Dealer hits! Dealer value: {dealer_value}")
        if dealer_value > 21:
            print("Dealer busts!")
            break


    if dealer_value > 21:
        print("Player wins! Dealer busted.")
        result = "Player wins! Dealer busted."
    elif dealer_value > player_value:
        print(f"Dealer wins with {dealer_value} against {player_value}!")
        result = f"Dealer wins with {dealer_value} against {player_value}"
    elif dealer_value < player_value:
        print(f"Player wins with {player_value} against {dealer_value}!")
        result = f"Player wins with {player_value} against {dealer_value}"
    else:
        print(f"It's a tie !")
        result = "It's a tie"

def calculate_score(hand):
    score = sum(card['value'] for card in hand)
    # Adjust for aces if score > 21
    aces = sum(1 for card in hand if card['rank'] == 'A')
    while score > 21 and aces:
        score -= 10
        aces -= 1
    return score


dealer_value = draw()

lower = np.array([60-20, 100, 50])  
upper = np.array([60+20, 255, 255])

kernel = np.ones((7,7), np.uint8)

while True:
    ret, image = cam.read()
    if not ret:
        print("Error in retrieving frame")
        break
    # game
    screen.fill((34, 139, 34))
    # cards
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    maskinv = cv.bitwise_not(mask)

    mask = cv.erode(mask, kernel, iterations=8)
    mask = cv.dilate(mask, kernel, iterations=8)

    contours, _ = cv.findContours(maskinv, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        largest_contour = max(contours, key=cv.contourArea)

        epsilon = 0.02 * cv.arcLength(largest_contour, True)
        approx = cv.approxPolyDP(largest_contour, epsilon, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")

            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]  
            rect[2] = pts[np.argmax(s)]  
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]  
            rect[3] = pts[np.argmax(diff)]  

           
            (tl, tr, br, bl) = rect
            rect = np.array([tl, tr, br, bl], dtype="float32")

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

            if maxWidth > maxHeight:
                warped = cv.rotate(warped, cv.ROTATE_90_COUNTERCLOCKWISE)

            warped_resized = cv.resize(warped, (224, 224))

            card_array = img_to_array(warped_resized)
            card_array = np.expand_dims(card_array, axis=0)
            card_array = card_array / 255.0

            prediction = model.predict(card_array)
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            predicted_class = card_labels[predicted_class_index]

            cv.putText(image, f'{predicted_class}', (int(tl[0]), int(tl[1]) - 10), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)
            warped = cv.resize(warped, (300,400))

            card_rank = predicted_class[:-1]
            card_value = card_values.get(card_rank, 0)
            print(f"extracted rank : {card_rank}")
            print(f"'{card_rank}' : {card_values.get(card_rank,'not found')}")
            # print(f"Prediction Array: {prediction}")
            print(f"Predicted Class Index: {predicted_class_index}")

            # cv.imshow('Warped Card', warped)

    cv.putText(image, f'player value: {player_value}', (50, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv.putText(image, f'dealer value: {dealer_value}', (50+300,50+400), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    if result:
        cv.putText(image, result, (50,200), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv.imshow('Original', image)


    key = cv.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('h'):
        if player_turn == True:
            player_value += card_value
            print(f"Hit! Added {card_value}. player value: {player_value}")
    elif key == ord ('r'):
        player_value = 0
        dealer_value = draw()
        result = ""
        player_turn = True
        print("Value reset")
    elif key == ord('s'):
        player_turn = False
        dealer_turn()

cam.release()
cv.destroyAllWindows()

