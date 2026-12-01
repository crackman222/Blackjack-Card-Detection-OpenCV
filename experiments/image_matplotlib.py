import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

cam = cv.VideoCapture(0)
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
open_windows=[]

while True:
    ret, image = cam.read()
    if not ret:
        print("Error in retrieving frame")
        break

    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    maskinv = cv.bitwise_not(mask)
    
    mask = cv.erode(mask,kernel,iterations=8)
    mask = cv.dilate(mask,kernel,iterations=8)

    contours, _ = cv.findContours(maskinv, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    warpedCards = [ ]

    for contour in contours:
    
        epsilon = 0.02 * cv.arcLength(contour, True)
        approx = cv.approxPolyDP(contour, epsilon, True)

        if len(approx) == 4:  
            for point in approx:
                x, y = point.ravel()
                image = DrawCircle(image, x, y)

            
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

            warpedCards.append(warped)
            
            
            # cv.imshow('Warped Card', warped)
            # cv.waitKey(500)  

    for i, card in enumerate(warpedCards):
        cv.imshow(f'Warped Card {i+1}', card)
        


    cv.imshow('Original with Circles', image)
    cv.imshow('Mask', maskinv)
    if cv.waitKey(1) == ord('q'):
        break


cv.waitKey(0)
cv.destroyAllWindows()
