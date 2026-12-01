import cv2 as cv
import numpy as np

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
        for point in approx:
            x, y = point.ravel()
            # test = DrawCircle(test, x, y)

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
        warpedCards.append(warped)

        (h,s,v) = cv.split(warped)
        v[:] = 100
        warped = cv.merge((v,v,s))

        warpedbw = cv.cvtColor(warped, cv.COLOR_HSV2BGR)
        warpedbw = cv.cvtColor(warpedbw, cv.COLOR_BGR2GRAY)

        # warpedbw = T(warpedbw,r1,s1,r2,s2)

        ret, threshold = cv.threshold(warpedbw, 150, 255, cv.THRESH_BINARY_INV) 
        warpedCardsBW.append(threshold)
    

    for i, card in enumerate(warpedCards):
        cv.imshow(f'Warped Card {i+1}', card)
    for i,card in enumerate(warpedCardsBW):
        cv.imshow(f'Threshold {i+1}',card)
        crop = card[0:30,0:15]
        cv.imshow(f'Cropped {i+1}',crop)


# Display the original and mask images
cv.imshow('Original with Circles', test)
cv.imshow('Mask', maskinv1)
cv.waitKey(0)
cv.destroyAllWindows()
