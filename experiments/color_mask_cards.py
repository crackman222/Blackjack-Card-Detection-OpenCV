import cv2 as cv
import numpy as np

# Open webcam
cam = cv.VideoCapture(1)
if not cam.isOpened():
    print("Error opening camera")
    exit()

def Masking(image, lower, upper):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    foreground = cv.bitwise_and(image, image, mask=mask)
    return foreground

test = cv.imread("samples/testcards.jpg", cv.IMREAD_COLOR)
test = cv.resize(test, (0, 0), fx=0.3, fy=0.3)

lower = np.array([60 - 10, 100, 50])
upper = np.array([60 + 10, 255, 255])

testhsv = cv.cvtColor(test, cv.COLOR_BGR2HSV)
mask1 = cv.inRange(testhsv, lower, upper)
maskinv1 = cv.bitwise_not(mask1)

# Morphology kernel
kernel = np.ones((5, 5), np.uint8)

# Define size thresholds
min_size = 100  # Minimum pixel area
max_size = 5000  # Maximum pixel area

while True:
    # Capture frame-by-frame
    ret, image = cam.read()
    if not ret:
        print("Error in retrieving frame")
        break

    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)

    # Apply Erosion and Dilation for noise reduction
    mask = cv.erode(mask, kernel, iterations=1)
    mask = cv.dilate(mask, kernel, iterations=1)
    
    maskinv = cv.bitwise_not(mask)
    foreground = cv.bitwise_and(image, image, mask=maskinv)

    # Label the connected components in the inverted mask
    totallabels, labels, stats, centroids = cv.connectedComponentsWithStats(maskinv1, 8)
    
    # Filter labels by size
    filtered_labels = np.zeros_like(labels, dtype=np.uint8)
    for i in range(1, totallabels):  # Start from 1 to ignore the background label (0)
        area = stats[i, cv.CC_STAT_AREA]
        if min_size <= area <= max_size:
            filtered_labels[labels == i] = 255  # Keep components within size range

    # Color map for the selected components
    randcolors = np.random.randint(0, 255, size=(totallabels, 3), dtype=np.uint8)
    randcolors[0] = [0, 0, 0]  # Background is black
    coloredlabel = randcolors[labels] * (filtered_labels[..., None] // 255)

    print("Filtered labels based on size:", np.sum(filtered_labels > 0))
    
    # Display windows
    cv.imshow('frame', image)
    cv.imshow('removeBG', foreground)
    cv.imshow('colored labels', coloredlabel)

    # Press 'q' to exit
    if cv.waitKey(1) == ord('q'):
        break

# Release the camera and close all OpenCV windows
cam.release()
cv.destroyAllWindows()
