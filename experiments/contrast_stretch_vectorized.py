import cv2 as cv
import numpy as np
import time

prev_frame = 0
new_frame = 0

def T(r, r1, s1, r2, s2):
    s = np.zeros_like(r, dtype=np.uint8)
    
    cond = (r > 0) & (r < r1)
    cond1 = (r >= r1) & (r < r2)
    cond2 = (r >= r2) & (r <= 255)

    s[cond] = (s1 / r1 * r[cond]).astype(np.uint8)
    s[cond1] = ((s2 - s1) / (r2 - r1) * (r[cond1] - r1) + s1).astype(np.uint8)
    s[cond2] = ((255 - s2) / (255 - r2) * (r[cond2] - r2) + s2).astype(np.uint8)
    
    return s

r1 = 150
s1 = 80
r2 = 200
s2 = 255

cam = cv.VideoCapture(0, cv.CAP_DSHOW)

# cam.set(cv.CAP_PROP_FRAME_WIDTH, 160)
# cam.set(cv.CAP_PROP_FRAME_HEIGHT, 120)
# cam.set(cv.CAP_PROP_FPS, 30)

if not cam.isOpened():
   print("error opening camera")
   exit()

while True:
    ret, frame = cam.read()

    if not ret:
        print("error in retrieving frame")
        break

    new_frame = time.time()
    frames = 1 / (new_frame - prev_frame)
    prev_frame = new_frame

    frames = int(frames)
    print(frames)
   
    camgray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    cam2 = T(camgray, r1, s1, r2, s2)

    cv.imshow('bw', camgray)
    cv.imshow('stretch', cam2)

    if cv.waitKey(1) == ord('q'):
        break

cam.release()
cv.destroyAllWindows()