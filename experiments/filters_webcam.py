import numpy as np
import cv2 as cv
import time

prev_frame = 0
new_frame = 0

def function(im):
    im = np.clip(im, 0, 1)  
    return np.floor(im * 255).astype(np.uint8)

cam = cv.VideoCapture(0, cv.CAP_DSHOW)

cam.set(cv.CAP_PROP_FRAME_WIDTH, 320)
cam.set(cv.CAP_PROP_FRAME_HEIGHT, 240)
cam.set(cv.CAP_PROP_FPS, 30)


if not cam.isOpened():
   print("error opening camera")
   exit()

while True:
    ret, frame = cam.read()

    new_frame = time.time()
    frames = 1/(new_frame-prev_frame)
    prev_frame = new_frame

    frames = int(frames)
    print(frames)    

    if not ret:
     print("error in retrieving frame")
     break


    b, g ,r = cv.split(frame)

    k_lowpass = np.ones((3,3))/9
    k_lowpass2 = np.ones((5,5))/25

    original = np.double(frame)/255

    noise = np.random.randn(*original.shape) * 0.1
    noisy_image = original + original * noise
    noisy_image = np.clip(noisy_image,0 ,255).astype(np.uint8)

    camgray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    lpfilter = cv.filter2D(src=original,ddepth=-1,kernel=k_lowpass)
    lpfilter2 = cv.filter2D(src=original,ddepth=-1,kernel=k_lowpass2)
    hpfilter = cv.absdiff(lpfilter,original)
    brfilter = lpfilter2 + hpfilter
    bpfilter = cv.absdiff(original,brfilter)
   
    cv.imshow('original',original)
    # cv.imshow('low pass',lpfilter)
    cv.imshow('high pass',hpfilter*4)
    cv.imshow('band reject',brfilter)
    cv.imshow('band pass',bpfilter*4)


    if cv.waitKey(1) == ord('q'):
      break

cam.release()
cv.destroyAllWindows()