import cv2 as cv
import numpy as np
import copy
import time

prev_frame = 0
new_frame = 0

def T (r , r1 , s1 , r2 , s2 ) :
    s =0
    if (0 < r ) &( r < r1 ) :
        s = s1 / r1 * r
    elif ( r1 <= r ) &( r < r2 ) :
        s =( s2 - s1 ) /( r2 - r1 ) *( r - r1 ) + s1
    elif ( r2 <= r ) &( r <=255) &( r2 <255) :
        s =(255 - s2 ) /(255 - r2 ) *( r - r2 ) + s2
    else :
        s = s2
    s = np . uint8 ( np . floor ( s ) )
    return s

r1 =150
s1 =80
r2 =200
s2 =255

cam = cv.VideoCapture(0, cv.CAP_DSHOW)

cam.set(cv.CAP_PROP_FRAME_WIDTH, 160)
cam.set(cv.CAP_PROP_FRAME_HEIGHT, 120)
cam.set(cv.CAP_PROP_FPS, 30)


if not cam.isOpened():
   print("error opening camera")
   exit()

while True:
    ret, frame = cam.read()
    #print(fps)
    

    if not ret:
     print("error in retrieving frame")
     break

    new_frame = time.time()
    frames = 1/(new_frame-prev_frame)
    prev_frame = new_frame

    frames = int(frames)
    print(frames)
   
    camgray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    baris = camgray.shape[0]
    kolom = camgray.shape[1]
    cam2 = np.zeros((baris,kolom),np.uint8) 

   
    for i in range(baris):
      for j in range(kolom):
         r = camgray[i,j]
         cam2[i,j]=T (r , r1 , s1 , r2 , s2 )


    cv.imshow('bw', camgray)
    cv.imshow('stretch',cam2)
    if cv.waitKey(1) == ord('q'):
      break

cam.release()
cv.destroyAllWindows()



