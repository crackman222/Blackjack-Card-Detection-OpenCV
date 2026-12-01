import numpy as np
import cv2 as cv
import time

prev_frame = 0
new_frame = 0

def Conv(img, k):
    kernel_size = k.shape[0]
    akernel = kernel_size // 2  

    out = np.zeros_like(img, dtype=np.float32)
    img_pad = np.pad(img, akernel, 'constant', constant_values=0)
    for i in range(kernel_size):
         for j in range(kernel_size):
            out += k[i, j] * img_pad[i:i + img.shape[0], j:j + img.shape[1]]

    out = np.clip(out, 0, 255)
    out = np.uint8(out)
    return out


cam = cv.VideoCapture(0, cv.CAP_DSHOW)

cam.set(cv.CAP_PROP_FRAME_WIDTH, 160)
cam.set(cv.CAP_PROP_FRAME_HEIGHT, 120)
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
    k_highpass = np.array([[0, 1, 0],
                          [1, -4, 1],
                          [0, 1, 0]])
    k_sharpen = np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]])
    k_edge_x = np.array([[-1, 0 , 1],
                         [-2, 0, 2],
                         [-1, 0, 1]])
    k_edge_y = np.array([[-1, -2, -1],
                        [0, 0, 0],
                        [1, 2, 1]])
    
    # camgray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    
       
    lpfilter = cv.merge([Conv(b,k_lowpass),Conv(g,k_lowpass),Conv(r,k_lowpass)])
    hpfilter = cv.merge([Conv(b,k_highpass),Conv(g,k_highpass),Conv(r,k_highpass)])
    edge_x = cv.merge([Conv(b,k_edge_x),Conv(g,k_edge_x),Conv(r,k_edge_x)])
    sharpen = cv.merge([Conv(b,k_sharpen),Conv(g,k_sharpen),Conv(r,k_sharpen)])

    cv.imshow('edge detection x',edge_x )
    cv.imshow('low pass',lpfilter)
    cv.imshow('high pass',hpfilter*2)
    cv.imshow('sharpen',sharpen)


    if cv.waitKey(1) == ord('q'):
      break

cam.release()
cv.destroyAllWindows()