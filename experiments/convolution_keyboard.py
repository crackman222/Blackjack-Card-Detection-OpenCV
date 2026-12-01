import numpy as np
import cv2 as cv
import keyboard as key


def Conv(img, k):
    baris = img.shape[0]
    kolom = img.shape[1]  
    kernel_size = k.shape[0]
    akernel = kernel_size // 2

    output = np.zeros((baris,kolom), dtype=np.float32)

    for y in range(baris):
        for x in range(kolom):
            output[y,x]=0
            for i in range(kernel_size):
                for j in range(kernel_size):
                    ky = y + i - akernel
                    kx = x + j - akernel
                    if 0 <= ky < baris and 0 <= kx < kolom:
                      output[y, x] += img[ky, kx] * k[i, j]
                  
    output = np.clip(output, 0, 255)
    output = np.uint8(output)  
    return output
   


cam = cv.VideoCapture(0, cv.CAP_DSHOW)

cam.set(cv.CAP_PROP_FRAME_WIDTH, 160)
cam.set(cv.CAP_PROP_FRAME_HEIGHT, 120)
cam.set(cv.CAP_PROP_FPS, 30)

colour = 0

if not cam.isOpened():
   print("error opening camera")
   exit()

while True:
    ret, frame = cam.read()
    #print(fps)
    

    if not ret:
     print("error in retrieving frame")
     break

    blue, green, red = cv.split(frame)

    k_lowpass = np.ones((5,5))/25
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
    
    camgray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    lpfilter = Conv(camgray,k_lowpass)
    hpfilter = Conv(camgray,k_highpass)
    edge_x = Conv(camgray,k_edge_x)
    edge_y = Conv(camgray,k_edge_y)
    sharpen = Conv(camgray,k_sharpen)

    cv.imshow('original', frame)
    cv.imshow('low pass',lpfilter)
    cv.imshow('high pass',(edge_x + edge_y))

    cv.imshow('edge detect x',edge_x)
    cv.imshow('edge detect y',edge_y)
    cv.imshow('sharpen',sharpen)


    if cv.waitKey(1) == ord('q'):
      break

cam.release()
cv.destroyAllWindows()