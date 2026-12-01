import numpy as np
import cv2 as cv


def Conv(img, k):
    kernel_size = k.shape[0]
    akernel = kernel_size // 2  
    out = np.zeros((baris,kolom), dtype=np.float32)

   #  img_pad = np.pad(img, akernel, 'constant', constant_values=0)
    for i in range(kernel_size):
         for j in range(kernel_size):
            out += k[i, j] * img[i:i + img.shape[0], j:j + img.shape[1]]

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
    blue, green, red = cv.split(frame)
   
    

    if not ret:
     print("error in retrieving frame")
     break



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
    
    camgray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
   #  for c in range(3):
       
    lpfilter = cv.merge(Conv(camgray,k_lowpass))
    hpfilter = Conv(frame,k_highpass)
    edge_x = Conv(frame,k_edge_x)
    sharpen = Conv(frame,k_sharpen)

    cv.imshow('edge detection x',edge_x )
    cv.imshow('low pass',lpfilter)
    cv.imshow('high pass',hpfilter*2)
    cv.imshow('sharpen',sharpen)


    if cv.waitKey(1) == ord('q'):
      break

cam.release()
cv.destroyAllWindows()