import cv2
import numpy
from matplotlib import pyplot
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import sys

# Key listener and histogram
def waiting(image, order):
    if order > 1:
        histogram = numpy.zeros((256, 1), numpy.int32)
        for i in range(len(image)):
            for j in range(len(image[i])):
                depth = int(image[i, j])  # Convert to int
                depth = max(0, min(depth, 255))  # Clamp values to 0-255 range
                histogram[depth] += 1
        pyplot.bar(numpy.arange(0, 256, 1), histogram[:, 0])
        pyplot.show()
    
    while 1:
        if order == 1 and cv2.waitKey(1) == ord('z'):
            break
        elif order == 2 and cv2.waitKey(1) == ord('x'):
            break
        elif order == 3 and cv2.waitKey(1) == ord('c'):
            break
        elif order == 4 and cv2.waitKey(1) == ord('v'):
            break
        elif order == 5 and cv2.waitKey(1) == ord('b'):
            break
        elif order == 6 and cv2.waitKey(1) == ord('n'):
            break
        elif order == 7 and cv2.waitKey(1) == ord('m'):
            break
        elif order == 8 and cv2.waitKey(1) == ord('q'):
            break
        elif order < 8 and cv2.waitKey(1) == ord('q'):
            cv2.destroyAllWindows()
            sys.exit()

# Convolution
def convolute(image, kernel):
    height, width = image.shape
    kernelsize = kernel.shape[0]
    kernelsize32 = numpy.int32(numpy.floor(kernelsize/2))
    convoluted = numpy.zeros((height, width))
    for y in range(height):
        for x in range(width):
            convoluted[y, x] = 0
            for i in range(kernelsize):
                ycheck = y + i - kernelsize32 #to see if current pixel's y level is outside the frame
                if (ycheck < 0) or (ycheck >= height - 1):
                    continue
                for j in range(kernelsize):
                    xcheck = x + j - kernelsize32 #same as ycheck but for x level
                    if (xcheck < 0) or (xcheck >= width - 1):
                        continue
                    convoluted[y, x] = convoluted[y, x] + image[ycheck, xcheck] * kernel[i, j]
    convoluted = numpy.uint8(numpy.floor(convoluted))
    return convoluted

# Multiprocessing
def process(args):
    chunk, kernel = args
    paddedchunk = padchunk(chunk, kernel.shape[0])
    return convolutesingle(paddedchunk, kernel)[kernel.shape[0]//2:-kernel.shape[0]//2]

# Padding overlapper
def padchunk(chunk, kernelsize):
    pad = kernelsize // 2
    return numpy.pad(chunk, ((pad, pad), (0, 0)), mode='edge')

# Single chunk convolution
def convolutesingle(image, kernel):
    result = numpy.correlate(image.flatten(), kernel.flatten(), mode='same').reshape(image.shape)
    return numpy.round(result).astype(numpy.uint8) 

# Parallel processed convolution
def pconvolute(image, kernel, nchunks=8):
    height = image.shape[0]
    chunksize = height // nchunks
    chunks = [image[i:i+chunksize] for i in range(0, height, chunksize)]
    
    with ThreadPoolExecutor(max_workers = multiprocessing.cpu_count()) as executor:
        results = list(executor.map(process, [(chunk, kernel) for chunk in chunks]))
    
    return numpy.vstack(results)


# Original
original = cv2.resize(cv2.imread('Nebula.jpeg'), (700, 394))
cv2.imshow('Original Image', original)
waiting(original, 1)


# Grayscaled
raw = cv2.resize(cv2.imread('Nebula.jpeg'), (700, 394))
height, width, channels = raw.shape
rawf64 = raw.astype(numpy.float64)
blue = rawf64[:, :, 0]
green = rawf64[:, :, 1]
red = rawf64[:, :, 2]
gray = numpy.floor((blue + green + red)/3)

rawgray = numpy.zeros((height, width, channels))
rawgray[:, :, 0] = gray[:, :]
rawgray[:, :, 1] = gray[:, :]
rawgray[:, :, 2] = gray[:, :]
gray = gray.astype(numpy.uint8)

cv2.imshow("Grayscaled Image", gray)
waiting(gray, 2)


# Low pass filtered (box kernel)
boxkernel = numpy.ones((3, 3))/9
boxgray = pconvolute(gray, boxkernel)
cv2.imshow(r"Low Pass Filtered (Box Kernel)", boxgray)
waiting(boxgray, 3)


# Low pass filtered (Gaussian kernel)
gausskernel = numpy.ones((3, 3)) #base kernel (all 1)
gausskernel[1, 1] = 4
gausskernel[0, 1] = gausskernel[1, 0] = gausskernel[1, 2] = gausskernel[2, 1] = 2
gausskernel /= numpy.sum(gausskernel) #normalize (so sum of all cells equal 1)
gaussgray = convolute(gray, gausskernel)
cv2.imshow(r"Low Pass Filtered (Gaussian Kernel)", gaussgray)
waiting(gaussgray, 4)


# High pass filtered (Gaussian low pass removal through uint8 subtraction then normalized)
highgray = cv2.absdiff(gray, gaussgray)
highgray = cv2.normalize(highgray, None, 0, 255, cv2.NORM_MINMAX)
cv2.imshow(r"High Pass Filtered (uint8 Subtraction)", highgray)
waiting(highgray, 5)


# High pass filtered (Gaussian low pass removal through float subtraction then normalized)
grayf = gray.astype(float)
gaussgrayf = gaussgray.astype(float)
highgrayer = grayf - gaussgrayf
highgrayer = cv2.normalize(highgrayer, None, 0, 255, cv2.NORM_MINMAX)
highgrayer = highgrayer.astype(numpy.uint8)
cv2.imshow(r"High Pass Filtered (Float Subtraction)", highgrayer)
waiting(highgrayer, 6)


# High pass filtered (Laplacian kernel, 4 neighbors and positive center)
laplace4kernel = numpy.zeros((3, 3))
laplace4kernel[1, 1] = 5
laplace4kernel[0, 1] = laplace4kernel[1, 0] = laplace4kernel[1, 2] = laplace4kernel[2, 1] = -1
laplace4gray = convolute(gray, laplace4kernel)
cv2.imshow(r"High Pass Filtered (4-Neighbor Laplacian Kernel, More Positive Center)", laplace4gray)
waiting(laplace4gray, 7)


# High pass filtered (Laplacian kernel, 8 neighbors and negative center)
laplace8kernel = numpy.ones((3, 3))
laplace8kernel[1, 1] = -9
laplace8gray = convolute(gray, laplace8kernel)
cv2.imshow(r"High Pass Filtered (8-Neighbor Laplacian Kernel, More Negative Center)", laplace8gray)
waiting(laplace8gray, 8)


cv2.destroyAllWindows()


'''
# Transformation through contrast streching
def transform(r, r1, r2, s1, s2):
    s = 0
    if (0 < r) & (r < r1):
        s = s1 / r1 * r
    elif (r1 <= r) & (r < r2):
        s = (s2 - s1) / (r2 - r1) * (r - r1) + s1
    elif (r2 <= r) & (r <= 255) & (r2 < 255):
        s = (255 - s2) / (255 - r2) * (r - r2) + s2
    else:
        s = s2
    s = numpy.uint8(numpy.floor(s))
    return s

# Main code
def main(preset):
    height, width, channels = image.shape
    imagef64 = image.astype(numpy.float64)

    # Now to do the grayscaling equation, for example (50, 50, 49)/3 would yield 49 using numpy.floor
    blue = imagef64[:, :, 0]
    green = imagef64[:, :, 1]
    red = imagef64[:, :, 2]
    raw = numpy.floor((blue + green + red)/3) #floor means rounded down to prevent rounding up to 256 when max is 255

    imageraw = numpy.zeros((height, width, channels)) #creates a new array with the same dimensions
    imageraw[:, :, 0] = raw[:, :]
    imageraw[:, :, 1] = raw[:, :]
    imageraw[:, :, 2] = raw[:, :]

    if preset == 0:
        gray = raw.astype(numpy.uint8)
    else:
        raw = raw.astype(numpy.uint8)
        
        gray = numpy.zeros((raw.shape[0], raw.shape[1]), numpy.uint8)
        for i in range(raw.shape[0]): #width
            for j in range(raw.shape[1]): #length
                r = raw[i, j]
                if preset == 1:
                    gray[i, j] = transform(r, 150, 150, 0, 255)
                elif preset == 2:
                    gray[i, j] = transform(r, 20, 235, 50, 205)
                elif preset == 3:
                    gray[i, j] = transform(r, 80, 170, 130, 130)
                elif preset == 4:
                    gray[i, j] = transform(r, 40, 175, 130, 240)
                elif preset == 5:
                    gray[i, j] = transform(r, 60, 200, 20, 170)
                elif preset == 6:
                    gray[i, j] = transform(r, 20, 50, 205, 235)
        
    if mode == 1:
        histogram = numpy.zeros((256, 1), numpy.int32) #creates a new array with size 256 rows and 1 column and data type int32s
        for i in range(len(gray)):
            for j in range(len(gray[i])):
                depth = gray[i, j] #somehow this works the same way as gray[i][j]
                histogram[depth] += 1
    
        pyplot.bar(numpy.arange(0, 256, 1), histogram[:, 0])
        pyplot.show()
    
    cv2.imshow("Summoned window name", gray)
    

global mode
mode = int(input("0: camera, 1: image ..? "))

if mode == 1:
    path = r"D:\Desktop\Wallpaper\Colorful Nebula Theme.jpg"
    pure = cv2.imread(path)
    image = cv2.resize(pure, (700, 394))
    
    main(int(input("Preset (default: 0, range 0-6): ")))
    cv2.waitKey(0)
    
elif mode == 0:
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("error opening camera")
        exit()
    
    framecount = 0
    currentPreset = 0 #keybinds: z for 0 (default), x for 1, ..., m for 6
    while 1:
        retrieved, image = camera.read() #capturing frame by frame; if frames are read correctly, set retrieved as True
        
        if not retrieved:
            print("error in retrieving frame")
            break
        
        if cv2.waitKey(1) == ord('z'): currentPreset = 0
        elif cv2.waitKey(1) == ord('x'): currentPreset = 1
        elif cv2.waitKey(1) == ord('c'): currentPreset = 2
        elif cv2.waitKey(1) == ord('v'): currentPreset = 3
        elif cv2.waitKey(1) == ord('b'): currentPreset = 4
        elif cv2.waitKey(1) == ord('n'): currentPreset = 5
        elif cv2.waitKey(1) == ord('m'): currentPreset = 6
        
        if cv2.waitKey(1) == ord('q'):
            mode = 1 #to generate histogram
            main(currentPreset)
            break
        
        main(currentPreset)
    camera.release()

cv2.destroyAllWindows()
'''