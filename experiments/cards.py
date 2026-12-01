import cv2 as cv
import numpy as np

# Open webcam
cam = cv.VideoCapture(1)
if not cam.isOpened():
    print("Error opening camera")
    exit()
# cam.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
# cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

def DrawCircle(image,b,k):
    center_coor = (b,k)
    radius = 5
    color = (20,0,0)
    thicknes = 2
    image = cv.circle(image,center_coor,radius,color,thicknes)
    return image

def Masking(image, lower, upper):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    foreground = cv.bitwise_and(image, image, mask=mask)
    return mask

def DrawLine(image,k,b):

    return image


test = cv.imread("samples/homographytest.jpg", cv.IMREAD_COLOR)
test = cv.resize(test, (0, 0), fx = 0.2, fy = 0.2)

lower = np.array([60-20, 100, 50])  
upper = np.array([60+20, 255, 255])

testhsv = cv.cvtColor(test, cv.COLOR_BGR2HSV)

mask1 = cv.inRange(testhsv, lower, upper)
maskinv1 = cv.bitwise_not(mask1)

# totallabels, labels, stats, center = cv.connectedComponentsWithStats(maskinv1)

# print("Total labels: ",totallabels-1)

randcolors = np.random.randint(0,255,size = (1000, 3), dtype=np.uint8)
# randcolors[0] = [0,0,0]
# coloredlabel = randcolors[labels]

while True:
    # Capture frame-by-frame
    ret, image = cam.read()
    if not ret:
        print("Error in retrieving frame")
        break
    image = image[80:-80, 1:-1] # [atas:bawah, kiri:kanan]
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    # testhsv = cv.cvtColor(test, cv.COLOR_BGR2HSV)

    kernel = np.ones((7,7), np.uint8)  
    
    
    mask = cv.inRange(hsv, lower, upper)
    # mask1 = cv.inRange(testhsv, lower, upper)
    maskinv = cv.bitwise_not(mask)
    # maskinv1 = cv.bitwise_not(mask1)
    mask = cv.erode(mask,kernel,iterations=4)
    mask = cv.dilate(mask,kernel,iterations=4)
   

    
    foreground = cv.bitwise_and(image, image, mask=maskinv)
    foreground1 = cv.bitwise_and(test, test, mask=maskinv1)
    

    blue = Masking(image,np.array([120-30,100,0]),np.array([120+30,255,255]))
    red = Masking(image,np.array([0,100,0]),np.array([10,255,255]))
    yellow = Masking(image,np.array([30-10,100,0]),np.array([30+10,255,255]))
    white = Masking(image,np.array([0,0,150]),np.array([180,50,255]))
    black = Masking(image,np.array([0,0,0]),np.array([180,255,0]))

    # totallabels, labels, stats, center = cv.connectedComponentsWithStats(maskinv1,8)
    

    totallabels, labels= cv.connectedComponents(maskinv1)
    # randcolors = np.random.randint(0,255,size = (1000, 3), dtype=np.uint8)
    randcolors[0] = [0,0,0]
    coloredlabel = randcolors[labels]
    # coloredlabel1 = randcolors[labels]

    circle_coords = []
    
    for i in range(1,totallabels):
        b,k = np.where(labels == i)
        bmin = b.min()
        xbmin = k[np.where(b == bmin)[0][0]]
        
        bmax = b.max()
        xbmax = k[np.where(b == bmax)[0][0]]
        
        kmin = k.min()
        ykmin = b[np.where(k == kmin)[0][0]]
        
        kmax = k.max()
        ykmax = b[np.where(k == kmax)[0][0]]

        # print(i)
        # print("Baris",bmin,bmax)
        # print("Kolom",kmin,kmax)
        # image = DrawCircle(image, bmin, xbmin)
        # image = DrawCircle(image, bmax, xbmax)
        # image = DrawCircle(image, ykmin, kmin)
        # image = DrawCircle(image, ykmax, kmax)

        test = DrawCircle(test, xbmin, bmin)
        test = DrawCircle(test, xbmax, bmax)
        test = DrawCircle(test, kmin, ykmin)
        test = DrawCircle(test, kmax, ykmax)

        circle_coords.append(((xbmin, bmin), (xbmax, bmax), (kmin, ykmin), (kmax, ykmax)))

        ptA = [xbmin, bmin]
        ptB = [xbmax, bmax]
        ptC = [kmin, ykmin]
        ptD = [kmax, ykmax]

        width_AD = np.sqrt(((ptA[0] - ptD[0]) ** 2) + ((ptA[1] - ptD[1]) ** 2))
        width_BC = np.sqrt(((ptB[0] - ptC[0]) ** 2) + ((ptB[1] - ptC[1]) ** 2))
        maxWidth = max(int(width_AD), int(width_BC))

        height_AB = np.sqrt(((ptA[0] - ptB[0]) ** 2) + ((ptA[1] - ptB[1]) ** 2))
        height_CD = np.sqrt(((ptC[0] - ptD[0]) ** 2) + ((ptC[1] - ptD[1]) ** 2))
        maxHeight = max(int(height_AB), int(height_CD))

        # Define the perspective transformation matrix
        matrix_input = np.float32([ptC, ptB, ptD, ptA])
        matrix_dst = np.float32([[0, 0], [0, maxHeight - 1], [maxWidth - 1, maxHeight - 1], [maxWidth - 1, 0]])
        matrix_img = cv.getPerspectiveTransform(matrix_input, matrix_dst)
        result = cv.warpPerspective(test, matrix_img, (maxWidth, maxHeight))

        # Display each straightened label
        label_window_name = f'warped_label_{i}'
        cv.imshow(label_window_name, result)

    for coords in circle_coords:
        cv.line(image, coords[0], coords[2], (0,0,255), 1)
        cv.line(image, coords[1], coords[3], (0,0,255), 1)
        cv.line(image, coords[0], coords[3], (0,0,255), 1)
        cv.line(image, coords[2], coords[1], (0,0,255), 1)

    # h, status = cv.findHomography()  
    # ptA=[xbmin,bmin]
    # ptB=[xbmax,bmax]
    # ptC=[kmin,ykmin]
    # ptD=[kmax,ykmax]

    # width_AD = np.sqrt(((ptA[0] - ptD[0]) ** 2) + ((ptA[1] - ptD[1]) ** 2))
    # width_BC = np.sqrt(((ptB[0] - ptC[0]) ** 2) + ((ptB[1] - ptC[1]) ** 2))
    # maxWidth = max(int(width_AD), int(width_BC))
 
    # height_AB = np.sqrt(((ptA[0] - ptB[0]) ** 2) + ((ptA[1] - ptB[1]) ** 2))
    # height_CD = np.sqrt(((ptC[0] - ptD[0]) ** 2) + ((ptC[1] - ptD[1]) ** 2))
    # maxHeight = max(int(height_AB), int(height_CD))

    # matrix_input = np.float32([ptC,ptB,ptD,ptA])
    # matrix_dst = np.float32([[0, 0],
    #                     [0, maxHeight - 1],
    #                     [maxWidth - 1, maxHeight - 1],
    #                     [maxWidth - 1, 0]])
    # matrix_img = cv.getPerspectiveTransform(matrix_input,matrix_dst)
    # result = cv.warpPerspective(test,matrix_img,(maxWidth,maxHeight))

    # print("Total labels: ",totallabels-1)
    
    card_mask = blue + yellow + red + white + black
    cv.imshow('frame', test)
    cv.imshow('removeBG', foreground1)
    # cv.imshow('card mask', card)
    # cv.imshow('mask', mask)
    cv.imshow('mask inverted', maskinv1)
    cv.imshow('colored labels', coloredlabel)
    cv.imshow('warped', result)

    # cv.imshow('colored labels image', coloredlabel1)
    # cv.imshow('card mask',card_mask)
   
    # Press 'q' to exit
    if cv.waitKey(1) == ord('q'):
        break

# Release the camera and close all OpenCV windows
cam.release()
cv.destroyAllWindows()
