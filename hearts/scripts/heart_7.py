import cv2
import numpy as np

image = cv2.imread("../input/heart_7.png")

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)

equ = cv2.equalizeHist(v)
bi = cv2.bilateralFilter(equ, 25, 7, 15)
kernel = np.ones((5, 5), np.uint8)
filt = cv2.morphologyEx(bi, cv2.MORPH_CLOSE, kernel, iterations=3)
thresh = cv2.adaptiveThreshold(
    filt,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    227,
    7,
)
edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)

contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
mask = np.zeros(image.shape, np.uint8)
cv2.drawContours(mask, contours[0], -1, (255, 255, 255), cv2.FILLED, 1)
mask = 255 - mask
cv2.imwrite("../output/heart_7.png", mask)


