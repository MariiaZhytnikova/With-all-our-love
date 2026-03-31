import cv2
import numpy as np

image = cv2.imread("../input/heart_5.png")

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
hsv[:, :, 0] = 0
hsv[:, :, 1] = 0

gray = cv2.cvtColor(hsv, cv2.COLOR_BGR2GRAY)

kernel = np.ones((4, 4), np.uint8)
filt = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=1)
thresh = cv2.adaptiveThreshold(
    filt,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    143,
    2,
)

edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)

contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
mask = np.zeros(image.shape, np.uint8)
cv2.drawContours(mask, contours[0], -1, (255, 255, 255), cv2.FILLED, 1)
mask = 255 - mask
cv2.imwrite("../output/heart_5.png", mask)


