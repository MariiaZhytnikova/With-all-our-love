import cv2
import numpy as np

image = cv2.imread("../input/heart_3.png")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)

contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
mask = np.zeros(image.shape, np.uint8)

if contours:
    cv2.drawContours(mask, contours[0], -1, (255, 255, 255), cv2.FILLED, 1)

mask = 255 - mask
cv2.imwrite("../output/heart_3.png", mask)

