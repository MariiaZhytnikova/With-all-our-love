import cv2
import numpy as np

image = cv2.imread("../input/heart_6.png")

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
hsv[:, :, 0] = 0
hsv[:, :, 1] = 0

gray = cv2.cvtColor(hsv, cv2.COLOR_BGR2GRAY)

kernel = np.ones((6, 6), np.uint8)
filt = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=2)
dst = cv2.bilateralFilter(filt, 9, 9, 31)

thresh = cv2.threshold(dst, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)[1]
edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)
contours, hierarhy = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE,
)
mask = np.zeros(image.shape, np.uint8)

for i, cnt in enumerate(contours):
    if cv2.contourArea(cnt) > 400:
        cv2.drawContours(mask, [cnt], -1, (255, 255, 255), cv2.FILLED, 1)

cv2.drawContours(mask, contours[0], -1, (255, 255, 255), 5)
mask = 255 - mask
cv2.imwrite("../output/heart_6.png", mask)


