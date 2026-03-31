import cv2
import numpy as np

image = cv2.imread("../input/heart_8.png")
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
h, s, v = cv2.split(hsv)

kernel = np.ones((5, 5), np.uint8)
filt = cv2.morphologyEx(h, cv2.MORPH_CLOSE, kernel, iterations=2)
filt1 = cv2.morphologyEx(filt, cv2.MORPH_OPEN, kernel, iterations=2)
dst = cv2.bilateralFilter(filt1, 35, 9, 25)

thresh = cv2.adaptiveThreshold(
    dst,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    271,
    2,
)
edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)

contours, hierarhy = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE,
)
mask = np.zeros(image.shape, np.uint8)

# Remove small contours
for i, cnt in enumerate(contours):
    if cv2.contourArea(cnt) > 400:
        cv2.drawContours(mask, [cnt], -1, (255, 255, 255), cv2.FILLED, 1)

mask = 255 - mask
cv2.imwrite("../output/heart_8.png", mask)


