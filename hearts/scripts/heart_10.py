import cv2
import numpy as np

image = cv2.imread("../input/heart_10.png")

mask = np.zeros(image.shape, dtype=np.uint8)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)[1]

horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
detect_horizontal = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    horizontal_kernel,
    iterations=2,
)
contours = cv2.findContours(
    detect_horizontal,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE,
)
cv2.drawContours(mask, contours[0], -1, (255, 255, 255), 5)
mask = 255 - mask
cv2.imwrite("../output/heart_10.png", mask)


