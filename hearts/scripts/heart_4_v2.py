import cv2
import numpy as np

image = cv2.imread("../input/heart_4.png")

hsv_img = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

light_green = (40, 40, 40)
dark_green = (70, 255, 255)
mask = cv2.inRange(hsv_img, light_green, dark_green)

mask = 255 - mask

cv2.imwrite("../output/heart_4_v2.png", mask)


