import cv2
import numpy as np

# read the image
image = cv2.imread("../input/heart_4.png")

# convert to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
twoDimage = image.reshape((-1, 3))
twoDimage = np.float32(twoDimage)

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.5)
K = 2
attempts = 20

ret, label, center = cv2.kmeans(
    twoDimage,
    K,
    None,
    criteria,
    attempts,
    cv2.KMEANS_PP_CENTERS,
)
center = np.uint8(center)
res = center[label.flatten()]
result_image = res.reshape((image.shape))

gray = cv2.cvtColor(result_image, cv2.COLOR_RGB2GRAY)
_, thresh = cv2.threshold(gray, np.mean(gray), 255, cv2.THRESH_BINARY_INV)
edges = cv2.dilate(cv2.Canny(thresh, 0, 255), None)

contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

mask = np.zeros(image.shape, np.uint8)
mask = cv2.drawContours(mask, contours[0], -1, (255, 255, 255), cv2.FILLED, 1)
mask = 255 - mask
cv2.imwrite("../output/heart_4_v1.png", mask)


