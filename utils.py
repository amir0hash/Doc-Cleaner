import cv2
import numpy as np
from PIL import Image

# getting 4 point position
def order_points(pts):
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def process_image(image_file):
    process_stat = True
    image = Image.open(image_file)
    image_np = np.array(image)

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    gaussianBlur = cv2.GaussianBlur(gray, (11,11), 0)
    cannyEdge = cv2.Canny(gaussianBlur, 40, 100)

    contours, hierarchy = cv2.findContours(cannyEdge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    contours_image = image_np.copy()

    print(f"Contours: {len(contours)}")

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)

        print(f"[{i}] count: {len(cnt)}, approx: {len(approx)}, area: {area:.1f}")

        color = (0, 255, 255) if len(approx) == 4 else (255, 0, 0)
        # color = (0,255,0)
        cv2.drawContours(contours_image, [cnt], -1, color,2)

    


    return gray, gaussianBlur, cannyEdge, contours_image