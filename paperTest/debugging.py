import cv2
import numpy as np



def load_image(path):
    return cv2.imread(path)

def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    edges = cv2.Canny(blur, 40, 100)
    return gray, blur, edges

def find_page_contour(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    page_contour = None
    max_area = 0

    for cnt in contours:
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)

        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area > max_area:
                page_contour = approx
                max_area = area

    return page_contour, contours

def draw_all_contours(image, contours, highlight=None):
    image_copy = image.copy()
    for cnt in contours:
        color = (0, 0, 255)
        cv2.drawContours(image_copy, [cnt], -1, color, 1)
    if highlight is not None:
        cv2.drawContours(image_copy, [highlight], -1, (0, 255, 0), 4)
    return image_copy

def order_points(pts):
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[3] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[2] = pts[np.argmax(diff)]

    return rect

def get_warp_prespective(image, points):
    image_warp = image.copy()
    pts1 = points
    # pts1 = np.float32([[58,105], [511,83],[ 64,746],[520,747]])
    width = 800
    height = int(width*1.414)
    pts2 = np.float32([[0, 0], [width, 0],[0, height], [width,height]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    result = cv2.warpPerspective(image_warp,matrix, (width,height))
    return result

def stack_images(scale, imgArray):
    # Stack all images into one big image
    rows = len(imgArray)
    cols = len(imgArray[0])
    row_imgs = []

    for r in range(rows):
        row = []
        for c in range(cols):
            img = imgArray[r][c]
            if len(img.shape) == 2:  # grayscale
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale)
            row.append(img)
        row_imgs.append(np.hstack(row))

    stacked = np.vstack(row_imgs)
    return stacked

# -------------------------------
# Main
# -------------------------------

# 1. Loading image
image_path = r"C:\Users\amir0hash\Desktop\paperProject\images\shape.png"
image = load_image(image_path)

if image is None:
    print("image not found!")
    exit()
# 2. preprocessing 1_grayscale 2_gaussianblur 3_cany edge
gray, blur, edges = preprocess_image(image)
# 3. getting page contur
page_contour, all_contours = find_page_contour(edges)
# 4. drawing all contours
contour_image = draw_all_contours(image, all_contours, highlight=page_contour)

if page_contour is not None:
    ordered = order_points(page_contour)
    print("page contour points✅")
    for i, point in enumerate(ordered):
        print(f"Point {i+1}: {point}")
else:
    print("page contour not found❌")


# 5. finding 4 page points
highlighted_points_img = image.copy()
if page_contour is not None:
    ordered = order_points(page_contour)
    print(ordered.shape)
    for point in ordered:
        x, y = map(int, point)
        cv2.circle(highlighted_points_img, (x, y), 10, (0, 0, 255), -1)
        
warpTransformed = get_warp_prespective(image,ordered)
warpTransformed = cv2.resize(warpTransformed,(489, 532))

# 6. stacking all images
stacked = stack_images(0.5, [
    [image, gray, blur,np.zeros((image.shape))],
    [edges, contour_image, highlighted_points_img,warpTransformed]
])



cv2.imshow("Document Processing Steps", stacked)
cv2.waitKey(0)
cv2.destroyAllWindows()

