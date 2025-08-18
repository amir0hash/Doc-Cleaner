import cv2
import numpy as np
from PIL import Image

# 1. Loading image
def Load_image(image_file):
    image = Image.open(image_file)
    image_np = np.array(image)
    return image_np
# 2. preprocessing 1_grayscale 2_gaussianblur 3_cany edge
def preProcessing(image, thresh_1=40, thresh_2=100):
    imageGray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    imageBlur = cv2.GaussianBlur(imageGray,(11,11),0)
    imageEdge = cv2.Canny(imageBlur,thresh_1,thresh_2)
    return imageGray, imageBlur, imageEdge
# 3. getting page contur (bigesst Quadrilateral)
def findPageContour(imageEdge):
    contours, _ = cv2.findContours(imageEdge,cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    page_contour = None
    max_area = 0
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area > max_area:
                page_contour = approx
                max_area = area
    return page_contour, contours
# 4. drawing all contours
def drawingAllContours(image,contours,highlight=None):
    imageCopy = image.copy()
    for cnt in contours:
        color = (0,0,255)
        cv2.drawContours(imageCopy,[cnt],-1,color,3)
    if highlight is not None:
        color = (0,255,0)
        cv2.drawContours(imageCopy,[highlight],-1,color,5)
    return imageCopy
# 5. finding 4 page points
def getFourPagePoints(pts, image):
    # TODO موقع صدا زدن یه ایف بزار که اگه پیج کانتور وجود داشت فانگشن کال شه
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[3] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[2] = pts[np.argmax(diff)]

    imageHighlight = image.copy()
    for point in rect:
        x, y = map(int, point)
        cv2.circle(imageHighlight, (x, y), 10, (255, 0, 0), -1)

    return rect, imageHighlight


    return rect
# 6. warp transforming
def getTransform(image,points):
    imageCopy = image.copy()
    pts1 = points
    weight = 400
    height = int(weight*1.414)
    pts2 = np.float32([[0,0],[weight,0],[0,height],[weight,height]])
    matrix = cv2.getPerspectiveTransform(pts1,pts2)
    warped = cv2.warpPerspective(imageCopy,matrix,(weight,height))
    return warped
# 7. stacking all images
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

def main(image):
    process_status = True
    image_np = Load_image(image)
    imageGray, imageBlur, imageEdge = preProcessing(image_np)
    page_contour, contours = findPageContour(imageEdge)
    imageConDraw = drawingAllContours(image_np,contours,page_contour)
    # if we found any Page contour this should run
    if page_contour is not None:
        points, highlightFourPointImage = getFourPagePoints(page_contour, image_np)
        warpedEndImage = getTransform(image_np, points)
        H,W = image_np.shape[:2]
        warpedImageResize = cv2.resize(warpedEndImage,(W,H))

        # some filter for making more 
        # denoised_img = cv2.fastNlMeansDenoisingColored(warpedImageResize, None, 10, 10, 7, 21)
        kernel = np.array([[-1, -1, -1],
                    [-1,  9, -1],
                    [-1, -1, -1]])
        sharpened_image = cv2.filter2D(warpedImageResize, -1, kernel)

        stackedImage = stack_images(0.5,[
                                    [image_np,imageGray,imageBlur,imageEdge],
                                    [imageConDraw,highlightFourPointImage,warpedImageResize,sharpened_image]
                                    ]
                                    )
    else:
        # alghorithem failed to find page contour
        process_status = False
        return process_status, None, None

    
    if process_status:
        return  process_status, warpedImageResize, stackedImage
    