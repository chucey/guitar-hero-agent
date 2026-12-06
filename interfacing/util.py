import cv2

'''return image coordinates for easy selection'''

image = cv2.imread("images/single_player.png")
if image is None:
    raise FileNotFoundError("Could not load image")

def show_coordinates(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"x={x}, y={y}")

cv2.namedWindow("image", cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback("image", show_coordinates)
cv2.imshow("image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()