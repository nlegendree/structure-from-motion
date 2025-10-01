import numpy as np
import cv2
import glob
import os

# Step 6 : Camera calibration

CHESSBOARD_SIZE = (6, 8)
SQUARE_SIZE = 29

IMAGE_DIR = "calibration/images_calibration"
IMAGE_FORMATS = ("*.jpg", "*.jpeg", "*.png")

objp = np.zeros((CHESSBOARD_SIZE[1] * CHESSBOARD_SIZE[0], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []
imgpoints = []

image_paths = []
for ext in IMAGE_FORMATS:
    image_paths.extend(glob.glob(os.path.join(IMAGE_DIR, ext)))

print(f"Found {len(image_paths)} images in {IMAGE_DIR}")

for img_path in image_paths:
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        imgpoints.append(corners2)

        cv2.drawChessboardCorners(img, CHESSBOARD_SIZE, corners2, ret)
        cv2.imshow('Chessboard detection', img)
        cv2.waitKey(200)
    else:
        print(f"Chessboard not detected : {img_path}")

cv2.destroyAllWindows()

ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

print("\nCalibration done !")
print("\nK :\n", K)
print("\nDistortion coefficients :\n", dist.ravel())

np.savetxt("calibration/res_calibration/K.txt", K)
np.savetxt("calibration/res_calibration/distortion.txt", dist)

print("\nFiles saved : K.txt et distortion.txt")