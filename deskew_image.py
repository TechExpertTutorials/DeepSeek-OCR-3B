import cv2
import numpy as np
import os

# if you have a lot of rotated images, this will create de-skwewed images
def deskew_image(image_path, threshold=5.0):
    # 1. Load and Pre-process
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    # 2. Calculate Angle
    coords = np.column_stack(np.where(thresh > 0))
    angle = cv2.minAreaRect(coords)[-1]

    # Handle OpenCV's angle coordinate system
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # 3. Decision Logic: Only rotate if > 5 degrees
    deskewed_path = f"deskewed_{os.path.basename(image_path)}"
    
    if abs(angle) > threshold:
        print(f"📐 Angle is {angle:.2f}° (> {threshold}°). Rotating...")
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        processed_img = cv2.warpAffine(img, M, (w, h), 
                                      flags=cv2.INTER_CUBIC, 
                                      borderMode=cv2.BORDER_REPLICATE)
    else:
        print(f"✅ Angle is {angle:.2f}° (<= {threshold}°). Keeping original orientation.")
        processed_img = img # Just a reference to the original

    # 4. Always save the file to maintain the "deskewed_" naming convention
    cv2.imwrite(deskewed_path, processed_img)
    return deskewed_path

deskewed_img = deskew_image("dl1_rotated.png")
deskewed_img = deskew_image("dl1.png")
