import cv2
import os

def preprocess_and_save(image_path):
    # 1. Load in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # 2. Gaussian Blur (reduces noise)
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 3. Apply Otsu's Threshold
    # _, thresh_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # or apply adaptive Threshold
    thresh_img = cv2.adaptiveThreshold(
        blur, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        11,  # Block Size: must be odd. Increase (e.g. 21) if text is chunky.
        2    # C constant: subtracted from the mean. Increase if you see 'salt & pepper' noise.
    )
    
    # 4. Generate a new filename
    directory, filename = os.path.split(image_path)
    new_filename = f"processed_{filename}"
    save_path = os.path.join(directory, new_filename)
    
    # 5. Save the image to disk
    cv2.imwrite(save_path, thresh_img)
    # cv2.imwrite(save_path, blur)
    
    print(f"📁 Original: {image_path} -> 💎 Processed: {save_path}")
    
    # Optional: Return the path so your OCR can use it
    return save_path

# Example:
processed_path = preprocess_and_save("images/Document.jpg")

def convert_to_grayscale_cv2(input_path, output_path):
    # Read the image
    img = cv2.imread(input_path)
    # Convert to gray
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Save it
    cv2.imwrite(output_path, gray)
    print(f"✅ OpenCV: Grayscale image saved to: {output_path}")

# Usage 
convert_to_grayscale_cv2("images/Document.jpg", "images/Document_gray.jpg")
