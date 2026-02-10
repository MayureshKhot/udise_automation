#!/usr/bin/env python3
"""
Digit Segmentation Debug Tool - Visualize preprocessing and digit extraction
"""

import cv2
import numpy as np
import easyocr
import re
from tkinter import filedialog
import tkinter as tk

# ROI coordinates
ROI_COORDINATES = {
    'x': 76,
    'y': 331,
    'width': 249,
    'height': 43
}

WARPED_WIDTH = 1000
WARPED_HEIGHT = 1400

def preprocess_for_ocr(roi_image):
    """Preprocess the ROI to remove grid lines and isolate digits."""
    # Convert to grayscale
    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Apply binary threshold
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Remove horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    detect_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    # Remove vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
    detect_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    
    # Combine all detected lines
    grid_lines = cv2.add(detect_horizontal, detect_vertical)
    
    # Remove grid lines from binary image
    clean_binary = cv2.subtract(binary, grid_lines)
    
    # Apply morphological closing
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean_binary = cv2.morphologyEx(clean_binary, cv2.MORPH_CLOSE, kernel_close)
    
    # Remove small noise
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean_binary = cv2.morphologyEx(clean_binary, cv2.MORPH_OPEN, kernel_open)
    
    # Invert back
    clean_image = cv2.bitwise_not(clean_binary)
    
    return clean_image, binary, grid_lines, clean_binary

def segment_digits(clean_image):
    """Segment the image into individual digit boxes."""
    height, width = clean_image.shape
    box_width = width // 11
    
    digit_images = []
    for i in range(11):
        x_start = max(0, i * box_width - 2)
        x_end = min(width, (i + 1) * box_width + 2)
        digit_box = clean_image[:, x_start:x_end]
        digit_images.append(digit_box)
    
    return digit_images

def main():
    # Hide root window
    root = tk.Tk()
    root.withdraw()
    
    # Select image
    file_path = filedialog.askopenfilename(
        title="Select OMR Sheet Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
    )
    
    if not file_path:
        print("No file selected")
        return
    
    # Load and resize image
    image = cv2.imread(file_path)
    if image is None:
        print("Failed to load image")
        return
    
    resized = cv2.resize(image, (WARPED_WIDTH, WARPED_HEIGHT))
    
    # Extract ROI
    x = ROI_COORDINATES['x']
    y = ROI_COORDINATES['y']
    w = ROI_COORDINATES['width']
    h = ROI_COORDINATES['height']
    
    roi = resized[y:y+h, x:x+w]
    
    # Preprocess
    clean_image, binary, grid_lines, clean_binary = preprocess_for_ocr(roi)
    
    # Segment digits
    digit_boxes = segment_digits(clean_image)
    
    # Initialize EasyOCR
    print("Initializing EasyOCR...")
    reader = easyocr.Reader(['en'], gpu=False)
    
    # Recognize each digit
    print("\n" + "="*60)
    print("DIGIT RECOGNITION RESULTS:")
    print("="*60)
    
    recognized_digits = []
    for idx, digit_box in enumerate(digit_boxes):
        try:
            results = reader.readtext(
                digit_box,
                allowlist='0123456789',
                detail=1,
                paragraph=False
            )
            
            if results:
                best_result = max(results, key=lambda x: x[2])
                text = best_result[1]
                confidence = best_result[2]
                digits = re.sub(r'[^0-9]', '', text)
                
                if digits and confidence > 0.3:
                    recognized_digits.append(digits[0])
                    print(f"Digit {idx+1}: '{digits[0]}' (confidence: {confidence:.2f})")
                else:
                    recognized_digits.append('0')
                    print(f"Digit {idx+1}: '0' (low confidence: {confidence:.2f})")
            else:
                recognized_digits.append('0')
                print(f"Digit {idx+1}: '0' (no detection)")
                
        except Exception as e:
            recognized_digits.append('0')
            print(f"Digit {idx+1}: '0' (error: {str(e)})")
    
    final_result = ''.join(recognized_digits)
    print("="*60)
    print(f"FINAL RESULT: {final_result}")
    print("="*60 + "\n")
    
    # Display images
    roi_large = cv2.resize(roi, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    clean_large = cv2.resize(clean_image, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    
    cv2.imshow('1. Original ROI (4x)', roi_large)
    cv2.imshow('2. Binary', cv2.resize(binary, None, fx=4, fy=4))
    cv2.imshow('3. Detected Grid Lines', cv2.resize(grid_lines, None, fx=4, fy=4))
    cv2.imshow('4. Clean Binary', cv2.resize(clean_binary, None, fx=4, fy=4))
    cv2.imshow('5. Final Clean (4x)', clean_large)
    
    # Display individual digit boxes
    for idx, digit_box in enumerate(digit_boxes):
        digit_large = cv2.resize(digit_box, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        cv2.imshow(f'Digit {idx+1}: {recognized_digits[idx]}', digit_large)
    
    print("Press any key to close windows...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
