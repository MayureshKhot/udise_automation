#!/usr/bin/env python3
"""
OCR Debug Tool - Test OCR on a single image and see preprocessing steps
"""

import cv2
import numpy as np
import pytesseract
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
    """Preprocess the ROI for better OCR accuracy."""
    # Convert to grayscale
    gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
    
    # Increase contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    
    # Apply Otsu's thresholding for better binarization
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Invert if background is dark
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    
    # Only remove very thin lines (grid lines) without affecting digits
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    detect_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    detect_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
    
    grid_lines = cv2.add(detect_horizontal, detect_vertical)
    clean_image = cv2.subtract(binary, grid_lines)
    
    # Apply slight dilation to make digits more solid
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    clean_image = cv2.dilate(clean_image, kernel_dilate, iterations=1)
    
    return clean_image, gray, binary, grid_lines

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
    processed, gray, binary, grid_lines = preprocess_for_ocr(roi)
    
    # Run OCR with different configs
    configs = [
        ('PSM 7 (Single line)', '--psm 7 -c tessedit_char_whitelist=0123456789 --oem 3'),
        ('PSM 6 (Block)', '--psm 6 -c tessedit_char_whitelist=0123456789 --oem 3'),
        ('PSM 8 (Word)', '--psm 8 -c tessedit_char_whitelist=0123456789 --oem 3'),
    ]
    
    print("\n" + "="*60)
    print("OCR RESULTS:")
    print("="*60)
    
    for name, config in configs:
        text = pytesseract.image_to_string(processed, config=config)
        digits = re.sub(r'[^0-9]', '', text)
        print(f"{name}: '{text.strip()}' -> Digits: '{digits}'")
    
    print("="*60 + "\n")
    
    # Display images
    roi_large = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    processed_large = cv2.resize(processed, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    
    cv2.imshow('1. Original ROI (3x)', roi_large)
    cv2.imshow('2. Grayscale', cv2.resize(gray, None, fx=3, fy=3))
    cv2.imshow('3. Binary', cv2.resize(binary, None, fx=3, fy=3))
    cv2.imshow('4. Grid Lines Detected', cv2.resize(grid_lines, None, fx=3, fy=3))
    cv2.imshow('5. Final Processed (3x)', processed_large)
    
    print("Press any key to close windows...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
