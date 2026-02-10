#!/usr/bin/env python3
"""
UDISE Code Verification Tool - Human-in-the-Loop Automation
A desktop application for verifying handwritten UDISE codes from scanned OMR sheets.

Author: Senior Python Computer Vision Engineer
Dependencies: customtkinter, opencv-python, easyocr, pandas, openpyxl, requests, Pillow
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import customtkinter as ctk
import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageTk
import easyocr
import threading
import queue
import time
import os
from io import BytesIO
import logging
import re

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION CONSTANTS - ADJUST THESE FOR YOUR OMR SHEET LAYOUT
# ============================================================================

# ROI coordinates for UDISE code box (after perspective correction)
# Format: (x, y, width, height) relative to warped image (1000x1400)
ROI_COORDINATES = {
    'x': 76,      # Left edge of UDISE box
    'y': 331,     # Top edge of UDISE box  
    'width': 249, # Width of UDISE box (just the digit boxes)
    'height': 43  # Height of UDISE box (just the numbers, not bubbles)
}

# Warped image dimensions (standardized size after perspective correction)
WARPED_WIDTH = 1000
WARPED_HEIGHT = 1400

# Corner marker detection parameters
CORNER_MARKER_MIN_AREA = 100
CORNER_MARKER_MAX_AREA = 2000

# Threading and caching settings
PREFETCH_BUFFER_SIZE = 5
AUTOSAVE_INTERVAL = 10  # Save every N entries

# ============================================================================
# IMAGE PROCESSING ENGINE
# ============================================================================

class ImageProcessor:
    """Handles all computer vision operations for OMR sheet processing."""
    
    def __init__(self):
        # Initialize EasyOCR with English language (includes digits)
        # This will download the model on first run
        logger.info("Initializing EasyOCR (this may take a moment on first run)...")
        self.reader = easyocr.Reader(['en'], gpu=False)
        logger.info("EasyOCR initialized successfully")
        
    def load_image(self, path):
        """Load image from URL or local file path."""
        try:
            # Check if it's a URL
            if path.startswith('http://') or path.startswith('https://'):
                return self.download_image(path)
            else:
                # Load from local file
                if os.path.exists(path):
                    image = cv2.imread(path)
                    if image is None:
                        raise ValueError(f"Failed to load image from {path}")
                    return image
                else:
                    logger.error(f"File not found: {path}")
                    return None
        except Exception as e:
            logger.error(f"Failed to load image from {path}: {str(e)}")
            return None
        
    def download_image(self, url, timeout=10):
        """Download image from URL and return as OpenCV format."""
        try:
            response = requests.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            
            # Convert to OpenCV format
            image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("Failed to decode image")
                
            return image
            
        except Exception as e:
            logger.error(f"Failed to download image from {url}: {str(e)}")
            return None
    
    def find_corner_markers(self, image):
        """Detect the 4 corner markers on the OMR sheet."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold to get binary image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area to find corner markers
        corner_candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if CORNER_MARKER_MIN_AREA < area < CORNER_MARKER_MAX_AREA:
                # Check if contour is roughly square/circular
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.3:  # Reasonably circular/square
                        corner_candidates.append(contour)
        
        if len(corner_candidates) < 4:
            logger.warning(f"Found only {len(corner_candidates)} corner markers, expected 4")
            return None
            
        # Get centroids of corner markers
        centroids = []
        for contour in corner_candidates:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centroids.append([cx, cy])
        
        # Sort corners: top-left, top-right, bottom-right, bottom-left
        centroids = np.array(centroids, dtype=np.float32)
        
        # Find corners by position
        sum_coords = centroids.sum(axis=1)
        diff_coords = np.diff(centroids, axis=1).flatten()
        
        top_left = centroids[np.argmin(sum_coords)]
        bottom_right = centroids[np.argmax(sum_coords)]
        top_right = centroids[np.argmin(diff_coords)]
        bottom_left = centroids[np.argmax(diff_coords)]
        
        return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)
    
    def align_image(self, image):
        """Resize image to standard dimensions without perspective correction."""
        # Just resize to standard dimensions, no warping needed
        return cv2.resize(image, (WARPED_WIDTH, WARPED_HEIGHT))
    
    def extract_roi(self, warped_image):
        """Extract the UDISE code region of interest."""
        x = ROI_COORDINATES['x']
        y = ROI_COORDINATES['y']
        w = ROI_COORDINATES['width']
        h = ROI_COORDINATES['height']
        
        # Ensure coordinates are within image bounds
        x = max(0, min(x, warped_image.shape[1] - w))
        y = max(0, min(y, warped_image.shape[0] - h))
        
        roi = warped_image[y:y+h, x:x+w]
        return roi
    
    def preprocess_for_ocr(self, roi_image):
        """Preprocess the ROI to remove grid lines and isolate digits."""
        # Convert to grayscale
        gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Apply binary threshold
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Remove horizontal lines (top and bottom of boxes)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        detect_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
        
        # Remove vertical lines (sides of boxes)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
        detect_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
        
        # Combine all detected lines
        grid_lines = cv2.add(detect_horizontal, detect_vertical)
        
        # Remove grid lines from binary image
        clean_binary = cv2.subtract(binary, grid_lines)
        
        # Apply morphological closing to connect broken parts of digits
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        clean_binary = cv2.morphologyEx(clean_binary, cv2.MORPH_CLOSE, kernel_close)
        
        # Remove small noise
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        clean_binary = cv2.morphologyEx(clean_binary, cv2.MORPH_OPEN, kernel_open)
        
        # Invert back to black text on white background
        clean_image = cv2.bitwise_not(clean_binary)
        
        return clean_image
    
    def segment_digits(self, clean_image):
        """Segment the image into individual digit boxes."""
        height, width = clean_image.shape
        
        # Calculate approximate width of each digit box
        # We have 11 digits, so divide width by 11
        box_width = width // 11
        
        digit_images = []
        for i in range(11):
            # Extract each digit box with some padding
            x_start = max(0, i * box_width - 2)
            x_end = min(width, (i + 1) * box_width + 2)
            
            digit_box = clean_image[:, x_start:x_end]
            digit_images.append(digit_box)
        
        return digit_images
    
    def recognize_digits(self, roi_image):
        """Extract digits using EasyOCR with grid line removal and digit segmentation."""
        try:
            # Preprocess to remove grid lines
            clean_image = self.preprocess_for_ocr(roi_image)
            
            # Segment into individual digit boxes
            digit_boxes = self.segment_digits(clean_image)
            
            # Recognize each digit individually
            recognized_digits = []
            
            for idx, digit_box in enumerate(digit_boxes):
                try:
                    # Run EasyOCR on individual digit
                    results = self.reader.readtext(
                        digit_box,
                        allowlist='0123456789',
                        detail=1,
                        paragraph=False
                    )
                    
                    if results:
                        # Get the highest confidence result
                        best_result = max(results, key=lambda x: x[2])
                        text = best_result[1]
                        confidence = best_result[2]
                        
                        if confidence > 0.3:
                            # Extract only digits
                            digits = re.sub(r'[^0-9]', '', text)
                            if digits:
                                # Take the first digit if multiple found
                                recognized_digits.append(digits[0])
                            else:
                                recognized_digits.append('0')
                        else:
                            recognized_digits.append('0')
                    else:
                        recognized_digits.append('0')
                        
                except Exception as e:
                    logger.warning(f"Failed to recognize digit {idx}: {str(e)}")
                    recognized_digits.append('0')
            
            # Combine all digits
            result = ''.join(recognized_digits)
            
            # If we didn't get 11 digits, try the whole image at once as fallback
            if len(result) != 11 or result == '00000000000':
                logger.info("Trying full image OCR as fallback...")
                results = self.reader.readtext(
                    clean_image,
                    allowlist='0123456789',
                    detail=1,
                    paragraph=False
                )
                
                all_digits = ""
                for (bbox, text, confidence) in results:
                    if confidence > 0.2:
                        digits = re.sub(r'[^0-9]', '', text)
                        all_digits += digits
                
                if len(all_digits) >= 8:  # If we got a reasonable number of digits
                    result = all_digits[:11].ljust(11, '0')
            
            # Ensure exactly 11 digits
            if len(result) < 11:
                result = result.ljust(11, '0')
            elif len(result) > 11:
                result = result[:11]
            
            logger.info(f"OCR Result: {result}")
            return result
            
        except Exception as e:
            logger.error(f"OCR recognition failed: {str(e)}")
            return "00000000000"

# ============================================================================
# IMAGE CACHE AND THREADING MANAGER
# ============================================================================

class ImageCache:
    """Manages image downloading and caching with threading."""
    
    def __init__(self, processor):
        self.processor = processor
        self.cache = {}
        self.download_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.stop_event = threading.Event()
        
        # Start worker threads
        self.workers = []
        for i in range(3):  # 3 download threads
            worker = threading.Thread(target=self._download_worker, daemon=True)
            worker.start()
            self.workers.append(worker)
    
    def _download_worker(self):
        """Worker thread for downloading and processing images."""
        while not self.stop_event.is_set():
            try:
                item = self.download_queue.get(timeout=1)
                if item is None:
                    break
                    
                row_idx, image_path = item
                
                # Load image (from URL or local path)
                image = self.processor.load_image(image_path)
                if image is not None:
                    warped = self.processor.align_image(image)
                    roi = self.processor.extract_roi(warped)
                    predicted_text = self.processor.recognize_digits(roi)
                    
                    # Store in cache
                    self.cache[row_idx] = {
                        'roi_image': roi,
                        'predicted_text': predicted_text,
                        'status': 'ready'
                    }
                else:
                    self.cache[row_idx] = {
                        'roi_image': None,
                        'predicted_text': '',
                        'status': 'error'
                    }
                
                self.result_queue.put(row_idx)
                self.download_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Download worker error: {str(e)}")
    
    def prefetch_images(self, df, current_idx, buffer_size=PREFETCH_BUFFER_SIZE):
        """Queue images for prefetching."""
        for i in range(current_idx, min(current_idx + buffer_size, len(df))):
            if i not in self.cache:
                image_path = df.iloc[i]['Original Image Path']
                self.cache[i] = {'status': 'downloading'}
                self.download_queue.put((i, image_path))
    
    def get_image_data(self, row_idx):
        """Get cached image data for a specific row."""
        return self.cache.get(row_idx, {'status': 'not_found'})
    
    def cleanup(self):
        """Clean up threads and resources."""
        self.stop_event.set()
        for _ in self.workers:
            self.download_queue.put(None)

# ============================================================================
# MAIN GUI APPLICATION
# ============================================================================

class UDISEVerificationApp:
    """Main application class for the UDISE verification tool."""
    
    def __init__(self):
        # Initialize CustomTkinter
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")
        
        self.root = ctk.CTk()
        self.root.title("UDISE Code Verification Tool")
        self.root.geometry("1200x800")
        
        # Initialize components
        self.processor = ImageProcessor()
        self.image_cache = None
        self.df = None
        self.current_row = 0
        self.excel_file_path = None
        self.entries_since_save = 0
        
        self.setup_ui()
        self.bind_keyboard_shortcuts()
        
        # Status tracking
        self.total_processed = 0
        self.start_time = time.time()
    
    def setup_ui(self):
        """Create the user interface."""
        # Main container
        main_frame = ctk.CTkFrame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Top section - File loading and progress
        top_frame = ctk.CTkFrame(main_frame)
        top_frame.pack(fill="x", padx=10, pady=(10, 5))
        
        self.load_button = ctk.CTkButton(
            top_frame, text="Load Excel File", command=self.load_excel_file,
            width=150, height=40
        )
        self.load_button.pack(side="left", padx=10, pady=10)
        
        self.progress_label = ctk.CTkLabel(top_frame, text="No file loaded", font=("Arial", 14))
        self.progress_label.pack(side="left", padx=20, pady=10)
        
        self.stats_label = ctk.CTkLabel(top_frame, text="", font=("Arial", 12))
        self.stats_label.pack(side="right", padx=10, pady=10)
        
        # Progress bar
        self.progress_bar = ctk.CTkProgressBar(main_frame)
        self.progress_bar.pack(fill="x", padx=20, pady=5)
        self.progress_bar.set(0)
        
        # Main content area
        content_frame = ctk.CTkFrame(main_frame)
        content_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left side - Image display
        left_frame = ctk.CTkFrame(content_frame)
        left_frame.pack(side="left", fill="both", expand=True, padx=(10, 5), pady=10)
        
        image_label = ctk.CTkLabel(left_frame, text="Image Display", font=("Arial", 16, "bold"))
        image_label.pack(pady=10)
        
        self.image_label = ctk.CTkLabel(left_frame, text="No image loaded")
        self.image_label.pack(expand=True, pady=20)
        
        # Right side - Input and controls
        right_frame = ctk.CTkFrame(content_frame)
        right_frame.pack(side="right", fill="y", padx=(5, 10), pady=10)
        right_frame.configure(width=400)
        
        input_label = ctk.CTkLabel(right_frame, text="UDISE Code (11 digits)", font=("Arial", 16, "bold"))
        input_label.pack(pady=(20, 10))
        
        self.udise_entry = ctk.CTkEntry(
            right_frame, placeholder_text="Enter 11-digit UDISE code",
            width=300, height=40, font=("Arial", 18)
        )
        self.udise_entry.pack(pady=10)
        
        # Buttons
        button_frame = ctk.CTkFrame(right_frame)
        button_frame.pack(pady=20)
        
        self.save_next_button = ctk.CTkButton(
            button_frame, text="Save & Next (Enter)", command=self.save_and_next,
            width=200, height=40
        )
        self.save_next_button.pack(pady=5)
        
        self.flag_button = ctk.CTkButton(
            button_frame, text="Flag as Unreadable (Space)", command=self.flag_unreadable,
            width=200, height=40, fg_color="orange"
        )
        self.flag_button.pack(pady=5)
        
        self.prev_button = ctk.CTkButton(
            button_frame, text="Previous", command=self.go_previous,
            width=200, height=40, fg_color="gray"
        )
        self.prev_button.pack(pady=5)
        
        # Status area
        status_frame = ctk.CTkFrame(right_frame)
        status_frame.pack(fill="x", pady=20)
        
        self.status_label = ctk.CTkLabel(status_frame, text="Ready", font=("Arial", 12))
        self.status_label.pack(pady=10)
        
        # Initially disable controls
        self.set_controls_enabled(False)
    
    def bind_keyboard_shortcuts(self):
        """Set up keyboard shortcuts."""
        self.root.bind('<Return>', lambda e: self.save_and_next())
        self.root.bind('<space>', lambda e: self.flag_unreadable())
        self.root.bind('<Left>', lambda e: self.go_previous())
        self.root.bind('<Right>', lambda e: self.save_and_next())
        
        # Focus on entry field
        self.udise_entry.bind('<Return>', lambda e: self.save_and_next())
    
    def set_controls_enabled(self, enabled):
        """Enable or disable UI controls."""
        state = "normal" if enabled else "disabled"
        self.save_next_button.configure(state=state)
        self.flag_button.configure(state=state)
        self.prev_button.configure(state=state)
        self.udise_entry.configure(state=state)
    
    def load_excel_file(self):
        """Load Excel file and initialize processing."""
        file_path = filedialog.askopenfilename(
            title="Select Excel File",
            filetypes=[("Excel files", "*.xlsx *.xls")]
        )
        
        if not file_path:
            return
        
        try:
            # Load Excel file
            self.df = pd.read_excel(file_path)
            self.excel_file_path = file_path
            
            # Validate required columns
            required_columns = ['ID', 'Original Image Path']
            missing_columns = [col for col in required_columns if col not in self.df.columns]
            
            if missing_columns:
                messagebox.showerror("Error", f"Excel file must contain these columns: {', '.join(missing_columns)}")
                return
            
            # Add UDISE Code column if it doesn't exist
            if 'UDISE Code' not in self.df.columns:
                self.df['UDISE Code'] = ''
            
            # Convert UDISE Code column to string type to avoid dtype issues
            self.df['UDISE Code'] = self.df['UDISE Code'].astype(str)
            # Replace 'nan' strings with empty strings
            self.df['UDISE Code'] = self.df['UDISE Code'].replace('nan', '')
            
            # Find first unprocessed row
            self.current_row = 0
            for idx, row in self.df.iterrows():
                if pd.isna(row['UDISE Code']) or row['UDISE Code'] == '' or row['UDISE Code'] == 'nan':
                    self.current_row = idx
                    break
            
            # Initialize image cache
            if self.image_cache:
                self.image_cache.cleanup()
            self.image_cache = ImageCache(self.processor)
            
            # Start prefetching
            self.image_cache.prefetch_images(self.df, self.current_row)
            
            # Enable controls and load first image
            self.set_controls_enabled(True)
            self.update_display()
            
            messagebox.showinfo("Success", f"Loaded {len(self.df)} records. Starting from row {self.current_row + 1}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load Excel file: {str(e)}")
            logger.error(f"Excel loading error: {str(e)}")
    
    def update_display(self):
        """Update the display with current row data."""
        if self.df is None or self.current_row >= len(self.df):
            return
        
        # Update progress
        progress = (self.current_row + 1) / len(self.df)
        self.progress_bar.set(progress)
        self.progress_label.configure(text=f"Row {self.current_row + 1} of {len(self.df)}")
        
        # Update stats
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0:
            rate = self.total_processed / elapsed_time * 60  # per minute
            self.stats_label.configure(text=f"Processed: {self.total_processed} | Rate: {rate:.1f}/min")
        
        # Get image data from cache
        image_data = self.image_cache.get_image_data(self.current_row)
        
        if image_data['status'] == 'ready':
            # Display image
            roi_image = image_data['roi_image']
            if roi_image is not None:
                self.display_image(roi_image)
            else:
                self.image_label.configure(text="Failed to load image")
            
            # Set predicted text
            predicted_text = image_data['predicted_text']
            self.udise_entry.delete(0, 'end')
            self.udise_entry.insert(0, predicted_text)
            
            self.status_label.configure(text="Ready for verification")
            
        elif image_data['status'] == 'downloading':
            self.image_label.configure(text="Loading image...")
            self.status_label.configure(text="Downloading and processing image...")
            # Check again in 500ms
            self.root.after(500, self.update_display)
            
        elif image_data['status'] == 'error':
            self.image_label.configure(text="Failed to load image")
            self.udise_entry.delete(0, 'end')
            self.status_label.configure(text="Image loading failed")
            
        else:
            # Start downloading this image
            image_path = self.df.iloc[self.current_row]['Original Image Path']
            self.image_cache.download_queue.put((self.current_row, image_path))
            self.image_cache.cache[self.current_row] = {'status': 'downloading'}
            self.root.after(500, self.update_display)
        
        # Focus on entry field
        self.udise_entry.focus()
        self.udise_entry.select_range(0, 'end')
    
    def display_image(self, cv_image):
        """Display OpenCV image in the GUI."""
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            
            # Resize for display (maintain aspect ratio)
            height, width = rgb_image.shape[:2]
            max_width, max_height = 500, 300
            
            scale = min(max_width/width, max_height/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            resized = cv2.resize(rgb_image, (new_width, new_height))
            
            # Convert to PIL and then to PhotoImage
            pil_image = Image.fromarray(resized)
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            self.image_label.configure(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
        except Exception as e:
            logger.error(f"Image display error: {str(e)}")
            self.image_label.configure(text="Error displaying image")
    
    def save_and_next(self):
        """Save current entry and move to next row."""
        if self.df is None:
            return
        
        # Get and validate input
        udise_code = self.udise_entry.get().strip()
        
        if len(udise_code) != 11 or not udise_code.isdigit():
            messagebox.showwarning("Invalid Input", "UDISE code must be exactly 11 digits")
            return
        
        # Save to dataframe
        self.df.at[self.current_row, 'UDISE Code'] = udise_code
        self.total_processed += 1
        self.entries_since_save += 1
        
        # Auto-save periodically
        if self.entries_since_save >= AUTOSAVE_INTERVAL:
            self.save_excel()
        
        # Move to next row
        self.current_row += 1
        
        if self.current_row >= len(self.df):
            # Finished processing
            self.save_excel()
            messagebox.showinfo("Complete", "All records have been processed!")
            self.set_controls_enabled(False)
            return
        
        # Prefetch more images
        self.image_cache.prefetch_images(self.df, self.current_row)
        
        # Update display
        self.update_display()
    
    def flag_unreadable(self):
        """Flag current entry as unreadable and move to next."""
        if self.df is None:
            return
        
        # Save as "UNREADABLE"
        self.df.at[self.current_row, 'UDISE Code'] = 'UNREADABLE'
        self.total_processed += 1
        self.entries_since_save += 1
        
        # Auto-save periodically
        if self.entries_since_save >= AUTOSAVE_INTERVAL:
            self.save_excel()
        
        # Move to next row
        self.current_row += 1
        
        if self.current_row >= len(self.df):
            # Finished processing
            self.save_excel()
            messagebox.showinfo("Complete", "All records have been processed!")
            self.set_controls_enabled(False)
            return
        
        # Prefetch more images
        self.image_cache.prefetch_images(self.df, self.current_row)
        
        # Update display
        self.update_display()
    
    def go_previous(self):
        """Go back to previous row."""
        if self.df is None or self.current_row <= 0:
            return
        
        self.current_row -= 1
        self.update_display()
    
    def save_excel(self):
        """Save the current dataframe to Excel file."""
        if self.df is None or self.excel_file_path is None:
            return
        
        try:
            self.df.to_excel(self.excel_file_path, index=False)
            self.entries_since_save = 0
            self.status_label.configure(text=f"Saved at {time.strftime('%H:%M:%S')}")
            logger.info(f"Saved Excel file with {self.total_processed} processed entries")
            
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save Excel file: {str(e)}")
            logger.error(f"Excel save error: {str(e)}")
    
    def on_closing(self):
        """Handle application closing."""
        if self.df is not None and self.entries_since_save > 0:
            if messagebox.askyesno("Save Changes", "Do you want to save your changes before closing?"):
                self.save_excel()
        
        if self.image_cache:
            self.image_cache.cleanup()
        
        self.root.destroy()
    
    def run(self):
        """Start the application."""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()


def main():
    """Main function to run the application."""
    try:
        app = UDISEVerificationApp()
        app.run()
    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        messagebox.showerror("Application Error", f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()