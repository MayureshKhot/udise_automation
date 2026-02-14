#!/usr/bin/env python3
"""
UDISE CNN-Based Verification Tool
A simple Tkinter application for UDISE code extraction using CNN model
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import threading
import os
from io import BytesIO
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# IMAGE PROCESSING (From CNN Model)
# ============================================================================

class CNNImageProcessor:
    """Handles image processing using CNN model approach"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load the trained CNN model"""
        try:
            logger.info(f"Loading CNN model from {model_path}...")
            self.model = load_model(model_path)
            self.model_path = model_path
            logger.info("Model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            return False
    
    def download_image(self, url, timeout=30):
        """Download image from URL"""
        try:
            response = requests.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            
            image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("Failed to decode image")
            
            return image
        except Exception as e:
            logger.error(f"Failed to download image: {str(e)}")
            return None
    
    def load_local_image(self, path):
        """Load image from local file"""
        try:
            image = cv2.imread(path)
            if image is None:
                raise ValueError(f"Failed to load image from {path}")
            return image
        except Exception as e:
            logger.error(f"Failed to load local image: {str(e)}")
            return None
    
    def remove_grid_lines(self, thresh):
        """Remove grid lines from binary image (from CNN code)"""
        result = thresh.copy()
        
        # Horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        remove_horizontal = cv2.morphologyEx(result, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
        cnts = cv2.findContours(remove_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if len(cnts) == 2 else cnts[1]
        for c in cnts:
            cv2.drawContours(result, [c], -1, (0, 0, 0), 5)
        
        # Vertical lines
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        remove_vertical = cv2.morphologyEx(result, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
        cnts = cv2.findContours(remove_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if len(cnts) == 2 else cnts[1]
        for c in cnts:
            cv2.drawContours(result, [c], -1, (0, 0, 0), 5)
        
        # Clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return result
    
    def sort_contours(self, cnts):
        """Sort contours from left to right"""
        if not cnts:
            return []
        boundingBoxes = [cv2.boundingRect(c) for c in cnts]
        (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes), key=lambda b: b[1][0]))
        return list(cnts)
    
    def preprocess_digit(self, roi):
        """Preprocess digit ROI for CNN model"""
        # Resize to 20x20 while maintaining aspect ratio
        height, width = roi.shape
        if height > width:
            ratio = 20.0 / height
            dim = (int(width * ratio), 20)
        else:
            ratio = 20.0 / width
            dim = (20, int(height * ratio))
        
        resized = cv2.resize(roi, dim, interpolation=cv2.INTER_AREA)
        
        # Pad to 28x28 (MNIST standard)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        x_off = (28 - resized.shape[1]) // 2
        y_off = (28 - resized.shape[0]) // 2
        canvas[y_off:y_off+resized.shape[0], x_off:x_off+resized.shape[1]] = resized
        
        # Normalize
        final_img = canvas / 255.0
        final_img = final_img.reshape(1, 28, 28, 1)
        
        return final_img
    
    def recognize_udise(self, roi_image):
        """Recognize UDISE code from ROI using CNN model"""
        if self.model is None:
            logger.error("Model not loaded")
            return "", None
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
            
            # Threshold (Otsu's method)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Remove grid lines
            thresh = self.remove_grid_lines(thresh)
            
            # Find contours
            cnts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = cnts[0] if len(cnts) == 2 else cnts[1]
            
            # Filter digit contours
            digit_contours = []
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                # Filter: digits should be taller than wide and not too small
                if h > 15 and w > 5 and w < 100:
                    digit_contours.append(c)
            
            if not digit_contours:
                logger.warning("No digits found")
                return "", thresh
            
            # Sort left to right
            digit_contours = self.sort_contours(digit_contours)
            
            logger.info(f"Found {len(digit_contours)} potential digits")
            
            # Recognize each digit
            udise_code = ""
            annotated_image = roi_image.copy()
            
            for c in digit_contours:
                x, y, w, h = cv2.boundingRect(c)
                
                # Extract digit ROI
                digit_roi = thresh[y:y+h, x:x+w]
                
                # Preprocess for model
                processed_digit = self.preprocess_digit(digit_roi)
                
                # Predict
                prediction = self.model.predict(processed_digit, verbose=0)
                digit = np.argmax(prediction)
                confidence = np.max(prediction)
                
                udise_code += str(digit)
                
                # Draw on image
                cv2.rectangle(annotated_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(annotated_image, str(digit), (x, y-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            logger.info(f"Recognized UDISE: {udise_code}")
            return udise_code, annotated_image
            
        except Exception as e:
            logger.error(f"Recognition failed: {str(e)}")
            return "", None

# ============================================================================
# MAIN GUI APPLICATION
# ============================================================================

class UDISECNNApp:
    """Main application for UDISE verification using CNN"""
    
    def __init__(self):
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")
        
        self.root = ctk.CTk()
        self.root.title("UDISE CNN Verification Tool")
        self.root.geometry("1400x900")
        
        self.processor = CNNImageProcessor()
        self.df = None
        self.current_row = 0
        self.excel_file_path = None
        self.current_image = None
        self.display_image = None
        self.roi_coords = None
        
        # ROI selection variables
        self.selecting_roi = False
        self.roi_start = None
        self.roi_rect = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """Create the user interface"""
        # Top frame - Controls
        top_frame = ctk.CTkFrame(self.root)
        top_frame.pack(fill="x", padx=10, pady=10)
        
        # Load buttons
        self.load_excel_btn = ctk.CTkButton(top_frame, text="Load Excel", 
                                            command=self.load_excel, width=120, height=35)
        self.load_excel_btn.pack(side="left", padx=5)
        
        self.load_model_btn = ctk.CTkButton(top_frame, text="Load CNN Model",
                                            command=self.load_model, width=120, height=35)
        self.load_model_btn.pack(side="left", padx=5)
        
        self.progress_label = ctk.CTkLabel(top_frame, text="No file loaded", font=("Arial", 14))
        self.progress_label.pack(side="left", padx=20)
        
        self.model_status = ctk.CTkLabel(top_frame, text="No model loaded", 
                                        font=("Arial", 12), text_color="red")
        self.model_status.pack(side="right", padx=10)
        
        # Main content area
        content_frame = ctk.CTkFrame(self.root)
        content_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left side - Image display
        left_frame = ctk.CTkFrame(content_frame)
        left_frame.pack(side="left", fill="both", expand=True, padx=(10, 5), pady=10)
        
        ctk.CTkLabel(left_frame, text="Image Display", font=("Arial", 16, "bold")).pack(pady=10)
        
        # Canvas for image
        self.canvas = tk.Canvas(left_frame, bg="gray", cursor="cross")
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Bind mouse events for ROI selection
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        instruction_label = ctk.CTkLabel(left_frame, 
                                        text="Click and drag to select UDISE region",
                                        font=("Arial", 11))
        instruction_label.pack(pady=5)
        
        # Right side - Controls and results
        right_frame = ctk.CTkFrame(content_frame)
        right_frame.pack(side="right", fill="y", padx=(5, 10), pady=10)
        right_frame.configure(width=400)
        
        ctk.CTkLabel(right_frame, text="UDISE Code", font=("Arial", 16, "bold")).pack(pady=(20, 10))
        
        self.udise_entry = ctk.CTkEntry(right_frame, placeholder_text="11-digit UDISE code",
                                       width=300, height=40, font=("Arial", 18))
        self.udise_entry.pack(pady=10)
        
        # Buttons
        button_frame = ctk.CTkFrame(right_frame)
        button_frame.pack(pady=20)
        
        self.process_btn = ctk.CTkButton(button_frame, text="Process ROI",
                                        command=self.process_roi, width=200, height=40)
        self.process_btn.pack(pady=5)
        self.process_btn.configure(state="disabled")
        
        self.save_next_btn = ctk.CTkButton(button_frame, text="Save & Next (Enter)",
                                          command=self.save_and_next, width=200, height=40)
        self.save_next_btn.pack(pady=5)
        self.save_next_btn.configure(state="disabled")
        
        self.flag_btn = ctk.CTkButton(button_frame, text="Flag Unreadable (Space)",
                                     command=self.flag_unreadable, width=200, height=40,
                                     fg_color="orange")
        self.flag_btn.pack(pady=5)
        self.flag_btn.configure(state="disabled")
        
        self.prev_btn = ctk.CTkButton(button_frame, text="Previous",
                                     command=self.go_previous, width=200, height=40,
                                     fg_color="gray")
        self.prev_btn.pack(pady=5)
        self.prev_btn.configure(state="disabled")
        
        # Processed image display
        ctk.CTkLabel(right_frame, text="Processed Image", font=("Arial", 14, "bold")).pack(pady=(20, 10))
        
        self.processed_label = ctk.CTkLabel(right_frame, text="No processed image")
        self.processed_label.pack(pady=10)
        
        # Status
        self.status_label = ctk.CTkLabel(right_frame, text="Ready", font=("Arial", 12))
        self.status_label.pack(pady=20)
        
        # Keyboard shortcuts
        self.root.bind('<Return>', lambda e: self.save_and_next())
        self.root.bind('<space>', lambda e: self.flag_unreadable())
    
    def load_excel(self):
        """Load Excel file"""
        file_path = filedialog.askopenfilename(
            title="Select Excel File",
            filetypes=[("Excel files", "*.xlsx *.xls")]
        )
        
        if not file_path:
            return
        
        try:
            self.df = pd.read_excel(file_path)
            self.excel_file_path = file_path
            
            # Validate columns
            if 'Original Image Path' not in self.df.columns:
                messagebox.showerror("Error", "Excel must contain 'Original Image Path' column")
                return
            
            # Add UDISE Code column if needed
            if 'UDISE Code' not in self.df.columns:
                self.df['UDISE Code'] = ''
            
            self.df['UDISE Code'] = self.df['UDISE Code'].astype(str).replace('nan', '')
            
            # Find first unprocessed row
            self.current_row = 0
            for idx, row in self.df.iterrows():
                if pd.isna(row['UDISE Code']) or row['UDISE Code'] == '' or row['UDISE Code'] == 'nan':
                    self.current_row = idx
                    break
            
            self.load_current_image()
            self.progress_label.configure(text=f"Row {self.current_row + 1} of {len(self.df)}")
            
            messagebox.showinfo("Success", f"Loaded {len(self.df)} records")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load Excel: {str(e)}")
    
    def load_model(self):
        """Load CNN model"""
        model_path = filedialog.askopenfilename(
            title="Select CNN Model",
            filetypes=[("H5 Model", "*.h5"), ("All files", "*.*")]
        )
        
        if not model_path:
            return
        
        if self.processor.load_model(model_path):
            self.model_status.configure(text="Model loaded ✓", text_color="green")
            self.process_btn.configure(state="normal")
            messagebox.showinfo("Success", "CNN model loaded successfully")
        else:
            messagebox.showerror("Error", "Failed to load model")
    
    def load_current_image(self):
        """Load current row's image"""
        if self.df is None or self.current_row >= len(self.df):
            return
        
        self.status_label.configure(text="Loading image...")
        self.root.update()
        
        def load_in_thread():
            try:
                image_path = self.df.iloc[self.current_row]['Original Image Path']
                
                # Check if URL or local path
                if image_path.startswith('http://') or image_path.startswith('https://'):
                    image = self.processor.download_image(image_path)
                else:
                    image = self.processor.load_local_image(image_path)
                
                if image is not None:
                    self.current_image = image
                    self.display_full_image()
                    self.status_label.configure(text="Image loaded. Draw ROI around UDISE code")
                else:
                    self.status_label.configure(text="Failed to load image")
                    
            except Exception as e:
                logger.error(f"Image loading error: {str(e)}")
                self.status_label.configure(text=f"Error: {str(e)}")
        
        thread = threading.Thread(target=load_in_thread, daemon=True)
        thread.start()
    
    def display_full_image(self):
        """Display full image on canvas"""
        if self.current_image is None:
            return
        
        # Get canvas size
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width < 100:
            canvas_width = 800
            canvas_height = 600
        
        # Calculate scale
        img_height, img_width = self.current_image.shape[:2]
        scale_w = canvas_width / img_width
        scale_h = canvas_height / img_height
        scale = min(scale_w, scale_h) * 0.95
        
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        # Resize and convert
        resized = cv2.resize(self.current_image, (new_width, new_height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self.display_image = ImageTk.PhotoImage(pil_img)
        
        # Display
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2,
                                image=self.display_image, anchor=tk.CENTER)
        
        # Store scale for ROI calculation
        self.image_scale = scale
        self.image_offset = ((canvas_width - new_width) // 2, (canvas_height - new_height) // 2)
    
    def on_mouse_down(self, event):
        """Handle mouse button press"""
        if self.current_image is None:
            return
        
        self.selecting_roi = True
        self.roi_start = (event.x, event.y)
        
        if self.roi_rect:
            self.canvas.delete(self.roi_rect)
    
    def on_mouse_drag(self, event):
        """Handle mouse drag"""
        if not self.selecting_roi:
            return
        
        if self.roi_rect:
            self.canvas.delete(self.roi_rect)
        
        self.roi_rect = self.canvas.create_rectangle(
            self.roi_start[0], self.roi_start[1], event.x, event.y,
            outline="red", width=3
        )
    
    def on_mouse_up(self, event):
        """Handle mouse button release"""
        if not self.selecting_roi:
            return
        
        self.selecting_roi = False
        
        # Calculate ROI coordinates in original image
        x1 = int((min(self.roi_start[0], event.x) - self.image_offset[0]) / self.image_scale)
        y1 = int((min(self.roi_start[1], event.y) - self.image_offset[1]) / self.image_scale)
        x2 = int((max(self.roi_start[0], event.x) - self.image_offset[0]) / self.image_scale)
        y2 = int((max(self.roi_start[1], event.y) - self.image_offset[1]) / self.image_scale)
        
        # Ensure within bounds
        img_height, img_width = self.current_image.shape[:2]
        x1 = max(0, min(x1, img_width))
        y1 = max(0, min(y1, img_height))
        x2 = max(0, min(x2, img_width))
        y2 = max(0, min(y2, img_height))
        
        self.roi_coords = (x1, y1, x2, y2)
        self.status_label.configure(text=f"ROI selected: {x2-x1}x{y2-y1} pixels")
        logger.info(f"ROI coordinates: {self.roi_coords}")
    
    def process_roi(self):
        """Process the selected ROI"""
        if self.current_image is None or self.roi_coords is None:
            messagebox.showwarning("Warning", "Please select an ROI first")
            return
        
        if self.processor.model is None:
            messagebox.showwarning("Warning", "Please load a CNN model first")
            return
        
        self.status_label.configure(text="Processing...")
        self.root.update()
        
        try:
            # Extract ROI
            x1, y1, x2, y2 = self.roi_coords
            roi = self.current_image[y1:y2, x1:x2]
            
            # Recognize UDISE
            udise_code, annotated = self.processor.recognize_udise(roi)
            
            # Update entry
            self.udise_entry.delete(0, 'end')
            self.udise_entry.insert(0, udise_code)
            
            # Display processed image
            if annotated is not None:
                self.display_processed_image(annotated)
            
            # Enable save button
            self.save_next_btn.configure(state="normal")
            self.flag_btn.configure(state="normal")
            self.prev_btn.configure(state="normal")
            
            self.status_label.configure(text=f"Recognized: {udise_code}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Processing failed: {str(e)}")
            logger.error(f"Processing error: {str(e)}")
    
    def display_processed_image(self, image):
        """Display processed image"""
        try:
            # Resize for display
            height, width = image.shape[:2]
            max_size = 300
            scale = min(max_size/width, max_size/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            resized = cv2.resize(image, (new_width, new_height))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(pil_img)
            
            self.processed_label.configure(image=photo, text="")
            self.processed_label.image = photo
            
        except Exception as e:
            logger.error(f"Display error: {str(e)}")
    
    def save_and_next(self):
        """Save current entry and move to next"""
        if self.df is None:
            return
        
        udise_code = self.udise_entry.get().strip()
        
        if len(udise_code) != 11 or not udise_code.isdigit():
            messagebox.showwarning("Invalid", "UDISE code must be 11 digits")
            return
        
        # Save
        self.df.at[self.current_row, 'UDISE Code'] = udise_code
        self.df.to_excel(self.excel_file_path, index=False)
        
        # Next
        self.current_row += 1
        
        if self.current_row >= len(self.df):
            messagebox.showinfo("Complete", "All records processed!")
            return
        
        self.load_current_image()
        self.progress_label.configure(text=f"Row {self.current_row + 1} of {len(self.df)}")
        self.roi_coords = None
        self.udise_entry.delete(0, 'end')
        self.processed_label.configure(image='', text="No processed image")
    
    def flag_unreadable(self):
        """Flag as unreadable"""
        if self.df is None:
            return
        
        self.df.at[self.current_row, 'UDISE Code'] = 'UNREADABLE'
        self.df.to_excel(self.excel_file_path, index=False)
        
        self.current_row += 1
        
        if self.current_row >= len(self.df):
            messagebox.showinfo("Complete", "All records processed!")
            return
        
        self.load_current_image()
        self.progress_label.configure(text=f"Row {self.current_row + 1} of {len(self.df)}")
        self.roi_coords = None
        self.udise_entry.delete(0, 'end')
        self.processed_label.configure(image='', text="No processed image")
    
    def go_previous(self):
        """Go to previous row"""
        if self.df is None or self.current_row <= 0:
            return
        
        self.current_row -= 1
        self.load_current_image()
        self.progress_label.configure(text=f"Row {self.current_row + 1} of {len(self.df)}")
        self.roi_coords = None
        self.udise_entry.delete(0, 'end')
        self.processed_label.configure(image='', text="No processed image")
    
    def run(self):
        """Start the application"""
        self.root.mainloop()

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    app = UDISECNNApp()
    app.run()

if __name__ == "__main__":
    main()
