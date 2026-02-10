#!/usr/bin/env python3
"""
ROI Coordinate Finder Tool
This tool helps you find the correct coordinates for the UDISE code box.
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os

# Current warped dimensions (same as main app)
WARPED_WIDTH = 1000
WARPED_HEIGHT = 1400

# Corner marker detection parameters
CORNER_MARKER_MIN_AREA = 100
CORNER_MARKER_MAX_AREA = 2000

class CoordinateFinder:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("UDISE ROI Coordinate Finder")
        self.root.geometry("1400x900")
        
        self.image = None
        self.warped_image = None
        self.display_image = None
        self.photo = None
        
        # ROI selection variables
        self.start_x = None
        self.start_y = None
        self.end_x = None
        self.end_y = None
        self.rect_id = None
        self.is_drawing = False
        
        # Scale factor for display
        self.scale = 1.0
        
        self.setup_ui()
    
    def setup_ui(self):
        # Top frame for buttons
        top_frame = tk.Frame(self.root)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        
        load_btn = tk.Button(top_frame, text="Load Image", command=self.load_image, 
                            font=("Arial", 12), bg="#4CAF50", fg="white", padx=20, pady=10)
        load_btn.pack(side=tk.LEFT, padx=5)
        
        self.info_label = tk.Label(top_frame, text="Load an OMR sheet image to start", 
                                   font=("Arial", 12))
        self.info_label.pack(side=tk.LEFT, padx=20)
        
        # Canvas for image display
        canvas_frame = tk.Frame(self.root)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.canvas = tk.Canvas(canvas_frame, bg="gray", cursor="cross")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Bind mouse events
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        # Bottom frame for coordinates display
        bottom_frame = tk.Frame(self.root, bg="#f0f0f0")
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
        
        instruction_text = """
INSTRUCTIONS:
1. Click 'Load Image' and select an OMR sheet
2. The image will be resized to standard dimensions
3. Click and drag to draw a rectangle around the UDISE code digit boxes
4. The coordinates will be displayed below
5. Copy the coordinates to udise_verification_tool.py
        """
        
        instruction_label = tk.Label(bottom_frame, text=instruction_text, 
                                    font=("Arial", 10), justify=tk.LEFT, bg="#f0f0f0")
        instruction_label.pack(pady=5)
        
        self.coord_label = tk.Label(bottom_frame, text="Coordinates will appear here", 
                                    font=("Arial", 14, "bold"), fg="blue", bg="#f0f0f0")
        self.coord_label.pack(pady=10)
        
        self.code_label = tk.Label(bottom_frame, text="", 
                                   font=("Courier", 11), fg="green", bg="#f0f0f0")
        self.code_label.pack(pady=5)
    
    def find_corner_markers(self, image):
        """Detect the 4 corner markers on the OMR sheet."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        corner_candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if CORNER_MARKER_MIN_AREA < area < CORNER_MARKER_MAX_AREA:
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.3:
                        corner_candidates.append(contour)
        
        if len(corner_candidates) < 4:
            return None
        
        centroids = []
        for contour in corner_candidates:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centroids.append([cx, cy])
        
        centroids = np.array(centroids, dtype=np.float32)
        sum_coords = centroids.sum(axis=1)
        diff_coords = np.diff(centroids, axis=1).flatten()
        
        top_left = centroids[np.argmin(sum_coords)]
        bottom_right = centroids[np.argmax(sum_coords)]
        top_right = centroids[np.argmin(diff_coords)]
        bottom_left = centroids[np.argmax(diff_coords)]
        
        return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)
    
    def align_image(self, image):
        """Resize image to standard dimensions without perspective correction."""
        # Just resize to standard dimensions, no warping
        return cv2.resize(image, (WARPED_WIDTH, WARPED_HEIGHT))
    
    def load_image(self):
        """Load and process an image."""
        file_path = filedialog.askopenfilename(
            title="Select OMR Sheet Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            # Load image
            self.image = cv2.imread(file_path)
            if self.image is None:
                messagebox.showerror("Error", "Failed to load image")
                return
            
            # Apply perspective correction
            self.info_label.config(text="Processing image...")
            self.root.update()
            
            self.warped_image = self.align_image(self.image)
            
            # Display the warped image
            self.display_warped_image()
            
            self.info_label.config(text="Draw a rectangle around the UDISE code digit boxes")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image: {str(e)}")
    
    def display_warped_image(self):
        """Display the warped image on canvas."""
        if self.warped_image is None:
            return
        
        # Calculate scale to fit canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width < 100:  # Canvas not yet rendered
            canvas_width = 1200
            canvas_height = 800
        
        scale_w = canvas_width / WARPED_WIDTH
        scale_h = canvas_height / WARPED_HEIGHT
        self.scale = min(scale_w, scale_h) * 0.9  # 90% to leave some margin
        
        display_width = int(WARPED_WIDTH * self.scale)
        display_height = int(WARPED_HEIGHT * self.scale)
        
        # Resize for display
        self.display_image = cv2.resize(self.warped_image, (display_width, display_height))
        
        # Convert to RGB for display
        rgb_image = cv2.cvtColor(self.display_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        self.photo = ImageTk.PhotoImage(pil_image)
        
        # Clear canvas and display image
        self.canvas.delete("all")
        self.canvas.create_image(canvas_width // 2, canvas_height // 2, 
                                image=self.photo, anchor=tk.CENTER)
    
    def on_mouse_down(self, event):
        """Handle mouse button press."""
        if self.warped_image is None:
            return
        
        self.is_drawing = True
        self.start_x = event.x
        self.start_y = event.y
        
        # Remove previous rectangle
        if self.rect_id:
            self.canvas.delete(self.rect_id)
    
    def on_mouse_drag(self, event):
        """Handle mouse drag."""
        if not self.is_drawing or self.warped_image is None:
            return
        
        # Remove previous rectangle
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        
        # Draw new rectangle
        self.rect_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, event.x, event.y,
            outline="red", width=3
        )
    
    def on_mouse_up(self, event):
        """Handle mouse button release."""
        if not self.is_drawing or self.warped_image is None:
            return
        
        self.is_drawing = False
        self.end_x = event.x
        self.end_y = event.y
        
        # Calculate coordinates in original warped image scale
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        # Get image position on canvas (centered)
        display_width = int(WARPED_WIDTH * self.scale)
        display_height = int(WARPED_HEIGHT * self.scale)
        
        offset_x = (canvas_width - display_width) // 2
        offset_y = (canvas_height - display_height) // 2
        
        # Convert to image coordinates
        x1 = int((min(self.start_x, self.end_x) - offset_x) / self.scale)
        y1 = int((min(self.start_y, self.end_y) - offset_y) / self.scale)
        x2 = int((max(self.start_x, self.end_x) - offset_x) / self.scale)
        y2 = int((max(self.start_y, self.end_y) - offset_y) / self.scale)
        
        # Ensure coordinates are within bounds
        x1 = max(0, min(x1, WARPED_WIDTH))
        y1 = max(0, min(y1, WARPED_HEIGHT))
        x2 = max(0, min(x2, WARPED_WIDTH))
        y2 = max(0, min(y2, WARPED_HEIGHT))
        
        width = x2 - x1
        height = y2 - y1
        
        # Display coordinates
        coord_text = f"x={x1}, y={y1}, width={width}, height={height}"
        self.coord_label.config(text=coord_text)
        
        # Display code to copy
        code_text = f"""ROI_COORDINATES = {{
    'x': {x1},
    'y': {y1},
    'width': {width},
    'height': {height}
}}"""
        self.code_label.config(text=code_text)
        
        print("\n" + "="*60)
        print("Copy these coordinates to udise_verification_tool.py:")
        print("="*60)
        print(code_text)
        print("="*60 + "\n")
    
    def run(self):
        """Start the application."""
        self.root.mainloop()

if __name__ == "__main__":
    app = CoordinateFinder()
    app.run()
