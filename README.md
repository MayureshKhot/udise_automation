# UDISE Code Verification Tool

A Human-in-the-Loop automation tool for verifying handwritten UDISE codes from scanned OMR sheets. Built with Python, CustomTkinter, OpenCV, and PaddleOCR.

## Features

- **Modern GUI**: Clean, responsive interface using CustomTkinter
- **Computer Vision Pipeline**: Automatic perspective correction and ROI extraction
- **OCR Integration**: PaddleOCR optimized for handwritten digit recognition
- **Threading**: Background image downloading and processing to prevent UI freezing
- **Data Safety**: Auto-save functionality and resume capability
- **Keyboard Shortcuts**: Fast navigation with Enter, Space, and arrow keys

## Installation

1. **Install Python 3.8+** (if not already installed)

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python udise_verification_tool.py
   ```

## Usage

1. **Prepare Excel File**: Ensure your Excel file has these columns:
   - `ID`: Unique identifier for each record
   - `Original Image Path`: Path to OMR sheet images (can be local file paths or URLs)
   - `UDISE Code`: This column will be populated with verified codes (created automatically if not present)

2. **Load File**: Click "Load Excel File" and select your Excel file

3. **Verify Codes**: 
   - The tool will display the cropped UDISE code region
   - OCR prediction will be pre-filled in the input field
   - Verify/correct the 11-digit code
   - Press **Enter** to save and move to next
   - Press **Space** to flag as unreadable

4. **Auto-save**: Progress is automatically saved every 10 entries

## Keyboard Shortcuts

- **Enter**: Save current entry and go to next
- **Space**: Flag as unreadable and go to next  
- **Left Arrow**: Go to previous entry
- **Right Arrow**: Save and go to next (same as Enter)

## Configuration

### Adjusting ROI Coordinates

If the UDISE code box is in a different position on your OMR sheets, modify the `ROI_COORDINATES` at the top of the script:

```python
ROI_COORDINATES = {
    'x': 50,      # Left edge of UDISE box (pixels from left)
    'y': 100,     # Top edge of UDISE box (pixels from top)
    'width': 400, # Width of UDISE box
    'height': 80  # Height of UDISE box
}
```

### Other Settings

- `WARPED_WIDTH/HEIGHT`: Size of the standardized image after perspective correction
- `CORNER_MARKER_MIN/MAX_AREA`: Size range for detecting corner markers
- `PREFETCH_BUFFER_SIZE`: Number of images to download ahead (default: 5)
- `AUTOSAVE_INTERVAL`: Save frequency (default: every 10 entries)

## Technical Details

### Image Processing Pipeline

1. **Download**: Images are downloaded from URLs using requests
2. **Perspective Correction**: Corner markers are detected and used to warp the image to a standard orientation
3. **ROI Extraction**: The UDISE code region is cropped based on configured coordinates
4. **Preprocessing**: Grid lines are removed using morphological operations
5. **OCR**: PaddleOCR extracts the handwritten digits

### Threading Architecture

- **Main Thread**: Handles GUI and user interactions
- **Worker Threads**: 3 background threads download and process images
- **Prefetch Buffer**: Always keeps 5 images ready for instant display

### Data Management

- **Excel Integration**: Reads from and writes to the same Excel file
- **Column Names**: Uses standard company format (`ID`, `Original Image Path`, `UDISE Code`)
- **Resume Capability**: Automatically starts from the first unprocessed row
- **Auto-save**: Prevents data loss with periodic saves
- **Row Preservation**: Maintains exact row order in the Excel file
- **Flexible Input**: Supports both local file paths and URLs for images

## Troubleshooting

### Common Issues

1. **"Failed to download image"**: Check internet connection and URL validity
2. **"Could not find corner markers"**: Adjust `CORNER_MARKER_MIN/MAX_AREA` values
3. **Poor OCR accuracy**: Adjust ROI coordinates or preprocessing parameters
4. **UI freezing**: Ensure threading is working properly (check console for errors)

### Performance Tips

- Use a stable internet connection for faster image downloads
- Close other applications to free up memory for image processing
- Process images in batches during off-peak hours

## File Structure

```
udise_verification_tool.py  # Main application
requirements.txt           # Python dependencies  
README.md                 # This file
```

## License

This tool is provided as-is for educational and research purposes. Ensure compliance with your organization's data handling policies when processing sensitive information.