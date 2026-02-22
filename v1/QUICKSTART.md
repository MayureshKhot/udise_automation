# Quick Start Guide

## Installation

### 1. Install System Dependencies

```bash
# Install Python tkinter and Tesseract OCR
sudo apt update
sudo apt install python3-tk tesseract-ocr -y
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv udise_env

# Activate virtual environment
source udise_env/bin/activate
```

### 3. Install Python Packages

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
# Make sure virtual environment is activated
source udise_env/bin/activate

# Run the application
python udise_verification_tool.py
```

## Excel File Format

Your Excel file must have these columns:

| Column Name | Description | Example |
|-------------|-------------|---------|
| `ID` | Unique identifier | 1, 2, 3... |
| `Original Image Path` | Path to image (URL or local) | `/path/to/image.jpg` or `https://example.com/image.jpg` |
| `UDISE Code` | Will be filled by the tool | (leave empty) |

### Create Sample Excel File

```bash
python create_sample_excel.py
```

This creates `sample_udise_data.xlsx` with the correct format.

## Workflow

1. **Launch Application**: Run `python udise_verification_tool.py`
2. **Load Excel**: Click "Load Excel File" button
3. **Verify Codes**: 
   - Review the displayed UDISE code region
   - Check/edit the pre-filled 11-digit code
   - Press **Enter** to save and continue
   - Press **Space** to mark as unreadable
4. **Auto-save**: File saves automatically every 10 entries

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| **Enter** | Save current code and go to next |
| **Space** | Flag as unreadable and go to next |
| **Left Arrow** | Go to previous entry |
| **Right Arrow** | Save and go to next |

## Configuration

Edit these constants at the top of `udise_verification_tool.py`:

```python
# ROI coordinates for UDISE code box (after perspective correction)
ROI_COORDINATES = {
    'x': 50,      # Left edge of UDISE box
    'y': 100,     # Top edge of UDISE box  
    'width': 400, # Width of UDISE box
    'height': 80  # Height of UDISE box
}

# Warped image dimensions
WARPED_WIDTH = 1000
WARPED_HEIGHT = 1400

# Performance settings
PREFETCH_BUFFER_SIZE = 5  # Number of images to preload
AUTOSAVE_INTERVAL = 10    # Save every N entries
```

## Troubleshooting

### "No module named 'tkinter'"
```bash
sudo apt install python3-tk
```

### "tesseract is not installed"
```bash
sudo apt install tesseract-ocr
```

### Poor OCR Accuracy
- Adjust `ROI_COORDINATES` to better match your OMR sheet layout
- Ensure images are clear and high resolution
- Check that corner markers are visible for perspective correction

### Images Not Loading
- For URLs: Check internet connection
- For local paths: Verify file paths are correct and accessible
- Check console output for specific error messages

## Tips for Best Results

1. **Image Quality**: Use high-resolution scans (300 DPI or higher)
2. **Corner Markers**: Ensure all 4 corner markers are visible and clear
3. **Batch Processing**: Process images in batches during stable network conditions
4. **Regular Saves**: The tool auto-saves, but you can manually save by closing the app
5. **Resume Work**: The tool automatically resumes from where you left off

## Support

For issues or questions, check the main README.md file for detailed documentation.
