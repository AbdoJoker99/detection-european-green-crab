# Crab Detection Project

This project uses YOLOv8 to detect invasive European Green Crabs in underwater footage.

## Project Structure

- `main.py`: Main entry point that opens the camera and displays the HUD.
- `src/filters.py`: Applies CLAHE to enhance underwater images.
- `src/detector.py`: Handles YOLO model inference and filtering.
- `datasets/data.yaml`: Configuration for dataset paths.
- `models/best.pt`: Trained YOLO model weights.
- `.vscode/launch.json`: VS Code launch configuration for quick start.

## Project Flow

1. **Setup and Data Preparation**
   - Install dependencies: `pip install -r requirements.txt`
   - Download dataset: `python download_dataset.py`
   - Run data augmentation: `python augment_data.py` (generates augmented images for training)
   - Train the model: `yolo train data=datasets/data.yaml model=yolov8n.pt epochs=100 imgsz=640`

2. **Detection Pipeline (Runtime)**
   - Run `python main.py` to process images from `practice images/` directory
   - Load and preprocess images with CLAHE enhancement
   - Run YOLOv8 inference to detect crabs with confidence > 0.6
   - Count and annotate invasive European Green Crabs
   - Save output images with bounding boxes and counts

## Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Download the dataset: `python download_dataset.py`
3. Run data augmentation: `python augment_data.py`
4. Train the model: `yolo train data=datasets/data.yaml model=yolov8n.pt epochs=100 imgsz=640`
5. Run the detection: `python main.py` or press F5 in VS Code

## Usage

The HUD displays the count of invasive crabs detected with confidence > 0.6.
Press 'q' to quit.
