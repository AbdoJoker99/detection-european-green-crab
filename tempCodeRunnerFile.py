import cv2
import os
from src.filters import apply_clahe
from src.detector import CrabDetector

def main():
    # Directory containing practice images
    image_dir = 'practice images'
    
    # Get all PNG files in the directory
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    if not image_files:
        print("No PNG images found in 'practice images' directory.")
        return
    
    # Initialize detector
    detector = CrabDetector('runs/detect/train3/weights/best.pt')
    
    # Process each image
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        print(f"Processing {image_file}...")
        
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not load {image_file}.")
            continue
        
        # Apply filters
        filtered_frame = apply_clahe(frame)
        
        # Detect crabs
        results = detector.detect(filtered_frame)
        
        # Draw bounding boxes and count
        invasive_count = 0
        invasive_classes = ['European green crab', 'green european crab']
        for result in results:
            if result['class'] in invasive_classes and result['confidence'] > 0.6:
