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
    detector = CrabDetector('runs/detect/train4/weights/best.pt')
    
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
        detections = detector.detect(filtered_frame)

        print(f"Number of detections: {len(detections)}")
        for detection in detections:
            print(f"Detection: {detection}")

        # Draw bounding boxes and count
        invasive_count = 0
        invasive_classes = ['green european crab']
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            cv2.rectangle(filtered_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{detection['class']} {detection['confidence']:.2f}"
            cv2.putText(filtered_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if detection['class'] in invasive_classes and detection['confidence'] > 0.6:
                invasive_count += 1
        
        # Display HUD
        cv2.putText(filtered_frame, f'Invasive Count: {invasive_count}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Save output with unique name
        output_filename = f"output_{os.path.splitext(image_file)[0]}.jpg"
        cv2.imwrite(output_filename, filtered_frame)
        print(f"Detection complete for {image_file}. Invasive count: {invasive_count}. Image saved as {output_filename}")

if __name__ == '__main__':
    main()
