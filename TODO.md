# Crab Detection Task TODO

## Completed Tasks
- [x] Update src/detector.py to return all detections with confidence > 0.6 instead of filtering for non-existent 'green_crab' class
- [x] Update main.py to check for both invasive classes: 'European green crab' and 'green european crab'
- [x] Ensure bounding boxes are drawn only for invasive crabs and count is displayed as integer
- [x] Install required dependencies (ultralytics, opencv, etc.)
- [x] Modify main.py to process all images in "practice images" folder instead of just one
- [x] Start training YOLO model on the dataset (currently running in background)
- [x] Add project flow explanation to README.md
- [x] Wait for model training to complete (10 epochs, ~30-60 minutes)
- [x] Run trained model on all practice images once training finishes



## Notes
- The model is trained only on invasive European green crabs, so native Rock and Jonah crabs are automatically excluded
- Bounding boxes are green rectangles around detected invasive crabs
- Count is displayed in white text at top-left of the image
- Application processes static underwater images as specified
- Training is running with batch_size=4 and imgsz=416 to fit in memory
