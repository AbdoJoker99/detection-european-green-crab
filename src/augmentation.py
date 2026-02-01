import cv2
import numpy as np
import os
from pathlib import Path

def augment_image(image):
    """
    Apply random augmentations to an image for data augmentation.
    Suitable for underwater crab detection images.
    """
    augmented_images = []

    # Original image
    augmented_images.append(image)

    # Random rotation
    angle = np.random.uniform(-30, 30)
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    rotated = cv2.warpAffine(image, M, (w, h))
    augmented_images.append(rotated)

    # Horizontal flip
    flipped_h = cv2.flip(image, 1)
    augmented_images.append(flipped_h)

    # Vertical flip
    flipped_v = cv2.flip(image, 0)
    augmented_images.append(flipped_v)

    # Brightness and contrast adjustment
    alpha = np.random.uniform(0.8, 1.2)  # Contrast
    beta = np.random.uniform(-30, 30)    # Brightness
    bright_contrast = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    augmented_images.append(bright_contrast)

    # Gaussian blur (simulating underwater distortion)
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    augmented_images.append(blurred)

    return augmented_images

def augment_dataset(input_dir, output_dir, num_augmentations=5):
    """
    Augment all images in input_dir and save to output_dir.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

    for img_file in input_path.iterdir():
        if img_file.suffix.lower() in image_extensions:
            image = cv2.imread(str(img_file))

            augmented_images = augment_image(image)

            base_name = img_file.stem
            ext = img_file.suffix

            # Save original
            cv2.imwrite(str(output_path / f"{base_name}_original{ext}"), image)

            # Save augmentations
            for i, aug_img in enumerate(augmented_images[1:], 1):  # Skip original as it's already saved
                cv2.imwrite(str(output_path / f"{base_name}_aug_{i}{ext}"), aug_img)

    print(f"Augmentation complete. Augmented images saved to {output_dir}")
