#!/usr/bin/env python3
"""
Script to augment training data for crab detection.
This script applies various augmentations to images in datasets/train/images and datasets/val/images,
saving the augmented versions to datasets/train/images_augmented and datasets/val/images_augmented respectively.
"""

import os
import sys
from pathlib import Path

# Add src to path for importing augmentation module
sys.path.append(str(Path(__file__).parent / 'src'))

from augmentation import augment_dataset

def main():
    base_dir = Path(__file__).parent

    # Define input and output directories
    train_input = base_dir / 'datasets' / 'train' / 'images'
    train_output = base_dir / 'datasets' / 'train' / 'images_augmented'

    val_input = base_dir / 'datasets' / 'val' / 'images'
    val_output = base_dir / 'datasets' / 'val' / 'images_augmented'

    print("Starting data augmentation...")

    # Augment training data
    if train_input.exists():
        print(f"Augmenting training data from {train_input} to {train_output}")
        augment_dataset(str(train_input), str(train_output))
    else:
        print(f"Warning: Training input directory {train_input} does not exist. Skipping training augmentation.")

    # Augment validation data
    if val_input.exists():
        print(f"Augmenting validation data from {val_input} to {val_output}")
        augment_dataset(str(val_input), str(val_output))
    else:
        print(f"Warning: Validation input directory {val_input} does not exist. Skipping validation augmentation.")

    print("Data augmentation complete!")

if __name__ == '__main__':
    main()
