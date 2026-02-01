#!/usr/bin/env python3
"""
Script to download the crab detection dataset from Roboflow.
"""

try:
    import roboflow
    from roboflow import Roboflow
except ImportError:
    print("Roboflow not installed. Please run: pip install roboflow")
    exit(1)

def main():
    rf = Roboflow(api_key="FoDW9NklONjp71IJw2Ev")
    project = rf.workspace("rov-burner-8").project("mate-rov-2026-european-green-crab-computer-vision-model-vkrz4-s3u0y-mgyeg-jmvuo")
    version = project.version(1)
    dataset = version.download("yolov8")

    print("Dataset downloaded successfully!")
    print(f"Dataset location: {dataset.location}")

if __name__ == '__main__':
    main()
