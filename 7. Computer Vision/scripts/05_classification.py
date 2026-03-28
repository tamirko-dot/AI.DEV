"""
Image Classification - Categorize entire images using YOLOv8-Cls.

Assigns a single label to an image from 1000+ ImageNet categories.
Shows top-5 predictions with confidence scores.

Usage: python 05_classification.py [image_path]
       Defaults to 'image2.jpg' in the parent directory.
"""

from ultralytics import YOLO
import os
import sys


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), "..", "image2.jpg"
    )

    if not os.path.exists(image_path):
        print(f"ERROR: Image file '{image_path}' not found")
        return

    model = YOLO("yolov8s-cls.pt")
    results = model(image_path)

    top_class_index = results[0].probs.top1
    class_names = results[0].names

    print(f"Predicted Class: {class_names[top_class_index]}")
    print(f"Class Index: {top_class_index}")

    top5_indices = results[0].probs.top5
    top5_conf = results[0].probs.top5conf

    print("\nTop 5 Predictions:")
    for idx, conf in zip(top5_indices, top5_conf):
        print(f"  {class_names[idx]}: {conf:.2%}")


if __name__ == "__main__":
    main()
