"""
Static Image Detection - Detect objects in an image file and save results.

Runs YOLOv8 on a static image, prints a detection summary with class counts,
saves the annotated result, and displays it.

Usage: python 07_static_detection.py [image_path] [output_path]
       Defaults to 'Image.jpg' -> 'output_detected.jpg' in the parent directory.
"""

from ultralytics import YOLO
import cv2
import os
import sys


def main():
    parent_dir = os.path.join(os.path.dirname(__file__), "..")
    image_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        parent_dir, "Image.jpg"
    )
    output_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        parent_dir, "output_detected.jpg"
    )

    if not os.path.exists(image_path):
        print(f"ERROR: Image file '{image_path}' not found")
        return

    model = YOLO("yolov8s.pt")
    results = model(image_path)

    boxes = results[0].boxes
    names = results[0].names
    class_counts = {}
    for box in boxes:
        cls_name = names[int(box.cls[0])]
        conf = float(box.conf[0])
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        print(f"  Detected: {cls_name} (confidence: {conf:.2%})")

    print(f"\nSummary: {len(boxes)} objects detected")
    for cls_name, count in sorted(class_counts.items()):
        print(f"  {cls_name}: {count}")

    annotated = results[0].plot()
    cv2.imwrite(output_path, annotated)
    print(f"\nSaved annotated image to: {output_path}")

    cv2.imshow("Detection Result", annotated)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
