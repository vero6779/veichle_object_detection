import os
import time
from PIL import Image
from utils.detector import YOLOModel
from utils.visualization import draw_boxes

def main():
    print("--- YOLO Local Testing Script ---")
    
    # Initialize Model
    detector = YOLOModel()

    demo_image_path = "assets/demo.png"
    if not os.path.exists(demo_image_path):
        print(f"Error: {demo_image_path} not found.")
        return

    print(f"Loading image {demo_image_path}...")
    image = Image.open(demo_image_path).convert("RGB")

    print("Running inference...")
    start_time = time.time()
    detections = detector.predict(image, conf_threshold=0.25)
    end_time = time.time()
    
    print(f"Inference completed in {end_time - start_time:.3f} seconds.")
    print(f"Detected {len(detections)} objects:")
    for d in detections:
        print(f"- {d['class_name']} ({d['confidence']:.2f}) at {d['box']}")

    # Draw boxes
    annotated_image_np = draw_boxes(image, detections)
    annotated_image = Image.fromarray(annotated_image_np)

    output_path = "output.jpg"
    annotated_image.save(output_path)
    print(f"Annotated image saved to {output_path}")

if __name__ == "__main__":
    main()
