import cv2
import numpy as np

def draw_boxes(image, detections):
    """
    Draw bounding boxes and labels on an image.
    Expects image as a numpy array (RGB or BGR depending on input, assumes RGB for PIL conversion).
    Returns an annotated numpy array image.
    """
    # Create a copy so we don't modify the original
    if isinstance(image, np.ndarray):
        img = image.copy()
    else:
        # Assuming PIL Image
        img = np.array(image)

    # Adaptive thickness and font scaling based on image size
    h, w = img.shape[:2]
    thickness = max(1, int(max(h, w) / 500))
    font_scale = max(0.5, max(h, w) / 1000)

    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        conf = det["confidence"]
        cls_name = det["class_name"]

        # Color: Light Blue for bounding boxes (BGR: 255, 144, 30 -> RGB: 30, 144, 255)
        box_color = (30, 144, 255)
        text_color = (255, 255, 255)

        # Draw Bounding Box
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, thickness)

        # Label Text
        label = f"{cls_name} {conf:.2f}"
        
        # Get text size for background box
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Draw background box for text
        cv2.rectangle(img, (x1, y1 - text_h - baseline - 5), (x1 + text_w, y1), box_color, -1)
        
        # Draw text
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)

    return img
