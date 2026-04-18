import streamlit as st
import os
from PIL import Image
import numpy as np

# Import custom utils
from utils.detector import YOLOModel
from utils.visualization import draw_boxes

# Configuration
st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🎯",
    layout="centered"
)

# Initialize Model (Cached to avoid reloading on every interaction)
@st.cache_resource
def load_model():
    return YOLOModel(model_path="model/best.pt", labels_path="model/labels.txt")

try:
    detector = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.title("🎯 YOLO Object Detection")
st.markdown("Upload an image or use the demo image to run object detection.")

# Setup sidebar/options
conf_threshold = st.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.25, step=0.05)

# Input selection
input_source = st.radio("Select Image Source:", ("Upload Image", "Use Demo Image"), horizontal=True)

image = None

if input_source == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as e:
            st.error(f"Error processing uploaded file: {e}")
elif input_source == "Use Demo Image":
    demo_path = "assets/demo.png"
    if os.path.exists(demo_path):
        image = Image.open(demo_path).convert("RGB")
    else:
        st.error(f"Demo image not found at {demo_path}")

if image is not None:
    # Display the original image
    st.image(image, caption="Original Image", use_container_width=True)

    if st.button("🚀 Run Detection", type="primary"):
        with st.spinner("Running inference..."):
            try:
                # Run inference
                detections = detector.predict(image, conf_threshold=conf_threshold)
                
                if len(detections) > 0:
                    st.success(f"Detected {len(detections)} objects!")
                    
                    # Annotate image
                    annotated_image_np = draw_boxes(image, detections)
                    
                    # Display the annotated image
                    st.image(annotated_image_np, caption="Annotated Image", use_container_width=True)
                    
                    # Display results table
                    st.markdown("### Detection Details")
                    # Format data for cleaner display
                    det_data = []
                    for d in detections:
                        det_data.append({
                            "Class": d["class_name"],
                            "Confidence": f"{d['confidence']:.2f}",
                            "Bounding Box": f"[{int(d['box'][0])}, {int(d['box'][1])}, {int(d['box'][2])}, {int(d['box'][3])}]"
                        })
                    st.table(det_data)
                else:
                    st.info("No objects detected above the confidence threshold.")
            except Exception as e:
                st.error(f"Error during detection: {e}")
