import gradio as gr
import cv2
import numpy as np
from detection_utils import detect_faces

def detect_webcam_or_image(frame, method="mtcnn"):
    """Input: frame from webcam or uploaded image"""
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    faces = detect_faces(image, method)

    for (x1, y1, x2, y2) in faces:
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, method.upper(), (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Gradio interface
iface = gr.Interface(
    fn=detect_webcam_or_image,
    inputs=[
        gr.Video(source="webcam", streaming=True, label="Webcam / Video"), 
        gr.Dropdown(["mtcnn", "haar"], value="mtcnn", label="Detection Method")
    ],
    outputs=gr.Image(type="numpy", label="Detected Faces"),
    title="Face Detection App",
    description="Detect faces from webcam or uploaded videos/images. MTCNN is used by default.",
    live=True
)

iface.launch()
