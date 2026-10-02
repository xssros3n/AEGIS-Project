import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
import tempfile

# Load the trained model
# Using a default path, but users can change this or select it
MODEL_PATH = "models/exp_001_best.pt"

try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"Error loading model from {MODEL_PATH}: {e}")
    print("Please make sure the model exists and ultralytics is installed.")
    model = None

def predict_image(image, conf_threshold):
    if model is None:
        return image, "Error: Model not loaded."
    
    # YOLO prediction
    # If the image was trained on grayscale, we should convert it
    # to 3-channel grayscale for consistency
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    
    results = model(gray3, conf=conf_threshold)
    
    # Plot results on the image
    res_plotted = results[0].plot()
    
    # Get stats
    boxes = results[0].boxes
    num_detections = len(boxes)
    stats = f"Detections: {num_detections}\n"
    for idx, box in enumerate(boxes):
        conf = box.conf[0].item()
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx, cy = int((x1 + x2)/2), int((y1 + y2)/2)
        stats += f"Balloon {idx+1}: Confidence {conf:.2f}, Center (X: {cx}, Y: {cy})\n"
        
    return res_plotted, stats

def predict_video(video_path, conf_threshold):
    if model is None:
        return None, "Error: Model not loaded."
    
    cap = cv2.VideoCapture(video_path)
    
    # Create temp file for output video
    temp_out = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    out = cv2.VideoWriter(temp_out.name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Grayscale conversion for inference
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        
        results = model(gray3, conf=conf_threshold, verbose=False)
        res_plotted = results[0].plot()
        
        # Convert back to BGR for video writer
        out_frame = cv2.cvtColor(res_plotted, cv2.COLOR_RGB2BGR)
        out.write(out_frame)
        frame_count += 1
        
    cap.release()
    out.release()
    
    return temp_out.name, f"Processed {frame_count} frames."

# Create Gradio Interface
with gr.Blocks(title="AEGIS-EYE Model Testing Environment") as app:
    gr.Markdown("# 🎈 AEGIS-EYE Black Balloon Detector - Testing Environment")
    gr.Markdown("Upload an image or a video to test how well your trained model is detecting black balloons.")
    
    with gr.Tabs():
        with gr.Tab("Test on Image"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="numpy", label="Upload Image")
                    img_conf = gr.Slider(minimum=0.1, maximum=1.0, value=0.25, step=0.05, label="Confidence Threshold")
                    img_btn = gr.Button("Detect Balloons")
                with gr.Column():
                    img_output = gr.Image(type="numpy", label="Detection Result")
                    img_stats = gr.Textbox(label="Detection Statistics", lines=4)
            
            img_btn.click(predict_image, inputs=[img_input, img_conf], outputs=[img_output, img_stats])
            
        with gr.Tab("Test on Video"):
            with gr.Row():
                with gr.Column():
                    vid_input = gr.Video(label="Upload Video")
                    vid_conf = gr.Slider(minimum=0.1, maximum=1.0, value=0.25, step=0.05, label="Confidence Threshold")
                    vid_btn = gr.Button("Process Video")
                with gr.Column():
                    vid_output = gr.Video(label="Detection Result Video")
                    vid_stats = gr.Textbox(label="Video Processing Stats")
                    
            vid_btn.click(predict_video, inputs=[vid_input, vid_conf], outputs=[vid_output, vid_stats])

if __name__ == "__main__":
    print("Starting AEGIS-EYE Testing Environment...")
    app.launch(share=False)
