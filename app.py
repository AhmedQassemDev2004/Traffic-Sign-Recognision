import torch
import gradio as gr
from PIL import Image
from src.preprocessing import preprocess  
import os
import json
from src.model import TrafficSignCNN

# Load model
model_path = os.path.join("models", "traffic_sign_model_cnn_10_epochs.pth")
model = TrafficSignCNN()
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.to('cpu')
model.eval()

# Load class names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

def classify_image(img: Image.Image):
    # Preprocess image using your function
    input_tensor = preprocess(img).unsqueeze(0)  # add batch dim
    with torch.no_grad():
        outputs = model(input_tensor)
        _, predicted = torch.max(outputs, 1)
        predicted_idx = predicted.item()
        predicted_label = class_names.get(str(predicted_idx), f"Class {predicted_idx}")
        confidence = torch.softmax(outputs, dim=1)[0][predicted_idx].item()
    
    return {predicted_label: confidence}

# Gradio Interface
interface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Traffic Sign Classifier (GTSRB)",
    description="Upload a traffic sign image and the model will classify it using the pretrained GTSRB model."
)

if __name__ == "__main__":
    interface.launch()

