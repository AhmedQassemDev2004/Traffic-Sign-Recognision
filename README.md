<p align="center">
  <img src="images/header.png" alt="Traffic Sign Recognition" width="600"/>
</p>

# 🚦 Traffic Sign Recognition (GTSRB)

A deep learning project for classifying German traffic signs using a Convolutional Neural Network (CNN). This project leverages PyTorch and Gradio for model inference and user interaction.

---

## 📁 Project Structure

```
Traffic-Sign-Recognision/
│
├── app.py                  # Gradio web app for traffic sign classification
├── class_names.json        # Mapping of class indices to sign names
├── images/
│   └── header.png          # Project header image
├── models/
│   └── traffic_sign_model_cnn_10_epochs.pth  # Trained CNN model
├── notebooks/
│   └── German_Traffic_Sign_Recognition_Benchmark.ipynb  # Model training & EDA
├── src/
│   ├── model.py            # CNN model definition
│   ├── preprocessing.py    # Image preprocessing pipeline
│   └── __pycache__/
└── __pycache__/
```

---
## 🏷️ Classes
See `class_names.json` for all 43 traffic sign classes, e.g.:
- Speed limit (20km/h)
- Stop
- No entry
- Pedestrians
- ...and more

<p align="center">
   <img src="images/classes.png" alt="All Traffic Sign Classes" width="700"/>
</p>

---

## 🚀 Quick Start

1. **Clone the repository**
2. **Install dependencies**
   ```bash
   pip install torch torchvision gradio pillow
   ```
3. **Run the app**
   ```bash
   python app.py
   ```
4. **Open the Gradio interface**
   - Visit the local URL provided in the terminal.
   - Upload a traffic sign image to get predictions.

---

## 🧠 Model Overview
- **Architecture:** Custom CNN (see `src/model.py`)
- **Input:** 64x64 RGB images
- **Output:** 43 traffic sign classes (see `class_names.json`)
- **Training:** See `notebooks/German_Traffic_Sign_Recognition_Benchmark.ipynb`

---

## 🖼️ Example Usage

Upload a traffic sign image and the model will classify it:

```python
# Example (see app.py)
interface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Traffic Sign Classifier (GTSRB)",
    description="Upload a traffic sign image and the model will classify it using the pretrained GTSRB model."
)
```

---

## 📚 Files & Folders
- **`app.py`**: Gradio web app for inference
- **`src/model.py`**: CNN model definition
- **`src/preprocessing.py`**: Image preprocessing (resize, tensor conversion)
- **`models/traffic_sign_model_cnn_10_epochs.pth`**: Trained model weights
- **`class_names.json`**: Class index to label mapping
- **`notebooks/German_Traffic_Sign_Recognition_Benchmark.ipynb`**: Training & EDA notebook

---

## 🤝 Credits
- [GTSRB Dataset](https://benchmark.ini.rub.de/gtsrb_news.html)
- PyTorch, Gradio, PIL, Torchvision

---

## 📄 License
This project is for educational purposes.
