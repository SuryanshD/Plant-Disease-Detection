"""Streamlit UI: upload a leaf photo, get the predicted plant disease.

Needs the trained weights at Model/Plant_Disease_Detection_Model_VGG.pth.
They aren't stored in this repository; see the README for where to get them.
"""

from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models

MODEL_PATH = Path(__file__).parent / "Model" / "Plant_Disease_Detection_Model_VGG.pth"

# The 38 class folders of the training set, in the order torchvision's
# ImageFolder assigns label indices: sorted alphabetically. The model's output
# index i means CLASS_LABELS[i].
CLASS_LABELS = sorted([
    'Tomato___Late_blight', 'Tomato___healthy', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Potato___healthy', 'Corn_(maize)___Northern_Leaf_Blight',
    'Tomato___Early_blight', 'Tomato___Septoria_leaf_spot',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Strawberry___Leaf_scorch',
    'Peach___healthy', 'Apple___Apple_scab', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Bacterial_spot', 'Apple___Black_rot', 'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew', 'Peach___Bacterial_spot',
    'Apple___Cedar_apple_rust', 'Tomato___Target_Spot', 'Pepper,_bell___healthy',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Potato___Late_blight',
    'Tomato___Tomato_mosaic_virus', 'Strawberry___healthy', 'Apple___healthy',
    'Grape___Black_rot', 'Potato___Early_blight', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Common_rust_', 'Grape___Esca_(Black_Measles)',
    'Raspberry___healthy', 'Tomato___Leaf_Mold',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Pepper,_bell___Bacterial_spot',
    'Corn_(maize)___healthy',
])


class VGG16(nn.Module):
    def __init__(self, num_diseases):
        super().__init__()
        # No ImageNet download here: the trained weights below replace them all.
        self.vgg = models.vgg16(weights=None)
        num_ftrs = self.vgg.classifier[6].in_features
        self.vgg.classifier[6] = nn.Linear(num_ftrs, num_diseases)

    def forward(self, x):
        return self.vgg(x)


@st.cache_resource
def load_model(device):
    # Loaded once per server, not on every interaction.
    model = VGG16(len(CLASS_LABELS)).to(device)
    state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


# Same preprocessing as training: 256x256 RGB, scaled to [0, 1], no normalisation.
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

st.title("Plant Disease Detection")
st.write("Upload a leaf image to classify it into one of 38 plant/disease classes.")

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
    st.error(
        f"Model weights not found at {MODEL_PATH.relative_to(Path(__file__).parent)}. "
        "They aren't stored in this repository; see the README for where to download them."
    )
    st.stop()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_model(device)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(image_tensor), dim=1)[0]
    top = torch.topk(probs, k=3)

    left, right = st.columns([1, 2], gap="medium")
    left.image(image, caption="Uploaded image", width="stretch")
    best = top.indices[0].item()
    right.write(f"Prediction: {CLASS_LABELS[best]} ({top.values[0].item():.0%} confidence)")
    right.caption("Top 3")
    for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True):
        right.write(f"- {CLASS_LABELS[i]}: {p:.1%}")
