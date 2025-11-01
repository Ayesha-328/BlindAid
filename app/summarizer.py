# app/summarizer.py
from PIL import Image
from app.vision_model import VisionModel
model = VisionModel()

def describe_scene(image: Image.Image, detailed: bool = True) -> str:
    caption = model.generate_caption(image)
    return caption
