# app/vision_model.py
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

class VisionModel:
    def __init__(self, model_name="Salesforce/blip-image-captioning-large", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading BLIP model on {self.device}...")
        self.processor = BlipProcessor.from_pretrained(model_name,use_fast=True)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def generate_caption(self, image: Image.Image) -> str:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_length=250,  # more room for longer text
            num_beams=5,
            repetition_penalty=2.0
        )
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption.capitalize()
