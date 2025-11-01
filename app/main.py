# app/main.py
import cv2
from PIL import Image
from app.camera_stream import get_frame_from_stream
from app.summarizer import describe_scene
# from app.tts_engine import speak  # for later

# Option 1 — Use test image (COCO sample)
image_path = "tests/students.jpg"
image = Image.open(image_path).convert("RGB")
caption = describe_scene(image, detailed=True)
print("Scene Summary:", caption)

# Option 2 — Live Stream (uncomment later)
"""
stream_url = "http://192.168.1.5:8080/video"

while True:
    frame = get_frame_from_stream(stream_url)
    if frame is None:
        print("No frame captured.")
        continue

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    caption = describe_scene(image)
    print("Scene Summary:", caption)

    # speak(caption)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
"""
