# app/main.py
import cv2
import time
from PIL import Image
from app.summarizer import describe_scene
from app.tts_engine import speak

#  Mobile camera(DroidCam)
stream_url = "http://192.168.100.3:4747/video"
caption_interval = 20

def connect_stream(url):
    """Open a VideoCapture stream and retry until successful."""
    while True:
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            print("✅ Camera stream connected!")
            return cap
        print("❌ Failed to connect. Retrying in 1s...")
        time.sleep(1)

# Open stream
cap = connect_stream(stream_url)
last_caption_time = 0

print("🎥 Starting camera stream. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame failed, reconnecting...")
        cap.release()
        cap = connect_stream(stream_url)
        continue

    # Show live video
    cv2.imshow("BlindAid - Live View", frame)

    # Generate scene summary every 1 minute
    current_time = time.time()
    if current_time - last_caption_time >= caption_interval:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        caption = describe_scene(image)
        print(f"\n🧠 Scene Summary: {caption}\n")

        # Speak the scene summary
        speak(caption)

        last_caption_time = current_time

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
