import cv2
from PIL import Image
import threading
import queue
import time
import speech_recognition as sr
from app.summarizer import describe_scene
from app.tts_engine import speak, stop_tts
from app.object_detector import ObjectDetector

STREAM_URL = "http://192.168.100.4:4747/video"
CONF_THRESHOLD = 0.35
VOICE_TRIGGER = "what is in front of me"

command_queue = queue.Queue()  # Queue to hold voice commands

# =========================
# Voice listener thread
# =========================
def voice_listener():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    while True:
        with microphone as source:
            recognizer.adjust_for_ambient_noise(source)
            print("🎤 Listening for command...")
            try:
                audio = recognizer.listen(source, phrase_time_limit=5)
                text = recognizer.recognize_google(audio).lower()
                print(f"🗣️ Heard: {text}")
                command_queue.put(text)
                if "quit" in text:
                    break
            except:
                continue

# =========================
# Merge BLIP + YOLO intelligently
# =========================
def merge_blip_yolo(blip_caption, detections):
    if not detections:
        return blip_caption
    yolo_labels = {d['label'] for d in detections}
    extra_labels = [label for label in yolo_labels if label.lower() not in blip_caption.lower()]
    if not extra_labels:
        return blip_caption
    if len(extra_labels) == 1:
        extra_text = f"I also notice a {extra_labels[0]}."
    else:
        extra_text = f"I also notice: {', '.join(extra_labels)}."
    return f"{blip_caption} {extra_text}"

# =========================
# Main
# =========================
def main():
    detector = ObjectDetector(model_path="yolov8n.pt")
    cap = cv2.VideoCapture(STREAM_URL)
    last_scene_text = ""

    # Start voice listener in a separate thread
    listener_thread = threading.Thread(target=voice_listener, daemon=True)
    listener_thread.start()

    print("🎥 BlindAid is running. Say 'What is in front of me?' to analyze the scene, or 'quit' to exit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Frame failed, reconnecting...")
                cap.release()
                cap = cv2.VideoCapture(STREAM_URL)
                continue

            # Show live camera feed
            cv2.imshow("BlindAid - Live View", frame)

            # Check if there's a new command
            while not command_queue.empty():
                command = command_queue.get()
                if VOICE_TRIGGER in command:
                    print("\n🎤 Triggered scene analysis...")

                    # YOLO detection
                    detections, annotated = detector.detect_objects(frame, conf_threshold=CONF_THRESHOLD)
                    annotated_frame = annotated if annotated is not None else frame
                    cv2.imshow("BlindAid - Detected View", annotated_frame)

                    # BLIP caption
                    print("📸 Getting BLIP caption...")
                    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    blip_caption = describe_scene(pil_image)
                    print(f"📋 BLIP Caption: {blip_caption}")
                    
                    combined_text = merge_blip_yolo(blip_caption, detections)
                    print(f"🔗 Combined Text: {combined_text}")

                    # Speak new scene
                    if combined_text != last_scene_text:
                        last_scene_text = combined_text
                        print(f"\n🧠 Scene Summary: {combined_text}\n")
                        print("🎙️ NOW SPEAKING...")
                        speak(combined_text)
                        print("🎙️ SPEAK COMMAND SENT")
                    else:
                        print(f"\n🧠 Scene Summary (unchanged): {combined_text}\n")

                elif "quit" in command:
                    print("👋 Exiting BlindAid...")
                    raise KeyboardInterrupt

            # Exit if 'q' pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        print("🛑 Shutting down...")
        stop_tts()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()