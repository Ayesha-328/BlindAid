# app/tts_engine.py
import pyttsx3
import threading
import queue

# Initialize engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

# Queue to hold texts
tts_queue = queue.Queue()

def tts_worker():
    """Dedicated worker thread for TTS."""
    while True:
        text = tts_queue.get()
        if text is None:  # None to stop the thread
            break
        engine.say(text)
        engine.runAndWait()
        tts_queue.task_done()

# Start the worker thread
threading.Thread(target=tts_worker, daemon=True).start()

def speak(text: str):
    """Add text to TTS queue for speaking."""
    if text:
        tts_queue.put(text)
