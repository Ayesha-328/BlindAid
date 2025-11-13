# app/tts_engine.py
import threading
import queue
import time
from gtts import gTTS
import os
import tempfile
import subprocess

class TTSEngine:
    def __init__(self):
        self.tts_queue = queue.Queue()
        self.is_running = True
        self.lock = threading.Lock()
        self.temp_dir = tempfile.gettempdir()
        self.counter = 0
        
        # Start the worker thread
        self.worker_thread = threading.Thread(target=self._tts_worker, daemon=False)
        self.worker_thread.start()
    
    def _play_audio_windows(self, file_path):
        """Play audio on Windows using built-in media player."""
        try:
            # Use Windows Media Player
            os.startfile(file_path, 'play')
            # Wait for audio to finish (rough estimate based on file size)
            file_size = os.path.getsize(file_path)
            wait_time = max(2, file_size / 30000)  # Rough estimate
            time.sleep(wait_time)
        except Exception as e:
            print(f"⚠️ Could not play audio: {e}")
    
    def _tts_worker(self):
        """Dedicated worker thread for TTS with gTTS."""
        while self.is_running:
            try:
                text = self.tts_queue.get(timeout=1)
                if text is None:  # None to stop the thread
                    break
                
                with self.lock:
                    try:
                        print(f"🔊 Speaking: {text}")
                        
                        # Generate speech using gTTS
                        tts = gTTS(text=text, lang='en', slow=False)
                        
                        # Save to temp file
                        self.counter += 1
                        temp_file = os.path.join(self.temp_dir, f"blindaid_tts_{self.counter}.mp3")
                        tts.save(temp_file)
                        
                        # Play the audio
                        self._play_audio_windows(temp_file)
                        
                        # Clean up
                        time.sleep(0.5)
                        try:
                            os.remove(temp_file)
                        except:
                            pass
                        
                        print(f"✅ Finished speaking: {text}")
                        
                    except Exception as e:
                        print(f"❌ gTTS Error: {e}")
                        import traceback
                        traceback.print_exc()
                    
                self.tts_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️ TTS Worker Error: {e}")
                import traceback
                traceback.print_exc()
    
    def speak(self, text: str):
        """Add text to TTS queue for speaking."""
        if text and text.strip():
            print(f"📝 Queuing for speech: {text}")
            self.tts_queue.put(text)
    
    def stop(self):
        """Gracefully stop the TTS engine."""
        self.is_running = False
        self.tts_queue.put(None)
        self.worker_thread.join(timeout=5)

# Global instance
_tts_engine = TTSEngine()

def speak(text: str):
    """Add text to TTS queue for speaking."""
    _tts_engine.speak(text)

def stop_tts():
    """Stop the TTS engine (call on exit)."""
    _tts_engine.stop()