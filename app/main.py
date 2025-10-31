import cv2
from PIL import Image
from camera_stream import get_frame_from_stream
# from summarizer import describe_scene
# from tts import speak

# Replace with your mobile camera stream URL
stream_url = "http://192.168.1.5:8080/video"

while True:
    frame = get_frame_from_stream(stream_url)
    if frame is None:
        print("No frame captured.")
        continue

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.show()

    # caption = describe_scene(image)
    # print("Scene Summary:", caption)

    # speak(caption)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
