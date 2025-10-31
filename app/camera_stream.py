import cv2

def get_frame_from_stream(url):
    cap = cv2.VideoCapture(url)
    ret, frame = cap.read()
    cap.release()
    return frame