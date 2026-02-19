import cv2
import numpy as np
import datetime

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Camera not found')
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))

if frame_fps == 0:
    frame_fps = 30

video_date = datetime.datetime.now().strftime('%d_%m_%Y_%H_%S')
type_video = cv2.VideoWriter_fourcc(*'mp4v')
video_name = f'test_video{video_date}.mp4'
video = cv2.VideoWriter(video_name, type_video, frame_fps, (frame_width, frame_height))


date = datetime.datetime.now().strftime('%d-%m-%Y %H:%S')

while True:
    ret, frame = cap.read()
    if not ret:
        print('Frame not found')
        break

    cv2.putText(frame, date, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 255), 2)

    cv2.imshow('Video', frame)
    video.write(frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()