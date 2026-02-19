import cv2
from ultralytics import YOLO
import time
import datetime

model = YOLO('yolov8n.pt')


cap = cv2.VideoCapture(0)
if not cap:
    print('Camera not found')
    exit()

# classes = ['cat', 'dog', 'car']

frame_wight = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))

if frame_fps == 0:
    frame_fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
date_name = datetime.datetime.now().strftime('%d%m%Y_%H%M%S')
video_name = f'video_{date_name}.mp4'
out = cv2.VideoWriter(video_name, fourcc, frame_fps, (frame_wight, frame_height))




while True:
    fps_start = time.time()

    ret, frame = cap.read()
    if not ret:
        print('Frame not found')
        break

    result = model(frame, conf=0.1)

    boxes = result[0].boxes
    person_count = 0

    for n in boxes:
        int((n.cls[0]))
        cls = int(n.cls[0])
        label = model.names[cls]
        conf = float(n.conf[0])



        if label == 'person':
            person_count += 1

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}, {conf: 2f}', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 1)


            fps_end = time.time()
            fps = 1 / (fps_end - fps_start)
            cv2.putText(frame,f'FPS: {round(fps, 1)}', (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 1)

            cv2.putText(frame, f'People count: {person_count}', (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 100), 2)

            cv2.putText(frame, f'Time: {datetime.datetime.now().strftime('%H:%M:%S '
                                                                             '%d/%m/%Y')}', (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 230, 230), 2)
    cv2.imshow('Video: ', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()