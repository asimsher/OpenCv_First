import os
import time
import cv2
import datetime
from ultralytics import YOLO

# Папки
save_dir = 'media'
save_video = 'videos'
os.makedirs(save_dir, exist_ok=True)
os.makedirs(save_video, exist_ok=True)

# Флаг записи
is_recording = False

# Модель YOLO
model = YOLO('yolov5n.pt')

# Камера
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print('Camera not found')
    exit()

classes = ['airplane', 'dog', 'cat', 'car']

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# frame_fps = float(cap.get(cv2.CAP_PROP_FPS))
# if frame_fps == 0:
#     frame_fps = 12.0

# Имя файла видео
video_data = datetime.datetime.now().strftime('%d%m%Y_%H%M%S')
video_name = f'{save_video}/test_video_{video_data}.mp4'

type_video = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(video_name, type_video, 18, (frame_width, frame_height))

print("Нажмите V — старт/стоп записи")
print("Нажмите H — сделать фото")
print("Нажмите Q — выход")

# ------------------------- ОСНОВНОЙ ЦИКЛ ---------------------------
while True:
    fps_start = time.time()

    ret, frame = cap.read()
    if not ret:
        print('Frame not found')
        break

    # YOLO DETECT
    result = model(frame, stream=True, conf=0.1)

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = float(n.conf[0])

            if label not in classes:
                continue


            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 1)

    # ▶️ Если запись включена — сохраняем кадр
    if is_recording:
        video.write(frame)
        cv2.putText(frame, "REC", (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)

    # FPS
    fps_end = time.time()
    fps = 1 / (fps_end - fps_start)
    cv2.putText(frame, f'FPS: {round(fps, 2)}', (15, 130),
                cv2.FONT_HERSHEY_TRIPLEX, 0.8, (100, 255, 0), 1)

    cv2.putText(frame, 'AI-9', (250, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.7, (100, 100, 255), 2)

    cv2.putText(frame, datetime.datetime.now().strftime('%d.%m.%Y %H:%M:%S'),
                (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 0), 1)

    # Показываем кадр
    cv2.imshow('Video', frame)

    # Обработка клавиш
    key = cv2.waitKey(1) & 0xFF

    if key == ord('v'):
        is_recording = not is_recording
        print("Запись включена" if is_recording else "Запись остановлена")

    elif key == ord('h'):
        date_type = datetime.datetime.now().strftime('%d%m%Y_%H%M%S')
        image_name = f'{save_dir}/photo_{date_type}.jpg'
        cv2.imwrite(image_name, frame)
        print('Фото сохранено')

    elif key == ord('q'):
        break

# Выход
cap.release()
video.release()
cv2.destroyAllWindows()
