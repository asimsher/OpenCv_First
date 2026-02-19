import cv2
from ultralytics import YOLO
import time
import streamlit as st

st.title('Opencv + YOLO8 + Streamlit')

st.sidebar.header('Настройка')
model_name = st.sidebar.selectbox('Выберите: ', ['yolov8n', 'yolo11n.pt'])

count_conf = st.sidebar.slider('Мин точность: ', 0.25, 0.9, 0.5, 0.05)
start_button = st.sidebar.button('Запустить' )


model = YOLO(model_name)
print_image = st.image([])
if start_button:
    st.success('Model zagrujena')
    cap = cv2.VideoCapture(0)
    start_time = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error('Camera not found')
            break
        result = model(frame, stream=True, conf=count_conf)

        for i in result:
            for n in i.boxes:
                cls = int(n.cls[0])
                label = model.names[cls]
                conf = round(float(n.conf[0]), 2)

                x, y, w, h = map(int,n.xyxy[0])
                cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
                cv2.putText(frame, f'{label}, {conf * 10}%', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7, (255,255, 0), 2)

        end_time = time.time()
        fps = 1 / (end_time - start_time)
        cv2.putText(frame, f'FPS: {fps}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        print_image.image(rgb_frame)

    cap.release()
    st.info('Видео остановлен')
else:
    st.info('Нажмите на кнопку чтобы запустить YOLO')
