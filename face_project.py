import cv2
import datetime
import os

save_dir = 'media'
os.makedirs(save_dir, exist_ok=True)

face_model = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(1)

if not cap:
    print('Камера табылган жок')
    exit()
counter = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print('Кадр жок')

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    test_data = face_model.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(5, 5))

    for (x, y, w, h) in test_data:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, 'Face',(x, y- 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 225), 1)
    cv2.imshow('frame', frame)


    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        date_type = datetime.datetime.now().strftime('%d%m%Y_%H%M%S')
        image_name = f'{save_dir}/photo_{date_type}.jpg'
        cv2.imwrite(image_name, frame)
        counter += 1
        print(f'Картинка номер {counter}')

        cv2.putText(frame, 'Saved', (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1)
        cv2.imshow('S for take photo', frame)
        cv2.waitKey(300)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()