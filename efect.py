import cv2
import datetime
import os

save_video = 'media'
os.makedirs(save_video, exist_ok=True)

cap = cv2.VideoCapture(1)

if not cap:
    print('Camera not found')
    exit()


video_type = 'normal'
print('1 - оригинал')
print('2 - ч/б')
print('3 - размытие')
print('4 - контур')
print('q - выйти')


frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))
if frame_fps == 0:
    frame_fps = 30.0

fourcc = cv2.VideoWriter_fourcc(* 'mp4v')
video_date = datetime.datetime.now().strftime('%d%m%Y %M%H')
video_name = f'{save_video}/video_{video_date}.mp4'
out = cv2.VideoWriter(video_name, fourcc, frame_fps,(frame_width, frame_height))



while True:
    ret, frame = cap.read()

    if not ret:
        print('ret not found')
        break

    # text = datetime.datetime.now().strftime('%d%m%Y %H%M')
    cv2.putText(frame, datetime.datetime.now().strftime('%d:%m:%Y %H:%M'), (10, 50), cv2.FONT_HERSHEY_TRIPLEX,
                1, (0, 255, 255), 2)

    if video_type == 2:
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif video_type == 3:
        filter_frame = cv2.GaussianBlur(frame, (10, 10), 0)
    elif video_type == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        filter_frame = cv2.Canny(gray, 100, 200)
    else:
        filter_frame = frame

    cv2.imshow('Frame',  filter_frame)
    out.write(frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('2'):
        video_type = 2
    elif key == ord('3'):
        video_type = 3



cap.release()
out.release()
cv2.destroyAllWindows()