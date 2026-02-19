import cv2
import sys
import time
import os
import numpy as np
import pickle

# Ultralytics (YOLOv8) китепканасын импорттоо
try:
    from ultralytics import YOLO
except ImportError:
    print( "❌ КАТА: 'ultralytics' китепканасы табылган жок. YOLOv8 режими иштебейт." )
    sys.exit( 1 )

# ----------------------------------------------------
# ЖАЛПЫ ОРНОТУУЛАР
# ----------------------------------------------------
VIDEO_PATH = 'parking.mp4'
COORDS_FILE = 'parking_rois.pkl'
TARGET_WIDTH = 1400
TARGET_HEIGHT = 640
# ЭСКЕРТҮҮ: Эгер 'yolo11n.pt' модели иштебесе, аны 'yolov8n.pt' деп алмаштырыңыз!
YOLO_MODEL_PATH = 'yolo11n.pt'

# MOG2 фонду алып салуу орнотуулары (Статуска таасир этпейт)
try:
    fgbg = cv2.createBackgroundSubtractorMOG2( history=1000, varThreshold=50, detectShadows=True )
except Exception:
    fgbg = None


# ----------------------------------------------------
# 1. ЖАРДАМЧЫ ФУНКЦИЯЛАР (Өзгөрүүсүз)
# ----------------------------------------------------

def scale_polygons(polygons, original_width, original_height, new_width, new_height):
    """Полигондордун координаттарын жаңы кадр өлчөмүнө ылайыкташтырат."""
    scale_x = new_width / original_width
    scale_y = new_height / original_height
    scaled_polygons = []

    for polygon in polygons:
        new_polygon = []
        for x, y in polygon:
            new_x = int( x * scale_x )
            new_y = int( y * scale_y )
            new_polygon.append( (new_x, new_y) )
        scaled_polygons.append( new_polygon )

    return scaled_polygons


def redraw_all(display_img, all_polygons, current_polygon_points):
    """Кадрдагы бардык полигондорду жана учурдагы чекиттерди кайра чийүү."""
    for poly in all_polygons:
        pts = np.array( poly, np.int32 )
        pts = pts.reshape( (-1, 1, 2) )
        cv2.polylines( display_img, [pts], True, (255, 0, 0), 2 )

    if len( current_polygon_points ) > 0:
        pts = np.array( current_polygon_points, np.int32 )
        pts = pts.reshape( (-1, 1, 2) )
        cv2.polylines( display_img, [pts], False, (0, 255, 0), 2 )

        for p in current_polygon_points:
            cv2.circle( display_img, p, 5, (0, 0, 255), -1 )

        if len( current_polygon_points ) == 4:
            cv2.line( display_img, current_polygon_points[3], current_polygon_points[0], (0, 165, 255), 2 )


def check_spot_status(frame, polygon):
    return


# ----------------------------------------------------
# 2. БЕЛГИЛӨӨ РЕЖИМИ (DEFINE MODE)
# Парковка орундарын (полигондорду) белгилөө үчүн.
# ----------------------------------------------------

def run_define_mode():
    """Чычкан менен парковка орундарын белгилөө."""

    cap = cv2.VideoCapture( VIDEO_PATH )
    if not cap.isOpened():
        print( f"❌ КАТА: Видео булагы ачылган жок. '{VIDEO_PATH}' жолун текшериңиз." )
        sys.exit( 1 )

    ret, original_img_full = cap.read()
    cap.release()

    if not ret or original_img_full is None:
        print( "❌ КАТА: Видеодон кадр окула алган жок." )
        sys.exit( 1 )

    orig_height, orig_width = original_img_full.shape[:2]

    new_width = TARGET_WIDTH
    new_height = TARGET_HEIGHT
    original_img = cv2.resize( original_img_full, (new_width, new_height) )

    display_img = original_img.copy()
    all_polygons = []
    current_polygon_points = []
    WINDOW_NAME = '1. DEFINE MODE (4 Chekit Koyu)'

    if os.path.exists( COORDS_FILE ):
        try:
            with open( COORDS_FILE, 'rb' ) as f:
                loaded_polygons = pickle.load( f )

            all_polygons = scale_polygons( loaded_polygons, orig_width, orig_height, new_width, new_height )
            print( f"✅ Мурунку {len( all_polygons )} полигон жүктөлдү." )
        except Exception as e:
            print( f"❌ КАТА: '{COORDS_FILE}' файлын жүктөөдө/иштетүүдө көйгөй: {e}. Жаңыдан башталат." )
            all_polygons = []

    def mouse_callback(event, x, y, flags, param):
        nonlocal current_polygon_points, all_polygons, display_img, original_img

        if event == cv2.EVENT_LBUTTONDOWN:
            if len( current_polygon_points ) < 4:
                current_polygon_points.append( (x, y) )

            display_img = original_img.copy()
            redraw_all( display_img, all_polygons, current_polygon_points )
            cv2.imshow( WINDOW_NAME, display_img )

        elif event == cv2.EVENT_RBUTTONDOWN:
            if len( current_polygon_points ) > 0:
                current_polygon_points.pop()
                display_img = original_img.copy()
                redraw_all( display_img, all_polygons, current_polygon_points )
                cv2.imshow( WINDOW_NAME, display_img )

    cv2.namedWindow( WINDOW_NAME )
    cv2.moveWindow( WINDOW_NAME, 10, 10 )
    cv2.setMouseCallback( WINDOW_NAME, mouse_callback )

    print( "---------------------------------------------------------" )
    print( "Режим: БЕЛГИЛӨӨ (DEFINE MODE)" )
    print( "ENTER: Полигонду сактоо. | Q: Жабуу жана файлга сактоо." )
    print( "---------------------------------------------------------" )

    redraw_all( display_img, all_polygons, current_polygon_points )

    while True:
        cv2.imshow( WINDOW_NAME, display_img )
        key = cv2.waitKey( 1 ) & 0xFF

        if key == 13:
            if len( current_polygon_points ) == 4:
                all_polygons.append( current_polygon_points )
                current_polygon_points = []
                print( f"✅ Орун сакталды. Учурда: {len( all_polygons )}" )
            else:
                print( "❗ 4 чекитти толук койуңуз." )

        if key == ord( 'q' ):
            break

    if all_polygons:
        scaled_polygons_for_save = scale_polygons( all_polygons, new_width, new_height, orig_width, orig_height )

        with open( COORDS_FILE, 'wb' ) as f:
            pickle.dump( scaled_polygons_for_save, f )
        print(
            f"\n💾 Бардык {len( scaled_polygons_for_save )} полигон '{COORDS_FILE}' файлына баштапкы өлчөмдө сакталды." )

    cv2.destroyAllWindows()


# ----------------------------------------------------
# 3. АНАЛИЗ РЕЖИМИ (RUN MODE) - МАШИНАНЫ АНЫКТОО ЛОГИКАСЫ
# ----------------------------------------------------

def run_analysis_mode_single_window():
    """YOLOv8 аныктоосун колдонуп, паркинг орундарынын статусун (Кызыл/Жашыл) бир терезеде көрсөтөт."""

    # --- Даярдоо ---
    if not os.path.exists( COORDS_FILE ):
        print( f"❌ КАТА: '{COORDS_FILE}' табылган жок. --define режиминде белгилеңиз." )
        sys.exit( 1 )
    with open( COORDS_FILE, 'rb' ) as f:
        original_polygons = pickle.load( f )
    # Парковканын жалпы саны чийилген полигондордун санына барабар
    total_spots = len( original_polygons )

    # YOLOv8 даярдоо
    if not os.path.exists( YOLO_MODEL_PATH ):
        print( f"❌ КАТА: '{YOLO_MODEL_PATH}' модели табылган жок. Моделдин атын же жолун текшериңиз." )
        sys.exit( 1 )

    try:
        model = YOLO( YOLO_MODEL_PATH )
        all_classes = model.names
        # ✅ Машинаны гана таануу: 'car' классы
        target_classes_names = ['car']
        target_class_ids = [k for k, v in all_classes.items() if v in target_classes_names]
    except Exception as e:
        print( f"❌ КАТА: YOLOv8 даярдоодо көйгөй: {e}" )
        sys.exit( 1 )

    # Видеону даярдоо
    cap = cv2.VideoCapture( VIDEO_PATH )
    if not cap.isOpened():
        print( f"❌ КАТА: Видео булагы ачылган жок." )
        sys.exit( 1 )

    original_width = int( cap.get( cv2.CAP_PROP_FRAME_WIDTH ) )
    original_height = int( cap.get( cv2.CAP_PROP_FRAME_HEIGHT ) )
    TARGET_FPS = float( cap.get( cv2.CAP_PROP_FPS ) )

    if TARGET_FPS == 0:
        TARGET_FPS = 24.0

    new_width = TARGET_WIDTH
    new_height = TARGET_HEIGHT

    scaled_polygons = scale_polygons( original_polygons, original_width, original_height, new_width, new_height )

    print(
        f"\nРежим: БИР ТЕРЕЗЕДЕ АНАЛИЗ (YOLOv8 Статус) - Өлчөмү: {new_width}x{new_height}, Максаттуу FPS: {TARGET_FPS}" )

    WINDOW_NAME = 'YOLOv8 Parking Status'
    cv2.namedWindow( WINDOW_NAME )
    cv2.moveWindow( WINDOW_NAME, 10, 10 )

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize( frame, (new_width, new_height) )
        height, width, channels = frame.shape

        if fgbg: fgbg.apply( frame )

        # --- YOLOv8 АНАЛИЗ ---
        # conf=0.2 (ишеним деңгээли)
        results = model.predict( frame, conf=0.2, classes=target_class_ids, verbose=False )
        detected_vehicles = 0
        occupied_count = 0
        detected_boxes = []
        for result in results:
            detected_boxes.extend( result.boxes.xyxy.cpu().numpy().astype( int ) )

        yolo_classes = []
        for result in results:
            yolo_classes.extend( result.boxes.cls.cpu().numpy().astype( int ) )

        # Унаалардын кутучаларын чийүү
        for idx, (x1, y1, x2, y2) in enumerate( detected_boxes ):
            if idx < len( yolo_classes ):
                label = all_classes[yolo_classes[idx]]
                color = (255, 100, 0)  # Көк-жашыл
                cv2.rectangle( frame, (x1, y1), (x2, y2), color, 2 )
                cv2.putText( frame, label, (x1, y1 - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2 )
            detected_vehicles += 1

        # --- ПАРКИНГ ОРУНУНУН СТАТУСУН АНЫКТОО ЖАНА НОМЕРЛӨӨ ---

        for i, polygon in enumerate( scaled_polygons ):
            is_occupied = False
            pt = np.array( polygon, np.int32 ).reshape( (-1, 1, 2) )
            spot_number = i + 1  # Парковканын номерин 1ден баштап эсептөө

            # Полигондун чектелген кутучасын алуу
            (poly_x, poly_y, poly_w, poly_h) = cv2.boundingRect( pt )
            polygon_center_x = poly_x + poly_w // 2
            polygon_center_y = poly_y + poly_h // 2

            # Номерди жазуу үчүн позиция
            text_pos = (poly_x + 5, poly_y + poly_h - 5)

            # Ар бир аныкталган унаанын кутучасын текшерүү
            for box in detected_boxes:
                bx1, by1, bx2, by2 = box

                # ЭГЕР ПАРКИНГ ОРУНУНУН БОРБОРУ УНААНЫН КУТУЧАСЫНЫН ИЧИНДЕ БОЛСО, BUSY
                if bx1 < polygon_center_x < bx2 and by1 < polygon_center_y < by2:
                    is_occupied = True
                    break

            # --- Натыйжаны чийүү ---
            if is_occupied:
                occupied_count += 1
                color = (0, 0, 255)  # Кызыл (BUSY / Бош эмес)
                status = f'{spot_number}. BUSY'
                # BUSY болсо, полигонду жарым-жартылай тунук кылып толтуруп боёйбуз
                overlay = frame.copy()
                cv2.fillPoly( overlay, [pt], color )
                cv2.addWeighted( overlay, 0.4, frame, 0.6, 0, frame )
            else:
                color = (0, 255, 0)  # Жашыл (FREE / Бош)
                status = f'{spot_number}. FREE'

            # Статустун чек арасын чийүү
            cv2.polylines( frame, [pt], True, color, 2 )

            # Парковканын Номерин жана Статусун полигондун үстүнө жазуу
            cv2.putText( frame, status, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1 )

        free_spots = total_spots - occupied_count

        # --- СТАТИСТИКАНЫ ЧЫГАРУУ ---
        frame_count += 1
        elapsed_time = time.time() - start_time
        current_fps = frame_count / elapsed_time if elapsed_time > 0 else 0

        # Парковканын жалпы саны (TOTAL) жана бош орундар (FREE) көрсөтүлдү
        cv2.putText( frame, f"TOTAL SPOTS: {total_spots}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                     (255, 255, 255), 2 )
        cv2.putText( frame, f"FREE: {free_spots}/{total_spots}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                     (0, 255, 0), 2 )
        cv2.putText( frame, f"VEHICLES DETECTED: {detected_vehicles}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                     (255, 100, 0), 2 )
        # FPS чектөөсү жок
        cv2.putText( frame, f"CURRENT FPS: {current_fps:.2f}", (width - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                     (255, 255, 255), 2 )

        # Бир терезени көрсөтүү
        cv2.imshow( WINDOW_NAME, frame )

        # FPS чектөөсү жок (мүмкүн болгон эң тез)
        key = cv2.waitKey( 1 ) & 0xFF
        if key == ord( 'q' ):
            break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------------------------------
# 4. ПРОГРАММАНЫ ИШТЕТҮҮ (Main Execution)
# ----------------------------------------------------

if __name__ == '__main__':

    if len( sys.argv ) < 2:
        print( "---------------------------------------------------------" )
        print( "❗ Колдонуу: Бир режимди тандаңыз." )
        print( "1. Белгилөө (DEFINE): python parking_analyzer.py --define" )
        print( "2. ТОЛУК АНАЛИЗ (RUN - YOLOv8 негизинде): python parking_analyzer.py --run" )
        print( "---------------------------------------------------------" )
        sys.exit( 1 )

    mode = sys.argv[1]

    if mode == '--define':
        run_define_mode()
    elif mode == '--run':
        run_analysis_mode_single_window()
    else:
        print( f"❗ Белгисиз режим: {mode}. --define же --run колдонуңуз." )
        sys.exit( 1 )