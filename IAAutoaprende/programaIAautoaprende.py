import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
import time
import threading
from PIL import Image
from ultralytics import YOLO
from pymodbus.client import ModbusTcpClient
from flask import Flask, Response

# --- 1. CONFIGURACIÓN ---
PLC_SIEMENS_IP = "10.200.206.200"
UR3E_IP = "10.200.206.30"
BANCO_DATOS = 'banco_imagenes_ia'
CLASS_NAMES = ['1-PET', '2-HDPE', '4-LDPE', '5-PP', '6-PS', '7-Metal', 'Unlabeled']
IMG_SIZE = (224, 224)
ROI_COORD = {'x1': 2, 'x2': 571, 'y1': 254, 'y2': 382}
UMBRAL_SIMILITUD_MIN = 0.50 # Ajustado para comparación genérica

# --- 2. HOMOGRAFÍA ---
pts_pixel = np.array([[289, 287], [328, 288], [366, 288], [289, 327], [328, 326], [366, 327], [288, 365], [328, 366], [366, 366]], dtype=np.float32)
pts_robot = np.array([[-397.86, -154.67], [-397.86, -124.71], [-397.86, -96.13], [-367.23, -154.94], [-367.23, -124.83], [-367.23, -96.14], [-337.64, -154.93], [-337.63, -125.31], [-337.63, -95.80]], dtype=np.float32)
H, _ = cv2.findHomography(pts_pixel, pts_robot)

def pixel_to_robot(u, v):
    p = np.array([u, v, 1], dtype=np.float32).reshape(3, 1)
    t = H @ p
    t /= t[2]
    return float(t[0]), float(t[1])

# --- 3. FUNCIONES DE COMPARACIÓN ---
def extraer_huella(img_input, model):
    # Preprocesamiento estándar para MobileNetV2
    img_pre = tf.keras.applications.mobilenet_v2.preprocess_input(img_input)
    preds = model.predict(img_pre, verbose=0)
    vector = preds[0]
    return vector / np.linalg.norm(vector)

def cargar_memoria(model):
    huellas = {}
    print("🔄 Actualizando base de datos de imágenes...")
    for clase in CLASS_NAMES:
        ruta = os.path.join(BANCO_DATOS, clase)
        if not os.path.exists(ruta): continue
        vectores = []
        for f in os.listdir(ruta):
            if f.endswith(('.jpg', '.png')):
                try:
                    img = Image.open(os.path.join(ruta, f)).resize(IMG_SIZE)
                    img_arr = np.expand_dims(np.array(img).astype(np.float32), axis=0)
                    vectores.append(extraer_huella(img_arr, model))
                except: continue
        if vectores:
            huellas[clase] = np.mean(vectores, axis=0)
    return huellas

# --- 4. INICIALIZACIÓN ---
# Sustituimos el modelo local por un extractor genérico MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), 
    include_top=False, 
    pooling='avg', 
    weights='imagenet'
)

yolo = YOLO('yolov8n.pt')
memoria_ia = cargar_memoria(base_model)
client_siemens = ModbusTcpClient(PLC_SIEMENS_IP, port=502)
client_ur3e = ModbusTcpClient(UR3E_IP, port=502)

cv2.namedWindow('DEBUG')
cv2.createTrackbar('Sensibilidad YOLO %', 'DEBUG', 12, 100, lambda x: None)
output_frame = None
lock = threading.Lock()
last_clase_plc = 0

# --- SERVIDOR FLASK ---
app = Flask(__name__)
@app.route('/foto.jpg')
def snapshot():
    global output_frame
    with lock:
        if output_frame is not None:
            ret, buffer = cv2.imencode('.jpg', output_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            return Response(buffer.tobytes(), mimetype='image/jpeg')
    return "Error", 500

@app.route('/')
def index():
    return '<html><head><meta http-equiv="refresh" content="0.1"><style>body{margin:0;background:#000;}img{width:100vw;height:100vh;object-fit:contain;}</style></head><body><img src="/foto.jpg"></body></html>'

threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000), daemon=True).start()

cap = cv2.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            cap.release(); cap = cv2.VideoCapture(0); continue

        conf_yolo = cv2.getTrackbarPos('Sensibilidad YOLO %', 'DEBUG') / 100.0
        
        # --- LECTURA MODBUS ---
        clase_plc = 0
        robot_listo = True
        try:
            res_s = client_siemens.read_holding_registers(0, count=1)
            if not res_s.isError():
                clase_plc = res_s.registers[0]
            
            res_ur = client_ur3e.read_holding_registers(131)
            if not res_ur.isError():
                robot_listo = (res_ur.registers[0] == 1)
        except: pass

        roi = frame[ROI_COORD['y1']:ROI_COORD['y2'], ROI_COORD['x1']:ROI_COORD['x2']]
        results = yolo(roi, conf=conf_yolo, verbose=False)
        display_frame = frame.copy()

        cv2.putText(display_frame, f"PLC Registra: {clase_plc}", (10, 30), 0, 0.7, (255, 255, 255), 2)

        for r in results:
            for box in r.boxes:
                rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
                gx_mid, gy_mid = (rx1+rx2)//2 + ROI_COORD['x1'], (ry1+ry2)//2 + ROI_COORD['y1']
                rx_val, ry_val = pixel_to_robot(gx_mid, gy_mid)
                
                obj_crop = roi[ry1:ry2, rx1:rx2]
                if obj_crop.size == 0: continue

                # --- GUARDADO Y APRENDIZAJE ---
                if clase_plc != 0 and clase_plc != last_clase_plc:
                    folder_name = next((c for c in CLASS_NAMES if c.startswith(str(clase_plc))), None)
                    if folder_name:
                        ruta_save = os.path.join(BANCO_DATOS, folder_name)
                        if not os.path.exists(ruta_save): os.makedirs(ruta_save)
                        cv2.imwrite(os.path.join(ruta_save, f"snap_{int(time.time())}.jpg"), obj_crop)
                        print(f"📸 Imagen guardada en {folder_name}. Recargando comparador...")
                        memoria_ia = cargar_memoria(base_model)

                # --- CLASIFICACIÓN POR COMPARACIÓN ---
                img_p = Image.fromarray(cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB)).resize(IMG_SIZE)
                img_arr_input = np.expand_dims(np.array(img_p).astype(np.float32), axis=0)
                huella_actual = extraer_huella(img_arr_input, base_model)

                max_sim = -1.0
                mejor_clase = "Desconocido"

                for c_n, h_m in memoria_ia.items():
                    sim = np.dot(huella_actual, h_m)
                    if sim > max_sim:
                        max_sim = sim
                        mejor_clase = c_n

                if max_sim >= UMBRAL_SIMILITUD_MIN:
                    cod_material = int(mejor_clase.split('-')[0])
                    texto_ia = f"{mejor_clase} ({max_sim*100:.1f}%)"
                    color_box = (0, 255, 0)
                else:
                    cod_material = 10
                    texto_ia = f"DESCONOCIDO ({max_sim*100:.1f}%)"
                    color_box = (0, 0, 255)

                # --- ENVÍO AL ROBOT ---
                if robot_listo:
                    try:
                        vx, vy = 65536 + int(rx_val * 10), 65536 + int(ry_val * 10)
                        client_ur3e.write_register(128, cod_material)
                        client_ur3e.write_register(129, vx)
                        client_ur3e.write_register(130, vy)
                        client_ur3e.write_register(132, 1)
                    except: pass

                cv2.rectangle(display_frame, (rx1+ROI_COORD['x1'], ry1+ROI_COORD['y1']), (rx2+ROI_COORD['x1'], ry2+ROI_COORD['y1']), color_box, 2)
                cv2.putText(display_frame, texto_ia, (rx1+ROI_COORD['x1'], ry1+ROI_COORD['y1']-10), 0, 0.6, color_box, 2)

        last_clase_plc = clase_plc
        with lock:
            output_frame = display_frame.copy()
        
        cv2.imshow('DEBUG', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

finally:
    client_siemens.close(); client_ur3e.close(); cap.release(); cv2.destroyAllWindows()