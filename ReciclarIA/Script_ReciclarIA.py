import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import os
import time
import threading
import json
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
UMBRAL_SIMILITUD_MIN = 0.50 

ESCALA = 10000
OFFSET = 30000

# --- 2. SELECCIÓN DE ÁREA (ROI POLIGONAL) ---
puntos_roi = []
def seleccionar_puntos(event, x, y, flags, param):
    global puntos_roi
    if event == cv2.EVENT_LBUTTONDOWN and len(puntos_roi) < 4:
        puntos_roi.append((x, y))
        print(f"📍 Punto {len(puntos_roi)} seleccionado: ({x}, {y})")

# --- 3. CARGA DE CALIBRACIÓN Y HOMOGRAFÍA ---
def cargar_homografia(archivo_json="calibracion.json"):
    if not os.path.exists(archivo_json):
        print(f"❌ ERROR: No se encuentra {archivo_json}.")
        return np.eye(3)
    with open(archivo_json, "r") as f:
        datos = json.load(f)
    puntos_validos = [p for p in datos if p.get('robot_reg') is not None]
    if len(puntos_validos) < 4: return np.eye(3)
    
    pts_pixel = np.array([p['pixel'] for p in puntos_validos], dtype=np.float32)
    pts_robot = np.array([p['robot_reg'] for p in puntos_validos], dtype=np.float32)
    matriz_h, _ = cv2.findHomography(pts_pixel, pts_robot)
    return matriz_h

H = cargar_homografia()

def pixel_to_robot(u, v):
    p = np.array([u, v, 1], dtype=np.float32).reshape(3, 1)
    t = H @ p
    t /= t[2]
    return float(t[0]), float(t[1])

# --- 4. FUNCIONES DE IA ---
def extraer_huella(img_input, model):
    img_pre = tf.keras.applications.mobilenet_v2.preprocess_input(img_input)
    preds = model.predict(img_pre, verbose=0)
    vector = preds[0]
    return vector / np.linalg.norm(vector)

def cargar_memoria(model):
    huellas = {}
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
        if vectores: huellas[clase] = np.mean(vectores, axis=0)
    return huellas

# --- 5. INICIALIZACIÓN ---
base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, pooling='avg', weights='imagenet')
yolo = YOLO('yolov8n.pt')
memoria_ia = cargar_memoria(base_model)
client_siemens = ModbusTcpClient(PLC_SIEMENS_IP, port=502)
client_ur3e = ModbusTcpClient(UR3E_IP, port=502)
modbus_lock = threading.Lock()
frame_lock = threading.Lock()
output_frame = None

# Servidor Flask
app = Flask(__name__)
@app.route('/foto.jpg')
def snapshot():
    global output_frame
    with frame_lock:
        if output_frame is not None:
            ret, buffer = cv2.imencode('.jpg', output_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            return Response(buffer.tobytes(), mimetype='image/jpeg')
    return "Error", 500

@app.route('/')
def index():
    return '<html><head><meta http-equiv="refresh" content="0.1"></head><body style="margin:0;background:#000;"><img src="/foto.jpg" style="width:100vw;height:100vh;object-fit:contain;"></body></html>'

threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000), daemon=True).start()

# --- 6. BUCLE PRINCIPAL ---
cap = cv2.VideoCapture(0)
cv2.namedWindow('SISTEMA_IA_ROBOT')
cv2.setMouseCallback('SISTEMA_IA_ROBOT', seleccionar_puntos)

# PASO 1: Selección del Área de Trabajo
print("🖱️ Haz clic en 4 puntos para definir el área de detección...")
while len(puntos_roi) < 4:
    ret, frame = cap.read()
    if not ret: break
    temp_frame = frame.copy()
    for p in puntos_roi:
        cv2.circle(temp_frame, p, 5, (0, 255, 255), -1)
    cv2.putText(temp_frame, f"Selecciona 4 puntos: {len(puntos_roi)}/4", (20, 40), 0, 0.8, (0, 255, 255), 2)
    cv2.imshow('SISTEMA_IA_ROBOT', temp_frame)
    cv2.waitKey(1)

# Crear máscara del área seleccionada
roi_poly = np.array(puntos_roi, dtype=np.int32)
mask = np.zeros((int(cap.get(4)), int(cap.get(3))), dtype=np.uint8)
cv2.fillPoly(mask, [roi_poly], 255)

last_clase_plc = 0

# PASO 2: Ejecución principal
try:
    cv2.createTrackbar('Conf YOLO %', 'SISTEMA_IA_ROBOT', 15, 100, lambda x: None)
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        # Aplicar máscara: solo vemos lo que está dentro de los 4 puntos
        frame_masked = cv2.bitwise_and(frame, frame, mask=mask)
        
        conf_yolo = cv2.getTrackbarPos('Conf YOLO %', 'SISTEMA_IA_ROBOT') / 100.0
        
        # Lectura Modbus
        clase_plc = 0
        robot_listo = False
        with modbus_lock:
            try:
                res_s = client_siemens.read_holding_registers(0, count=1)
                if not res_s.isError(): clase_plc = res_s.registers[0]
                res_ur = client_ur3e.read_holding_registers(131, count=1)
                if not res_ur.isError(): robot_listo = (res_ur.registers[0] == 1)
            except: pass

        # YOLO sobre la imagen enmascarada
        results = yolo(frame_masked, conf=conf_yolo, verbose=False)
        display_frame = frame.copy()
        # Dibujar área de detección en el display
        cv2.polylines(display_frame, [roi_poly], True, (255, 0, 0), 2)

        for r in results:
            for box in r.boxes:
                rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
                gx_mid, gy_mid = (rx1 + rx2) // 2, (ry1 + ry2) // 2
                
                # Transformar a METROS
                x_m, y_m = pixel_to_robot(gx_mid, gy_mid)
                obj_crop = frame[ry1:ry2, rx1:rx2]
                if obj_crop.size == 0: continue

                # Aprendizaje PLC
                if clase_plc != 0 and clase_plc != last_clase_plc:
                    folder = next((c for c in CLASS_NAMES if c.startswith(str(clase_plc))), None)
                    if folder:
                        ruta_save = os.path.join(BANCO_DATOS, folder)
                        if not os.path.exists(ruta_save): os.makedirs(ruta_save)
                        cv2.imwrite(os.path.join(ruta_save, f"img_{int(time.time())}.jpg"), obj_crop)
                        memoria_ia = cargar_memoria(base_model)

                # IA Clasificación
                img_p = Image.fromarray(cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB)).resize(IMG_SIZE)
                img_arr = np.expand_dims(np.array(img_p).astype(np.float32), axis=0)
                huella = extraer_huella(img_arr, base_model)

                max_sim, mejor_clase = -1.0, "Desconocido"
                for c_n, h_m in memoria_ia.items():
                    sim = np.dot(huella, h_m)
                    if sim > max_sim: max_sim, mejor_clase = sim, c_n

                if max_sim >= UMBRAL_SIMILITUD_MIN:
                    cod_material = int(mejor_clase.split('-')[0])
                    color_box = (0, 255, 0)
                else:
                    cod_material, color_box = 10, (0, 0, 255)

                # Envío Modbus
                if robot_listo:
                    vx_reg = int(round(x_m * ESCALA) + OFFSET)
                    vy_reg = int(round(y_m * ESCALA) + OFFSET)
                    with modbus_lock:
                        try:
                            client_ur3e.write_register(128, cod_material)
                            client_ur3e.write_register(129, vx_reg)
                            client_ur3e.write_register(130, vy_reg)
                            client_ur3e.write_register(132, 1)
                            print(f"🤖 OK: {mejor_clase} enviada.")
                        except: pass

                cv2.rectangle(display_frame, (rx1, ry1), (rx2, ry2), color_box, 2)
                cv2.putText(display_frame, f"{mejor_clase}", (rx1, ry1-10), 0, 0.5, color_box, 1)

        last_clase_plc = clase_plc
        with frame_lock: output_frame = display_frame.copy()
        cv2.imshow('SISTEMA_IA_ROBOT', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

finally:
    client_siemens.close(); client_ur3e.close(); cap.release(); cv2.destroyAllWindows()