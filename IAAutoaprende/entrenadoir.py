import cv2
import os
import time
from ultralytics import YOLO

# --- CONFIGURACIÓN ---
MODEL_YOLO = 'yolov8n.pt'
BANCO_DATOS = 'banco_imagenes_ia'
ROI_COORD = {'x1': 2, 'x2': 571, 'y1': 254, 'y2': 382}

MAPA_CLASES = {
    '1': '1-PET', '2': '2-HDPE', '4': '4-LDPE',
    '5': '5-PP', '6': '6-PS', '7': '7-Metal'
}

# Crear carpetas
for nombre_carpeta in MAPA_CLASES.values():
    os.makedirs(os.path.join(BANCO_DATOS, nombre_carpeta), exist_ok=True)

# Cargar YOLO
model = YOLO(MODEL_YOLO)

# Función vacía para el trackbar
def nothing(x):
    pass

# Configuración de ventana y Trackbar
cv2.namedWindow('Capturador')
# Creamos el trackbar: nombre, ventana, valor inicial, valor máximo, función
cv2.createTrackbar('Confianza', 'Capturador', 30, 100, nothing)

cap = cv2.VideoCapture(0)

print("--- CAPTURADOR CON SENSIBILIDAD VARIABLE ---")
print("Ajusta el slider 'Confianza' para filtrar detecciones.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Leer el valor del Trackbar (0-100) y convertirlo a decimal (0.0 - 1.0)
    conf_trackbar = cv2.getTrackbarPos('Confianza', 'Capturador')
    umbral_conf = conf_trackbar / 100.0

    # Dibujar ROI
    cv2.rectangle(frame, (ROI_COORD['x1'], ROI_COORD['y1']), (ROI_COORD['x2'], ROI_COORD['y2']), (255, 255, 0), 2)
    
    # YOLO con la confianza del Trackbar
    roi = frame[ROI_COORD['y1']:ROI_COORD['y2'], ROI_COORD['x1']:ROI_COORD['x2']]
    results = model(roi, conf=umbral_conf, verbose=False)

    display_frame = frame.copy()
    recortes_actuales = []

    # Mostrar el umbral actual en pantalla
    cv2.putText(display_frame, f"Umbral: {umbral_conf:.2f}", (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    for r in results:
        for box in r.boxes:
            rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
            gx1, gy1 = rx1 + ROI_COORD['x1'], ry1 + ROI_COORD['y1']
            gx2, gy2 = rx2 + ROI_COORD['x1'], ry2 + ROI_COORD['y1']
            
            # Dibujar detecciones
            cv2.rectangle(display_frame, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
            cv2.putText(display_frame, f"Conf: {float(box.conf):.2f}", (gx1, gy1-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            crop = roi[ry1:ry2, rx1:rx2]
            if crop.size > 0:
                recortes_actuales.append(crop)

    cv2.imshow('Capturador', display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    char_key = chr(key)

    if char_key in MAPA_CLASES:
        if recortes_actuales:
            nombre_carpeta = MAPA_CLASES[char_key]
            for i, img_recortada in enumerate(recortes_actuales):
                filename = f"cap_{int(time.time())}_{i}.jpg"
                cv2.imwrite(os.path.join(BANCO_DATOS, nombre_carpeta, filename), img_recortada)
                print(f"✅ Guardado en {nombre_carpeta} con conf {umbral_conf:.2f}")
        else:
            print("❌ Nada que guardar (sube la sensibilidad o mueve el objeto)")

    elif char_key == 'q':
        break

cap.release()
cv2.destroyAllWindows()