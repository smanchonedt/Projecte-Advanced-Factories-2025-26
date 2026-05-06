import cv2
import numpy as np
import json
import threading
import time
import os
from pymodbus.client import ModbusTcpClient

# --- CONFIGURACIÓN ---
NOMBRE_ARCHIVO = "calibracion.json"
UR3E_IP = "10.200.206.30"
REG_LECTURA_X, REG_LECTURA_Y = 400, 401
REG_ENVIO_X, REG_ENVIO_Y = 129, 130
REG_TRIGGER_134 = 134
REG_TRIGGER_135 = 135

ESCALA = 10000
OFFSET = 30000

# --- INICIALIZACIÓN DEL ARCHIVO ---
print(f"🛠️ Inicializando archivo: {os.path.abspath(NOMBRE_ARCHIVO)}")
with open(NOMBRE_ARCHIVO, "w") as f:
    json.dump([], f) 

client = ModbusTcpClient(UR3E_IP, port=502, timeout=0.2)
com_lock = threading.Lock() 

def to_human(val_reg): 
    val = val_reg - 65536 if val_reg > 32767 else val_reg
    return val / ESCALA

def to_robot(val_metros):
    return int(round(val_metros * ESCALA) + OFFSET)

estado_robot = {"rx_m": 0.0, "ry_m": 0.0, "conectado": False, "sync_done": False}
pos_control = {"x": 0.0, "y": 0.0} 

def hilo_modbus():
    global estado_robot, pos_control
    if client.connect():
        estado_robot["conectado"] = True
        while estado_robot["conectado"]:
            with com_lock:
                res = client.read_holding_registers(REG_LECTURA_X, count=2)
            if not res.isError():
                estado_robot["rx_m"] = to_human(res.registers[0])
                estado_robot["ry_m"] = to_human(res.registers[1])
                if not estado_robot["sync_done"]:
                    pos_control["x"], pos_control["y"] = estado_robot["rx_m"], estado_robot["ry_m"]
                    estado_robot["sync_done"] = True
            time.sleep(0.01)
    client.close()

def ejecutar():
    global estado_robot, pos_control
    paso = 0.005 
    puntos = []
    idx = 0
    e134, e135 = 0, 0
    ALTO_CABECERA = 120 # Píxeles extra para el menú

    threading.Thread(target=hilo_modbus, daemon=True).start()
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("CALIBRADOR LIBRE")

    def mouse_callback(event, x, y, flags, param):
        nonlocal puntos
        if event == cv2.EVENT_LBUTTONDOWN:
            # Ajustamos la coordenada Y porque la imagen real empieza después de la cabecera
            y_real = y - ALTO_CABECERA
            if y_real >= 0 and len(puntos) < 9:
                puntos.append({'pixel': [x, y_real], 'robot_reg': None})
    
    cv2.setMouseCallback("CALIBRADOR LIBRE", mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        h, w, _ = frame.shape
        # Creamos un lienzo nuevo: Ancho de cámara x (Alto cámara + Cabecera)
        canvas = np.zeros((h + ALTO_CABECERA, w, 3), dtype=np.uint8)
        # Pegamos la cámara en la parte inferior
        canvas[ALTO_CABECERA:, :] = frame

        key = cv2.waitKey(1) & 0xFF

        if estado_robot["sync_done"]:
            if key == ord('1'): paso = 0.001
            elif key == ord('2'): paso = 0.005

            moved = False
            if key == ord('w'): pos_control["x"] -= paso; moved = True
            elif key == ord('s'): pos_control["x"] += paso; moved = True
            elif key == ord('a'): pos_control["y"] -= paso; moved = True
            elif key == ord('d'): pos_control["y"] += paso; moved = True
            
            if moved:
                with com_lock:
                    client.write_register(REG_ENVIO_X, to_robot(pos_control["x"]))
                    client.write_register(REG_ENVIO_Y, to_robot(pos_control["y"]))

            if key == 32: # ESPACIO
                e134 = 1 if e134 == 0 else 0
                with com_lock: client.write_register(REG_TRIGGER_134, e134)
            elif key == ord('f'): # F
                e135 = 1 if e135 == 0 else 0
                with com_lock: client.write_register(REG_TRIGGER_135, e135)

        if key == ord('r'):
            puntos = []; idx = 0; estado_robot["sync_done"] = False
            with open(NOMBRE_ARCHIVO, "w") as f: json.dump([], f)
            with com_lock:
                client.write_register(REG_TRIGGER_134, 0)
                client.write_register(REG_TRIGGER_135, 0)

        if key == 13 and idx < len(puntos) and puntos[idx]['robot_reg'] is None:
            puntos[idx]['robot_reg'] = [estado_robot["rx_m"], estado_robot["ry_m"]]
            idx += 1
            with open(NOMBRE_ARCHIVO, "w") as f:
                json.dump(puntos, f, indent=4)
            print(f"✅ Punto {idx} guardado.")

        # --- DIBUJAR INTERFAZ EN EL LIENZO (CANVAS) ---
        cv2.putText(canvas, f"ROBOT: {estado_robot['rx_m']:.4f}, {estado_robot['ry_m']:.4f}", (15, 25), 0, 0.5, (0,255,0), 1)
        cv2.putText(canvas, f"PASO: {paso*1000:.0f}mm | F(135): {e135} | ESP(134): {e134}", (15, 50), 0, 0.5, (255, 255, 0), 1)
        cv2.putText(canvas, f"PUNTOS IMAGEN: {len(puntos)}/9 | PUNTOS ROBOT: {idx}/9", (15, 75), 0, 0.5, (255,255,255), 1)
        cv2.putText(canvas, "WASD: Mover | CLICK: Marcar | ENTER: Capturar Robot", (15, 100), 0, 0.4, (200,200,200), 1)

        # Dibujar puntos sobre el área de la cámara
        for i, p in enumerate(puntos):
            px, py = p['pixel']
            # Sumamos ALTO_CABECERA para que el punto se dibuje en el lugar correcto del lienzo
            color = (0, 255, 0) if p['robot_reg'] else (0, 0, 255)
            cv2.circle(canvas, (px, py + ALTO_CABECERA), 5, color, -1)
            cv2.putText(canvas, str(i+1), (px+10, py + ALTO_CABECERA - 10), 0, 0.5, (0,255,255), 1)

        cv2.imshow("CALIBRADOR LIBRE", canvas)
        if key == ord('q'): break

    cap.release(); cv2.destroyAllWindows(); client.close()

if __name__ == "__main__":
    ejecutar()