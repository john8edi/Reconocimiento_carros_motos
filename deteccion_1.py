# crear entorno virtual-->  python -m venv venv
# Activar entorno virtual-->    venv\Scripts\activate
# Actualizar pip--> python -m pip install --upgrade pip
# Instalación Yolo-->    pip install ultralytics opencv-python


import cv2
import time
from ultralytics import YOLO
from collections import Counter
import os

# =====================================================
# CONFIGURACION
# =====================================================
VIDEO_ENTRADA = "images/video_1.mp4"
VIDEO_SALIDA = "video_1_detectado.mp4"

MODELO = "yolo11n.pt"

CONFIANZA = 0.20
TAMANO_IMAGEN = 1280    # 640

# Clases COCO
# 2 = Car
# 3 = Motorcycle
# 5 = Bus
# 7 = Truck

CLASES_VEHICULOS = [2, 3, 5, 7]

NOMBRES = {
    2: "CARRO",
    3: "MOTOCICLETA",
    5: "BUS",
    7: "CAMION"
}

# =====================================================
# VERIFICAR VIDEO
# =====================================================

if not os.path.exists(VIDEO_ENTRADA):
    print("ERROR: No se encuentra video_1.mp4")
    exit()

# =====================================================
# CARGAR MODELO YOLO
# =====================================================

print("Cargando modelo YOLO...")
modelo = YOLO(MODELO)

print("Modelo cargado correctamente")

# =====================================================
# ABRIR VIDEO
# =====================================================

cap = cv2.VideoCapture(VIDEO_ENTRADA)

if not cap.isOpened():
    print("ERROR: No se pudo abrir el video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("--------------------------------")
print("VIDEO CARGADO")
print("Resolucion:", ancho, "x", alto)
print("FPS:", fps)
print("Frames:", total_frames)
print("--------------------------------")

# =====================================================
# CREAR VIDEO DE SALIDA
# =====================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    VIDEO_SALIDA,
    fourcc,
    fps if fps > 0 else 25,
    (ancho, alto)
)

# =====================================================
# CONTADORES
# =====================================================

frame_actual = 0

vehiculos_detectados = Counter()

tiempo_inicio = time.time()

# =====================================================
# PROCESAMIENTO
# =====================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_actual += 1

    # Deteccion YOLO
    resultados = modelo.predict(
    source=frame,
    conf=CONFIANZA,
    imgsz=TAMANO_IMAGEN,
    classes=CLASES_VEHICULOS,
    iou=0.50,
    max_det=500,
    verbose=False
)

    resultado = resultados[0]

    # Contadores del frame actual
    conteo_frame = Counter()

    # Procesar detecciones
    if resultado.boxes is not None:

        for caja in resultado.boxes:

            clase = int(caja.cls[0])
            confianza = float(caja.conf[0])

            nombre = NOMBRES.get(clase, "VEHICULO")

            conteo_frame[nombre] += 1

            # Coordenadas
            x1, y1, x2, y2 = map(
                int, caja.xyxy[0]
            )

            # Dibujar rectangulo
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Etiqueta
            etiqueta = f"{nombre} {confianza:.2f}"

            cv2.putText(
                frame,
                etiqueta,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # =================================================
    # PANEL DE INFORMACION
    # =================================================

    alto_panel = 145

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (340, alto_panel),
        (0, 0, 0),
        -1
    )

    frame = cv2.addWeighted(
        overlay, 0.65,
        frame, 0.35,
        0
    )

    # Mostrar informacion
    cv2.putText(
        frame,
        "SISTEMA DETECCION VEHICULAR",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Carros: {conteo_frame['CARRO']}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Motos: {conteo_frame['MOTOCICLETA']}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Buses: {conteo_frame['BUS']}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 150, 0),
        2
    )

    cv2.putText(
        frame,
        f"Camiones: {conteo_frame['CAMION']}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # =================================================
    # GUARDAR VIDEO
    # =================================================

    out.write(frame)

    # Mostrar video
    cv2.imshow(
        "DETECCION DE VEHICULOS - YOLO",
        frame
    )

    # Salir con ESC
    if cv2.waitKey(1) & 0xFF == 27:
        print("Procesamiento detenido por usuario")
        break

    # Progreso
    if frame_actual % 100 == 0:
        print(
            f"Procesando frame: {frame_actual}/{total_frames}"
        )

# =====================================================
# FINALIZAR
# =====================================================

cap.release()
out.release()
cv2.destroyAllWindows()

tiempo_total = time.time() - tiempo_inicio

print("\n================================")
print("PROCESAMIENTO FINALIZADO")
print("================================")

print("Frames procesados:", frame_actual)

print("Tiempo:", round(tiempo_total, 2), "segundos")

print("\nVIDEO GENERADO:")
print(VIDEO_SALIDA)

print("================================")
