
import cv2
import time
import os
from ultralytics import YOLO
from collections import Counter

# =====================================================
# CONFIGURACION
# =====================================================

CARPETA = os.path.dirname(os.path.abspath(__file__))

VIDEO_ENTRADA = os.path.join(
    CARPETA, "images", "video_1.mp4"
)

VIDEO_SALIDA = os.path.join(
    CARPETA, "video_1_detectado.mp4"
)

# Modelo ligero
MODELO = "yolo11n.pt"

CONFIANZA = 0.20

# Resolucion de inferencia
TAMANO_IMAGEN = 640

# Ancho de visualizacion y video de salida
ANCHO_SALIDA = 960

# =====================================================
# CLASES COCO
# =====================================================

CLASES_VEHICULOS = [2, 3, 5, 7]

NOMBRES = {
    2: "CARRO",
    3: "MOTOCICLETA",
    5: "BUS",
    7: "CAMION"
}

# =====================================================
# REGION DE INTERES
# Coordenadas sobre el video ORIGINAL
# =====================================================

ROI_X1 = 320
ROI_Y1 = 500

ROI_X2 = 760
ROI_Y2 = 600

COLOR_ROI = (0, 0, 255)
COLOR_DETECCION = (0, 255, 0)

# =====================================================
# VERIFICAR VIDEO
# =====================================================

if not os.path.exists(VIDEO_ENTRADA):
    print("ERROR: No se encuentra el video")
    print(VIDEO_ENTRADA)
    raise SystemExit

# =====================================================
# CARGAR MODELO
# =====================================================

print("Cargando modelo YOLO...")

modelo = YOLO(MODELO)

print("Modelo cargado")

# =====================================================
# ABRIR VIDEO
# =====================================================

cap = cv2.VideoCapture(VIDEO_ENTRADA)

if not cap.isOpened():
    print("No se pudo abrir el video")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)

ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# =====================================================
# VALIDAR ROI
# =====================================================

ROI_X1 = max(0, min(ROI_X1, ancho - 1))
ROI_Y1 = max(0, min(ROI_Y1, alto - 1))

ROI_X2 = max(0, min(ROI_X2, ancho))
ROI_Y2 = max(0, min(ROI_Y2, alto))

if ROI_X1 >= ROI_X2 or ROI_Y1 >= ROI_Y2:
    print("ERROR: Coordenadas ROI incorrectas")
    cap.release()
    raise SystemExit

# =====================================================
# CONFIGURAR VIDEO DE SALIDA
# =====================================================

factor = ANCHO_SALIDA / ancho

alto_salida = int(alto * factor)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    VIDEO_SALIDA,
    fourcc,
    fps if fps > 0 else 25,
    (ANCHO_SALIDA, alto_salida)
)

if not out.isOpened():
    print("No se pudo crear el video de salida")
    cap.release()
    raise SystemExit

# =====================================================
# VARIABLES
# =====================================================

frame_actual = 0

tiempo_inicio = time.time()

# =====================================================
# PROCESAMIENTO
# =====================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_actual += 1

    # ================================================
    # RECORTAR SOLAMENTE LA REGION ROI
    # ================================================

    recorte = frame[
        ROI_Y1:ROI_Y2,
        ROI_X1:ROI_X2
    ]

    # ================================================
    # DETECCION YOLO SOBRE EL RECORTE
    # ================================================

    resultados = modelo.predict(
        source=recorte,
        conf=CONFIANZA,
        imgsz=TAMANO_IMAGEN,
        classes=CLASES_VEHICULOS,
        iou=0.50,
        max_det=300,
        verbose=False
    )

    resultado = resultados[0]

    conteo = Counter()

    # ================================================
    # PROCESAR DETECCIONES
    # ================================================

    if resultado.boxes is not None:

        for caja in resultado.boxes:

            clase = int(caja.cls[0])

            confianza = float(caja.conf[0])

            # Coordenadas relativas al recorte
            x1, y1, x2, y2 = map(
                int, caja.xyxy[0]
            )

            # Convertir a coordenadas originales
            x1 += ROI_X1
            x2 += ROI_X1

            y1 += ROI_Y1
            y2 += ROI_Y1

            nombre = NOMBRES[clase]

            conteo[nombre] += 1

            # Dibujar deteccion
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                COLOR_DETECCION,
                2
            )

            cv2.putText(
                frame,
                f"{nombre} {confianza:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLOR_DETECCION,
                2
            )

    # ================================================
    # DIBUJAR ROI
    # ================================================

    cv2.rectangle(
        frame,
        (ROI_X1, ROI_Y1),
        (ROI_X2, ROI_Y2),
        COLOR_ROI,
        3
    )

    cv2.putText(
        frame,
        "REGION DE DETECCION",
        (ROI_X1, max(ROI_Y1 - 12, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        COLOR_ROI,
        2
    )

    # ================================================
    # PANEL DE INFORMACION
    # ================================================

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (330, 165),
        (0, 0, 0),
        -1
    )

    frame = cv2.addWeighted(
        overlay, 0.65,
        frame, 0.35,
        0
    )

    cv2.putText(
        frame,
        "DETECCION VEHICULAR YOLO",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    datos = [
        ("CARROS", "CARRO", (0, 255, 0)),
        ("MOTOS", "MOTOCICLETA", (0, 255, 255)),
        ("BUSES", "BUS", (255, 150, 0)),
        ("CAMIONES", "CAMION", (255, 255, 255))
    ]

    for i, (etiqueta, clave, color) in enumerate(datos):

        cv2.putText(
            frame,
            f"{etiqueta}: {conteo[clave]}",
            (20, 65 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    # ================================================
    # REDIMENSIONAR VIDEO
    # ================================================

    frame_pequeno = cv2.resize(
        frame,
        (ANCHO_SALIDA, alto_salida),
        interpolation=cv2.INTER_AREA
    )

    # Guardar
    out.write(frame_pequeno)

    # Mostrar
    cv2.imshow(
        "DETECCION VEHICULAR - ROI OPTIMIZADO",
        frame_pequeno
    )

    # Salir con ESC
    if cv2.waitKey(1) & 0xFF == 27:
        print("Procesamiento detenido")
        break

    # Progreso
    if frame_actual % 100 == 0:
        print(
            f"Procesando {frame_actual}/{total_frames}"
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

print("Frames:", frame_actual)

print("Tiempo:", round(tiempo_total, 2), "segundos")

print("Video generado:", VIDEO_SALIDA)

print("================================")
