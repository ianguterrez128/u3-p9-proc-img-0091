
# UIII Act. 9: Procesamiento de imágenes con OpenCV y Python
# Alumno: Ian Gutierrez Saucedo
# NC: 0091
# Asignatura: Soluciona problemas de Visión Artificial
# Especialidad: Inteligencia Artificial (3er semestre)
# Número de lista: 25
# Imagen: Cate Blanchett

import cv2
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. RUTAS DEL PROYECTO
# --------------------------------------------------

CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales-0091"
CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img-0091"

RUTA_ORIGINAL = CARPETA_IMAGENES / "imagen-original-0091.jpg"
RUTA_SECUNDARIA = CARPETA_IMAGENES / "imagen-secundaria-0091.jpg"

CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LEER LAS IMÁGENES ORIGINALES
# --------------------------------------------------

imagen = cv2.imread(str(RUTA_ORIGINAL))
imagen_b = cv2.imread(str(RUTA_SECUNDARIA))

if imagen is None:
    raise FileNotFoundError("No se encontró la imagen principal.")

if imagen_b is None:
    raise FileNotFoundError("No se encontró la imagen secundaria.")

alto, ancho = imagen.shape[:2]

# Ajustar la segunda imagen al tamaño de la primera
imagen_b = cv2.resize(imagen_b, (ancho, alto))

print("IMÁGENES LEÍDAS CORRECTAMENTE")
print("Imagen principal: Cate Blanchett")
print("Ancho:", ancho, "píxeles")
print("Alto:", alto, "píxeles")

# --------------------------------------------------
# 3. FUNCIÓN PARA GUARDAR Y MOSTRAR RESULTADOS
# --------------------------------------------------

def guardar_mostrar(nombre, resultado):

    ruta = CARPETA_RESULTADOS / nombre

    cv2.imwrite(str(ruta), resultado)

    print("Imagen guardada:", nombre)

    cv2.imshow(nombre, resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Imagen original
guardar_mostrar("00-imagen-original.jpg", imagen)

# --------------------------------------------------
# 4. TRASLACIÓN
# --------------------------------------------------

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

imagen_trasladada = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto)
)

guardar_mostrar("01-traslacion.jpg", imagen_trasladada)

# --------------------------------------------------
# 5. ROTACIÓN: 30, 45 Y 75 GRADOS
# --------------------------------------------------

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    imagen_rotada = cv2.warpAffine(
        imagen,
        matriz_rotacion,
        (ancho, alto)
    )

    guardar_mostrar(
        f"02-rotacion-{angulo}-grados.jpg",
        imagen_rotada
    )

# --------------------------------------------------
# 6. VOLTEO HORIZONTAL Y VERTICAL
# --------------------------------------------------

imagen_horizontal = cv2.flip(imagen, 1)

guardar_mostrar(
    "03-volteo-horizontal.jpg",
    imagen_horizontal
)

imagen_vertical = cv2.flip(imagen, 0)

guardar_mostrar(
    "04-volteo-vertical.jpg",
    imagen_vertical
)

# --------------------------------------------------
# 7. CIZALLAMIENTO HORIZONTAL Y VERTICAL
# --------------------------------------------------

factor_horizontal = 0.3

matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0]
])

imagen_cizallada_h = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_h,
    (ancho, alto)
)

guardar_mostrar(
    "05-cizallamiento-horizontal.jpg",
    imagen_cizallada_h
)

factor_vertical = 0.3

matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0]
])

imagen_cizallada_v = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_v,
    (ancho, alto)
)

guardar_mostrar(
    "06-cizallamiento-vertical.jpg",
    imagen_cizallada_v
)

# --------------------------------------------------
# 8. ESCALADO: ACERCAR Y ALEJAR
# --------------------------------------------------

imagen_acercada = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

guardar_mostrar(
    "07-escalado-acercar.jpg",
    imagen_acercada
)

imagen_alejada = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

guardar_mostrar(
    "08-escalado-alejar.jpg",
    imagen_alejada
)

# --------------------------------------------------
# 9. OPERACIONES ARITMÉTICAS
# --------------------------------------------------

# Suma
suma = cv2.add(imagen, imagen_b)

guardar_mostrar("09-suma.jpg", suma)

# Resta
resta = cv2.subtract(imagen, imagen_b)

guardar_mostrar("10-resta.jpg", resta)

# Multiplicación
multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0
)

guardar_mostrar("11-multiplicacion.jpg", multiplicacion)

# División
divisor = np.where(
    imagen_b == 0,
    1,
    imagen_b
).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0
)

guardar_mostrar("12-division.jpg", division)

# --------------------------------------------------
# 10. ENMASCARAMIENTO
# --------------------------------------------------

mascara = np.zeros(
    (alto, ancho),
    dtype=np.uint8
)

centro_mascara = (ancho // 2, alto // 2)

radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1
)

imagen_enmascarada = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara
)

guardar_mostrar(
    "13-enmascaramiento.jpg",
    imagen_enmascarada
)

# --------------------------------------------------
# 11. FUSIÓN DE IMÁGENES
# --------------------------------------------------

imagen_fusionada = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0
)

guardar_mostrar("14-fusion.jpg", imagen_fusionada)

# --------------------------------------------------
# 12. FINALIZAR
# --------------------------------------------------

print("\n¡PRÁCTICA TERMINADA!")
print("Todos los resultados se guardaron en:")
print(CARPETA_RESULTADOS)
print("programa realizado por ian gutierrez NC = 0091")