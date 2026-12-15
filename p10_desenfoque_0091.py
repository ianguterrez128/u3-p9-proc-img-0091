
# ============================================================
# UIII ACT. 10 - DESENFOQUE CON OPENCV
# Alumno: Ian Gutierrez Saucedo
# NC: 0091
# Numero de lista: 25
# Imagen: Cate Blanchett
# ============================================================

import cv2
import numpy as np
import sys
from pathlib import Path

# ============================================================
# LECTURA DE LA IMAGEN ORIGINAL
# ============================================================

print("Cargando imagen original...")

carpeta = Path(__file__).parent
ruta_imagen = carpeta / "original.jpg"

img = cv2.imread(str(ruta_imagen))

if img is None:
    print("Error: No se encontro 'original.jpg'.")
    sys.exit()

cv2.imshow("0. Imagen Original - Cate Blanchett", img)

print("Presiona cualquier tecla para continuar...")
cv2.waitKey(0)

# ============================================================
# 1. DESENFOQUE GAUSSIANO
# ============================================================

print("\n1. Aplicando Desenfoque Gaussiano...")

gauss_img = cv2.GaussianBlur(img, (15, 15), 0)

cv2.imshow("1. Desenfoque Gaussiano", gauss_img)

cv2.imwrite(
    str(carpeta / "1_desenfoque_gaussiano.jpg"),
    gauss_img
)

print("Guardada: 1_desenfoque_gaussiano.jpg")
cv2.waitKey(0)

# ============================================================
# 2. CONVOLUCION PERSONALIZADA
# ============================================================

print("\n2. Aplicando Convolucion 2D...")

kernel = np.ones((9, 9), np.float32) / 81

conv_img = cv2.filter2D(img, -1, kernel)

cv2.imshow("2. Convolucion Kernel 9x9", conv_img)

cv2.imwrite(
    str(carpeta / "2_convolucion.jpg"),
    conv_img
)

print("Guardada: 2_convolucion.jpg")
cv2.waitKey(0)

# ============================================================
# 3. DESENFOQUE DE CAJA
# ============================================================

print("\n3. Aplicando Desenfoque de Caja...")

box_img = cv2.blur(img, (15, 15))

cv2.imshow("3. Desenfoque de Caja", box_img)

cv2.imwrite(
    str(carpeta / "3_desenfoque_caja.jpg"),
    box_img
)

print("Guardada: 3_desenfoque_caja.jpg")
cv2.waitKey(0)

# ============================================================
# 4. DESENFOQUE DE MEDIANA
# ============================================================

print("\n4. Aplicando Desenfoque de Mediana...")

median_img = cv2.medianBlur(img, 15)

cv2.imshow("4. Desenfoque de Mediana", median_img)

cv2.imwrite(
    str(carpeta / "4_desenfoque_mediana.jpg"),
    median_img
)

print("Guardada: 4_desenfoque_mediana.jpg")
cv2.waitKey(0)

# ============================================================
# CIERRE DEL PROGRAMA
# ============================================================

cv2.destroyAllWindows()

print("\nPractica completada.")
print("Se generaron las cuatro imagenes procesadas.")
print("pograma realizado por ian gutierrez NC = 0091")