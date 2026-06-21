# app.py
# SIGMA Vision - Imágenes como Señales 2D

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import cv2

from procesamiento.utils import (
    bytes_a_imagen,
    convertir_a_grises,
    convertir_a_rgb,
    validar_imagen
)

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Imágenes como Señales 2D",
    page_icon="📡",
    layout="wide",
)

st.title("Análisis de Imágenes como Señales Bidimensionales")
st.markdown("""
**Curso:** Teoría de Sistemas  

Demostración de que una imagen es una señal x(m,n),  
los filtros son sistemas LTI y la salida es y(m,n) = x * h.
""")

st.divider()

# ---------------------------------------------------------------------------
# CARGA DE IMAGEN
# ---------------------------------------------------------------------------
st.header("1. Carga de imagen")

archivo = st.file_uploader(
    "Sube una imagen",
    type=["jpg", "jpeg", "png"]
)

if archivo is None:
    st.info("Sube una imagen para iniciar el análisis.")
    st.stop()

bytes_img = archivo.read()

if len(bytes_img) > 10 * 1024 * 1024:
    st.error("Imagen muy grande (máx 10MB).")
    st.stop()

imagen_bgr = bytes_a_imagen(bytes_img)

if not validar_imagen(imagen_bgr):
    st.error("Imagen no válida.")
    st.stop()

imagen_rgb = convertir_a_rgb(imagen_bgr)
imagen_gris = convertir_a_grises(imagen_bgr)

st.success(f"Imagen cargada: {imagen_gris.shape[1]} x {imagen_gris.shape[0]}")

# ---------------------------------------------------------------------------
# VISUALIZACIÓN
# ---------------------------------------------------------------------------
st.header("2. Señales de entrada")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Imagen original")
    st.image(imagen_rgb, use_container_width=True)

with col2:
    st.subheader("Escala de grises x(m,n)")
    st.image(imagen_gris, use_container_width=True, clamp=True)

# ---------------------------------------------------------------------------
# CONVOLUCIÓN - FILTROS
# ---------------------------------------------------------------------------
st.divider()
st.header("3. Sistemas LTI (Filtros por convolución)")

img = imagen_gris.astype(np.float32)

# --- FILTRO PASA BAJAS (BLUR)
kernel_blur = np.ones((3, 3), np.float32) / 9
blur = cv2.filter2D(img, -1, kernel_blur)

# --- FILTRO PASA ALTAS (SHARPEN)
kernel_sharp = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], np.float32)

sharp = cv2.filter2D(img, -1, kernel_sharp)

# --- SOBEL (BORDES)
sobelx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
sobel = cv2.magnitude(sobelx, sobely)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Pasa bajas")
    st.image(blur, clamp=True)
    st.caption("Suaviza la señal eliminando altas frecuencias.")

with col2:
    st.subheader("Pasa altas")
    st.image(sharp, clamp=True)
    st.caption("Resalta detalles y bordes.")

with col3:
    st.subheader("Bordes (Sobel)")
    st.image(sobel, clamp=True)
    st.caption("Detecta cambios bruscos en la señal.")

# ---------------------------------------------------------------------------
# FOURIER
# ---------------------------------------------------------------------------
st.divider()
st.header("4. Análisis de Fourier")

f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
espectro = np.log(np.abs(fshift) + 1)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Espectro de frecuencia")
    st.image(espectro, clamp=True)

with col2:
    st.markdown("""
**Interpretación:**

- Centro → bajas frecuencias (zonas suaves)
- Bordes → altas frecuencias (detalles)

Los filtros espaciales afectan estas frecuencias.
""")

# ---------------------------------------------------------------------------
# COMPARACIÓN
# ---------------------------------------------------------------------------
st.divider()
st.header("5. Entrada vs Salida")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Entrada x(m,n)")
    st.image(img, clamp=True)

with col2:
    st.subheader("Salida (Blur)")
    st.image(blur, clamp=True)

st.caption("Sistema LTI: x(m,n) → h(m,n) → y(m,n)")