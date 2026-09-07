import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import torch

def histograma(img):
    """Cuenta de píxeles por nivel de intensidad, 0 a 255."""
    return np.bincount(img.ravel(), minlength=256)

def triptico(original, transformada, lut, titulo=""):
    """Imagen resultante, curva de transformación y ambos histogramas.

    La curva se dibuja a partir de la LUT: es literalmente la tabla que se aplicó,
    no una reconstrucción teórica de ella.
    """
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.1))

    ax[0].imshow(transformada, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title(titulo or "resultado")
    ax[0].axis("off")

    ax[1].plot([0, 255], [0, 255], "--", lw=0.8, color="gray")   # identidad, de referencia
    ax[1].plot(np.arange(256), lut, lw=1.6)
    ax[1].set(xlim=(0, 255), ylim=(0, 255), xlabel="r (entrada)", ylabel="s = T(r)",
              title="función de transformación", aspect="equal")

    ax[2].plot(histograma(original), lw=0.9, alpha=0.55, label="original")
    ax[2].plot(histograma(transformada), lw=0.9, label="transformada")
    ax[2].set(xlim=(0, 255), xlabel="nivel", title="histograma")
    ax[2].legend(fontsize=7)
    plt.show()

def mostrar(imagenes, titulos, filas=1, figsize=None):
    n = len(imagenes)
    cols = int(np.ceil(n / filas))
    fig, axes = plt.subplots(filas, cols, figsize=figsize or (2.9 * cols, 3.1 * filas))
    for ax, im, t in zip(np.atleast_1d(axes).ravel(), imagenes, titulos):
        ax.imshow(im, cmap=None if im.ndim == 3 else "gray",
                  **({} if im.ndim == 3 else dict(vmin=0, vmax=255)))
        ax.set_title(t)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    plt.show()

def niveles_usados(img):
    """Cuántos de los 256 niveles posibles aparecen efectivamente en la imagen."""
    return len(np.unique(img))

def entropia(img):
    """Entropía de primer orden en bits/píxel: cuánta información porta el histograma."""
    p = histograma(img).astype(np.float64)
    p = p[p > 0] / img.size
    return -(p * np.log2(p)).sum()

def mostrar_histogramas(histogramas, titulos, filas=1, figsize=None):
    n = len(histogramas)
    cols = int(np.ceil(n / filas))
    fig, axes = plt.subplots(filas, cols, figsize=figsize or (2.9 * cols, 3.1 * filas))
    for ax, h, t in zip(np.atleast_1d(axes).ravel(), histogramas, titulos):
        ax.plot(h, lw=0.9)
        ax.set(xlim=(0, 255), xlabel="nivel", title=t)
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    plt.show()

def _aplicar_transformacion(img, lut, bgr=True):
    """
    Función auxiliar para aplicar la LUT según la bandera bgr.
    """
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    if bgr:
        return cv2.LUT(img, lut)
    else:
        # Espacio YCrCb en OpenCV (Y=canal 0, Cr=canal 1, Cb=canal 2)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_proc = cv2.LUT(y, lut)
        ycrcb_proc = cv2.merge([y_proc, cr, cb])
        return cv2.cvtColor(ycrcb_proc, cv2.COLOR_YCrCb2BGR)


def gamma_transformation(img, gamma=0.4, bgr=True):
    """
    Transformación de potencia: s = ((r / 255) ** gamma) * 255
    """
    r = np.arange(256, dtype=np.float32)
    lut = ((r / 255.0) ** gamma) * 255.0
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    
    img_proc = _aplicar_transformacion(img, lut, bgr=bgr)
    return img_proc, lut


def estiramiento_min_max(img, bgr=True):
    """
    Estiramiento lineal usando el mínimo y máximo observado.
    """
    if bgr:
        lo, hi = float(img.min()), float(img.max())
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        lo, hi = float(y.min()), float(y.max())

    r = np.arange(256, dtype=np.float32)
    if hi > lo:
        lut = (r - lo) * (255.0 / (hi - lo))
    else:
        lut = r.copy()
    lut = np.clip(lut, 0, 255).astype(np.uint8)

    img_proc = _aplicar_transformacion(img, lut, bgr=bgr)
    return img_proc, lut


def estiramiento_lo_hi(img, pct_lo=5, pct_hi=95, bgr=True):
    """
    Estiramiento lineal recortando en percentiles [pct_lo, pct_hi].
    """
    if bgr:
        lo = np.percentile(img, pct_lo)
        hi = np.percentile(img, pct_hi)
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        lo = np.percentile(y, pct_lo)
        hi = np.percentile(y, pct_hi)

    r = np.arange(256, dtype=np.float32)
    if hi > lo:
        lut = (r - lo) * (255.0 / (hi - lo))
    else:
        lut = r.copy()
    lut = np.clip(lut, 0, 255).astype(np.uint8)

    img_proc = _aplicar_transformacion(img, lut, bgr=bgr)
    return img_proc, lut


def ecualizacion_histograma(img, bgr=True):
    """
    Ecualización manual de histograma mediante la CDF acumulada.
    """
    def _calcular_lut_ecualizacion(canal):
        hist = cv2.calcHist([canal], [0], None, [256], [0, 256]).flatten()
        cdf = hist.cumsum()
        cdf_min = cdf[cdf > 0].min() if (cdf > 0).any() else 0
        total_pixeles = canal.shape[0] * canal.shape[1]
        
        if total_pixeles - cdf_min > 0:
            lut = np.round(((cdf - cdf_min) / (total_pixeles - cdf_min)) * 255.0)
        else:
            lut = np.arange(256)
        return np.clip(lut, 0, 255).astype(np.uint8)

    if bgr:
        # Se calcula la CDF sobre el conjunto de los 3 canales
        lut = _calcular_lut_ecualizacion(img)
        img_proc = cv2.LUT(img, lut)
        return img_proc, lut
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        lut = _calcular_lut_ecualizacion(y)
        y_eq = cv2.LUT(y, lut)
        img_proc = cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2BGR)
        return img_proc, lut


def ecualizacion_clahe(img, bgr=True):
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Nota: Retorna None como LUT ya que opera localmente por bloques.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if bgr:
        b, g, r = cv2.split(img)
        b_c = clahe.apply(b)
        g_c = clahe.apply(g)
        r_c = clahe.apply(r)
        img_proc = cv2.merge([b_c, g_c, r_c])
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_c = clahe.apply(y)
        img_proc = cv2.cvtColor(cv2.merge([y_c, cr, cb]), cv2.COLOR_YCrCb2BGR)
        
    return img_proc, None
