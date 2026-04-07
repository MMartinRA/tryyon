"""
Preprocesamiento de imágenes
==============================
Antes de enviar las imágenes al modelo IDM-VTON, necesitamos:

1. Normalizar el tamaño (el modelo espera 768x1024 px)
2. Detectar la pose corporal (MediaPipe)
3. Eliminar el fondo de la prenda (rembg → U2Net)

Por qué es necesario el preprocesamiento:
- El modelo está entrenado con imágenes de tamaño fijo.
- La detección de pose ayuda al modelo a ubicar exactamente
  dónde "pegar" la ropa respetando la postura.
- La máscara de prenda limpia (sin fondo) mejora mucho la calidad
  del resultado final.
"""

import logging
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger("tryon_preprocessing")

# Tamaño objetivo para el modelo IDM-VTON
TARGET_WIDTH = 768
TARGET_HEIGHT = 1024


# ─── Procesamiento de la foto de la persona ───────────────────────────────────

def preprocess_person_image(img: Image.Image) -> Image.Image:
    """
    Preprocesa la foto de la persona para el modelo.

    Pasos:
        1. Corrección de orientación EXIF (las fotos de celular vienen rotadas).
        2. Resize con letterboxing para no distorsionar proporciones.
        3. Normalizar a RGB puro.

    Args:
        img: Imagen PIL de la persona.

    Returns:
        Imagen PIL procesada de 768x1024 px.
    """
    logger.info(f"Preprocesando imagen persona: {img.size}")

    # Paso 1: Corregir orientación EXIF (frecuente en fotos de celular)
    img = ImageOps.exif_transpose(img)

    # Paso 2: Convertir a RGB (elimina canal alpha si existe)
    img = img.convert("RGB")

    # Paso 3: Redimensionar con letterboxing (padding en lugar de distorsión)
    img = _resize_with_padding(img, TARGET_WIDTH, TARGET_HEIGHT, fill_color=(255, 255, 255))

    logger.info(f"Imagen persona lista: {img.size}")
    return img


def extract_pose_keypoints(img: Image.Image) -> dict | None:
    """
    Extrae los keypoints de pose corporal usando MediaPipe Holistic.

    Los keypoints describen la posición de articulaciones (hombros, caderas,
    rodillas, codos, etc.). Esta información se puede pasar al modelo para
    un try-on más preciso.

    Args:
        img: Imagen PIL de la persona.

    Returns:
        Diccionario con coordenadas de los landmarks, o None si no se detectó.
    """
    try:
        import mediapipe as mp
        mp_holistic = mp.solutions.holistic

        img_np = np.array(img)

        with mp_holistic.Holistic(
            static_image_mode=True,
            model_complexity=2,
            min_detection_confidence=0.5,
        ) as holistic:
            results = holistic.process(img_np)

        if results.pose_landmarks is None:
            logger.warning("No se detectó pose en la imagen.")
            return None

        landmarks = results.pose_landmarks.landmark
        h, w = img_np.shape[:2]

        # Extraer los keypoints principales (COCO 17 format)
        # Índices MediaPipe relevantes para try-on:
        KEYPOINTS = {
            "nose": 0,
            "left_shoulder": 11, "right_shoulder": 12,
            "left_elbow": 13,    "right_elbow": 14,
            "left_wrist": 15,    "right_wrist": 16,
            "left_hip": 23,      "right_hip": 24,
            "left_knee": 25,     "right_knee": 26,
            "left_ankle": 27,    "right_ankle": 28,
        }

        pose_data = {}
        for name, idx in KEYPOINTS.items():
            lm = landmarks[idx]
            pose_data[name] = {
                "x": int(lm.x * w),
                "y": int(lm.y * h),
                "visibility": round(lm.visibility, 3),
            }

        logger.info(f"Pose extraída: {len(pose_data)} keypoints.")
        return pose_data

    except ImportError:
        logger.warning("MediaPipe no instalado. Omitiendo extracción de pose.")
        return None
    except Exception as e:
        logger.error(f"Error en extracción de pose: {e}")
        return None


# ─── Procesamiento de la prenda ───────────────────────────────────────────────

def preprocess_garment_image(img: Image.Image) -> Image.Image:
    """
    Preprocesa la imagen de la prenda.

    Pasos:
        1. Eliminar el fondo usando rembg (modelo U2Net).
        2. Reemplazar transparencia con fondo blanco.
        3. Redimensionar a 768x1024 con letterboxing.

    ¿Por qué importa el fondo blanco?
    El modelo IDM-VTON fue entrenado con prendas sobre fondo blanco.
    Eliminar el fondo original y usar blanco puro mejora notablemente
    la calidad del resultado.

    Args:
        img: Imagen PIL de la prenda.

    Returns:
        Imagen PIL procesada de 768x1024 px con fondo blanco.
    """
    logger.info(f"Preprocesando imagen prenda: {img.size}")

    # Paso 1: Eliminar fondo con rembg (U2Net)
    img = _remove_background(img)

    # Paso 2: Reemplazar transparencia con fondo blanco
    img = _replace_transparency_with_white(img)

    # Paso 3: Redimensionar
    img = _resize_with_padding(img, TARGET_WIDTH, TARGET_HEIGHT, fill_color=(255, 255, 255))

    logger.info(f"Imagen prenda lista: {img.size}")
    return img


def _remove_background(img: Image.Image) -> Image.Image:
    """
    Elimina el fondo de la imagen usando rembg (U2Net).
    Si rembg no está disponible, devuelve la imagen original.
    """
    try:
        from rembg import remove
        logger.info("Eliminando fondo de prenda con rembg (U2Net)...")
        result = remove(img)
        logger.info("Fondo eliminado correctamente.")
        return result
    except ImportError:
        logger.warning("rembg no instalado. Omitiendo eliminación de fondo.")
        return img.convert("RGBA")
    except Exception as e:
        logger.error(f"Error en rembg: {e}")
        return img.convert("RGBA")


def _replace_transparency_with_white(img: Image.Image) -> Image.Image:
    """
    Compone la imagen sobre un fondo blanco puro.
    Convierte RGBA → RGB manteniendo el contenido visible.
    """
    img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    composed = Image.alpha_composite(background, img)
    return composed.convert("RGB")


# ─── Utilidades comunes ───────────────────────────────────────────────────────

def _resize_with_padding(
    img: Image.Image,
    target_w: int,
    target_h: int,
    fill_color: tuple = (255, 255, 255),
) -> Image.Image:
    """
    Redimensiona una imagen al tamaño objetivo sin distorsionar proporciones.
    Agrega padding (letterboxing) del color indicado si es necesario.

    A diferencia de un resize simple, este método no "estira" la imagen,
    lo cual es crítico para que el modelo calcule correctamente las proporciones
    del cuerpo y la ropa.

    Args:
        img:          Imagen PIL de entrada.
        target_w:     Ancho objetivo en píxeles.
        target_h:     Alto objetivo en píxeles.
        fill_color:   Color de relleno para el padding (RGB).

    Returns:
        Imagen PIL redimensionada con padding.
    """
    img.thumbnail((target_w, target_h), Image.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), fill_color)
    offset_x = (target_w - img.width) // 2
    offset_y = (target_h - img.height) // 2
    canvas.paste(img, (offset_x, offset_y))
    return canvas
