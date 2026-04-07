"""
Probador Virtual - Backend API
================================
Punto de entrada principal de la API REST.
Expone el endpoint /api/tryon que recibe la foto del usuario
y la imagen de la prenda, y devuelve el resultado renderizado.

Cómo correr en desarrollo:
    uvicorn main:app --reload --port 8000

Cómo correr en producción:
    uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
    (workers=1 porque el modelo ocupa mucha RAM/VRAM)
"""

import io
import base64
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from pipeline import VirtualTryOnPipeline
from preprocessing import preprocess_person_image, preprocess_garment_image

# ─── Configuración de logging ───────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
)
logger = logging.getLogger("tryon_api")

# ─── Ciclo de vida de la app ─────────────────────────────────────────────────
# El pipeline se inicializa UNA vez al arrancar, no en cada request.
pipeline: VirtualTryOnPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("Inicializando pipeline de Virtual Try-On...")
    pipeline = VirtualTryOnPipeline()
    logger.info("Pipeline listo.")
    yield
    logger.info("Cerrando servidor.")


# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Probador Virtual API",
    description="API para prueba virtual de ropa usando modelos de difusión.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: permite que el frontend (en otro puerto) llame a la API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # En producción: especificar el dominio exacto
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "ok", "mensaje": "Probador Virtual API funcionando correctamente."}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "pipeline_listo": pipeline is not None,
        "modo": pipeline.mode if pipeline else "no iniciado",
    }


@app.post("/api/tryon")
async def try_on(
    person_image: UploadFile = File(..., description="Foto de la persona (JPG/PNG)"),
    garment_image: UploadFile = File(..., description="Imagen de la prenda sobre fondo blanco"),
    category: str = Form(
        default="upper_body",
        description="Categoría de ropa: upper_body | lower_body | dresses",
    ),
    denoise_steps: int = Form(
        default=30,
        description="Pasos de difusión. Más pasos = mejor calidad pero más lento (20-50).",
        ge=10,
        le=50,
    ),
    seed: int = Form(
        default=42,
        description="Semilla aleatoria. Usar siempre el mismo valor para resultados reproducibles.",
    ),
):
    """
    Endpoint principal del probador virtual.

    Recibe:
    - Foto de la persona (cuerpo completo, fondo simple).
    - Imagen de la prenda (fondo blanco, recortada).
    - Categoría (parte del cuerpo).

    Devuelve:
    - JSON con la imagen resultado en base64 (data:image/png;base64,...).
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline no inicializado.")

    # ── Validar tipo de archivo ──────────────────────────────────────────────
    ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
    if person_image.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Tipo de archivo no soportado: {person_image.content_type}. Usar JPG o PNG.",
        )

    if category not in {"upper_body", "lower_body", "dresses"}:
        raise HTTPException(
            status_code=400,
            detail="Categoría inválida. Opciones: upper_body, lower_body, dresses.",
        )

    # ── Cargar imágenes ──────────────────────────────────────────────────────
    try:
        person_bytes = await person_image.read()
        garment_bytes = await garment_image.read()

        person_img = Image.open(io.BytesIO(person_bytes)).convert("RGB")
        garment_img = Image.open(io.BytesIO(garment_bytes)).convert("RGB")
    except Exception as e:
        logger.error(f"Error al leer imágenes: {e}")
        raise HTTPException(status_code=400, detail=f"No se pudo leer la imagen: {e}")

    logger.info(
        f"Request recibido | persona: {person_img.size} | prenda: {garment_img.size} | categoría: {category}"
    )

    # ── Preprocesar ──────────────────────────────────────────────────────────
    try:
        person_processed = preprocess_person_image(person_img)
        garment_processed = preprocess_garment_image(garment_img)
    except Exception as e:
        logger.error(f"Error en preprocesamiento: {e}")
        raise HTTPException(status_code=500, detail=f"Error en preprocesamiento: {e}")

    # ── Correr el modelo ─────────────────────────────────────────────────────
    try:
        result_img = pipeline.run(
            person_img=person_processed,
            garment_img=garment_processed,
            category=category,
            denoise_steps=denoise_steps,
            seed=seed,
        )
    except Exception as e:
        logger.error(f"Error en el modelo Try-On: {e}")
        raise HTTPException(status_code=500, detail=f"Error en el modelo: {e}")

    # ── Convertir resultado a base64 ─────────────────────────────────────────
    buffer = io.BytesIO()
    result_img.save(buffer, format="PNG")
    img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    logger.info("Try-On completado exitosamente.")

    return JSONResponse(content={
        "success": True,
        "result": f"data:image/png;base64,{img_b64}",
        "metadata": {
            "categoria": category,
            "denoise_steps": denoise_steps,
            "seed": seed,
            "modo_modelo": pipeline.mode,
        },
    })
