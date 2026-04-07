"""
Pipeline de Virtual Try-On
============================
Este módulo integra el modelo IDM-VTON para generar imágenes
fotorrealistas de ropa sobre una persona.

Por qué IDM-VTON y no un filtro simple:
- Usa un modelo de difusión (similar a Stable Diffusion) entrenado
  específicamente en pares persona/prenda.
- Aprende a deformar la tela respetando la pose, pliegues y sombras.
- El resultado parece una foto real y no una superposición.

Modos disponibles:
- "huggingface"  → Gratis, usa la API de HuggingFace Spaces (lento ~60s)
- "replicate"    → De pago (~$0.05/imagen), mucho más rápido (~15s)

Referencia del modelo:
  IDM-VTON: https://huggingface.co/yisol/IDM-VTON
  Paper: "Improving Diffusion Models for Authentic Virtual Try-on" (2024)
"""

import os
import io
import tempfile
import logging
from typing import Literal

from PIL import Image
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("tryon_pipeline")

TryOnMode = Literal["huggingface", "replicate"]


class VirtualTryOnPipeline:
    """
    Pipeline principal del probador virtual.

    Uso:
        pipeline = VirtualTryOnPipeline(mode="huggingface")
        result = pipeline.run(person_img, garment_img, category="upper_body")
    """

    def __init__(self, mode: TryOnMode | None = None):
        """
        Args:
            mode: Modo de inferencia. Si no se especifica, lee de la variable
                  de entorno TRYON_MODE (default: "huggingface").
        """
        self.mode: TryOnMode = mode or os.getenv("TRYON_MODE", "huggingface")
        self._client = None
        self._init_client()

    def _init_client(self):
        """Inicializa el cliente según el modo seleccionado."""
        if self.mode == "huggingface":
            self._init_huggingface()
        elif self.mode == "replicate":
            self._init_replicate()
        else:
            raise ValueError(f"Modo desconocido: {self.mode}. Opciones: huggingface, replicate")

    def _init_huggingface(self):
        """
        Conecta al Space de IDM-VTON en HuggingFace.
        El Space es público y gratuito pero puede ser lento (~60s por imagen).
        Requiere: pip install gradio_client
        Para más cuota de GPU: registrate en https://huggingface.co/join
        Luego genera un token en https://huggingface.co/settings/tokens
        y agrega HF_TOKEN al .env
        """
        try:
            from gradio_client import Client
            
            hf_token = os.getenv("HF_TOKEN")
            
            logger.info("Conectando al Space IDM-VTON en HuggingFace...")
            if hf_token:
                logger.info("Usando autenticación HuggingFace (mayor cuota de GPU).")
                self._client = Client("yisol/IDM-VTON", hf_token=hf_token)
            else:
                logger.warning("HF_TOKEN no encontrado. Usando conexión sin autenticar (cuota limitada).")
                logger.warning("Para más cuota: registrate en https://huggingface.co/join")
                self._client = Client("yisol/IDM-VTON")
            
            logger.info("Conexión establecida con HuggingFace Space.")
        except Exception as e:
            logger.error(f"No se pudo conectar al Space de HuggingFace: {e}")
            raise

    def _init_replicate(self):
        """
        Configura el cliente de Replicate.
        Requiere REPLICATE_API_TOKEN en el .env
        Requiere: pip install replicate
        """
        import replicate
        token = os.getenv("REPLICATE_API_TOKEN")
        if not token:
            raise EnvironmentError(
                "REPLICATE_API_TOKEN no encontrado. "
                "Obtené tu token en https://replicate.com y agregalo al .env"
            )
        self._replicate = replicate
        logger.info("Cliente de Replicate configurado.")

    # ─── Método principal ─────────────────────────────────────────────────────

    def run(
        self,
        person_img: Image.Image,
        garment_img: Image.Image,
        category: str = "upper_body",
        denoise_steps: int = 30,
        seed: int = 42,
    ) -> Image.Image:
        """
        Ejecuta el pipeline de virtual try-on.

        Args:
            person_img:     Imagen PIL de la persona (ya preprocesada).
            garment_img:    Imagen PIL de la prenda (ya preprocesada).
            category:       upper_body | lower_body | dresses
            denoise_steps:  Pasos de difusión (más = mejor calidad, más lento).
            seed:           Semilla para reproducibilidad.

        Returns:
            Imagen PIL con el resultado del try-on.
        """
        logger.info(f"Iniciando try-on | modo={self.mode} | steps={denoise_steps} | seed={seed}")

        if self.mode == "huggingface":
            return self._run_huggingface(person_img, garment_img, category, denoise_steps, seed)
        elif self.mode == "replicate":
            return self._run_replicate(person_img, garment_img, category, denoise_steps, seed)

    # ─── Implementación HuggingFace ───────────────────────────────────────────

    def _run_huggingface(
        self,
        person_img: Image.Image,
        garment_img: Image.Image,
        category: str,
        denoise_steps: int,
        seed: int,
    ) -> Image.Image:
        """
        Llama al Space IDM-VTON en HuggingFace usando gradio_client.

        El Space acepta:
        - 'dict': dict con la imagen de la persona (formato ImageEditor de Gradio).
        - 'garm_img': imagen de la prenda.
        - 'is_checked': True para que el modelo genere la máscara automáticamente.
        """
        from gradio_client import handle_file

        # Guardar imágenes en archivos temporales (gradio_client los necesita como paths)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_person:
            person_img.save(tmp_person.name)
            person_path = tmp_person.name

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_garment:
            garment_img.save(tmp_garment.name)
            garment_path = tmp_garment.name

        try:
            result = self._client.predict(
                # 'dict' es el ImageEditor de Gradio: la imagen de la persona
                # más una máscara opcional. Con is_checked=True el modelo
                # genera la máscara automáticamente (auto-masking).
                dict={
                    "background": handle_file(person_path),
                    "layers": [],
                    "composite": None,
                },
                garm_img=handle_file(garment_path),
                garment_des="",          # Descripción textual opcional de la prenda
                is_checked=True,         # Auto-masking activado
                is_checked_crop=False,   # No recortar la imagen
                denoise_steps=denoise_steps,
                seed=seed,
                api_name="/tryon",
            )

            # El resultado es una tupla: (path_imagen_resultado, path_imagen_masked)
            result_path = result[0]
            result_img = Image.open(result_path).convert("RGB")
            logger.info(f"Try-on HuggingFace exitoso. Resultado: {result_img.size}")
            return result_img

        finally:
            # Limpiar archivos temporales
            os.unlink(person_path)
            os.unlink(garment_path)

    # ─── Implementación Replicate ─────────────────────────────────────────────

    def _run_replicate(
        self,
        person_img: Image.Image,
        garment_img: Image.Image,
        category: str,
        denoise_steps: int,
        seed: int,
    ) -> Image.Image:
        """
        Llama al modelo IDM-VTON en Replicate.
        Mucho más rápido que HuggingFace pero requiere pago.
        Precio aproximado: $0.05 por imagen.

        Alternativa: también podés usar OOTDiffusion en Replicate:
          levihsu/ootdiffusion
        """
        import httpx

        # Convertir imágenes a base64 para enviar a Replicate
        person_b64 = self._pil_to_data_uri(person_img)
        garment_b64 = self._pil_to_data_uri(garment_img)

        logger.info("Enviando request a Replicate (IDM-VTON)...")

        output = self._replicate.run(
            "yisol/idm-vton:906425dbca90663ff5427624839572cc56ea7d380343d13e2a4c4b09d3f0c30f",
            input={
                "human_img": person_b64,
                "garm_img": garment_b64,
                "garment_des": "",
                "category": category,
                "is_checked": True,
                "is_checked_crop": False,
                "denoise_steps": denoise_steps,
                "seed": seed,
            },
        )

        # Replicate devuelve una URL a la imagen resultado
        # Descargamos la imagen
        response = httpx.get(str(output[0]))
        result_img = Image.open(io.BytesIO(response.content)).convert("RGB")
        logger.info(f"Try-on Replicate exitoso. Resultado: {result_img.size}")
        return result_img

    # ─── Utilidades ───────────────────────────────────────────────────────────

    @staticmethod
    def _pil_to_data_uri(img: Image.Image) -> str:
        """Convierte una imagen PIL a un data URI en base64 (para APIs REST)."""
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        b64 = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
