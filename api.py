"""
api.py
------
API REST para consultar:

- Estado general del servicio.
- Últimas predicciones generadas.
- Predicción de un momento específico.
- Métricas de los modelos.
- Reporte HTML.
- Estado de los artefactos del pipeline.

La API utiliza una clave enviada mediante el encabezado:

    X-API-Key

La clave debe configurarse en la variable de entorno:

    API_KEY_SECRET
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Security,
    status,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
)
from fastapi.security.api_key import APIKeyHeader

import config


logger = logging.getLogger("nt.api")


API_KEY_NAME = "X-API-Key"

api_key_header = APIKeyHeader(
    name=API_KEY_NAME,
    auto_error=False,
)


def _obtener_api_key_configurada() -> str:
    """
    Obtiene la API Key desde la variable de entorno.

    No utiliza una clave predeterminada dentro del código para evitar
    desplegar el servicio con una credencial pública o predecible.
    """

    api_key = os.getenv("API_KEY_SECRET")

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "La variable de entorno API_KEY_SECRET "
                "no está configurada en el servidor."
            ),
        )

    return api_key


async def validar_api_key(
    api_key: str | None = Security(
        api_key_header
    ),
) -> str:
    """
    Valida la clave recibida mediante el encabezado X-API-Key.

    Se utiliza secrets.compare_digest para realizar una comparación
    segura de las credenciales.
    """

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "API Key requerida. Debes enviarla mediante "
                f"el encabezado {API_KEY_NAME}."
            ),
            headers={
                "WWW-Authenticate": "APIKey",
            },
        )

    api_key_configurada = (
        _obtener_api_key_configurada()
    )

    if not secrets.compare_digest(
        api_key,
        api_key_configurada,
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Acceso no autorizado: API Key inválida.",
        )

    return api_key


def _leer_json(
    ruta: Path,
) -> dict[str, Any]:
    """
    Lee y valida un archivo JSON.

    Lanza errores HTTP controlados si el archivo no existe o contiene
    JSON inválido.
    """

    if not ruta.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"El archivo requerido no existe: {ruta.name}"
            ),
        )

    try:
        with open(
            ruta,
            mode="r",
            encoding="utf-8",
        ) as archivo:
            contenido = json.load(archivo)
    except json.JSONDecodeError as error:
        logger.exception(
            "JSON inválido en %s.",
            ruta,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"El archivo {ruta.name} contiene JSON inválido."
            ),
        ) from error
    except OSError as error:
        logger.exception(
            "No fue posible leer %s.",
            ruta,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"No fue posible leer el archivo {ruta.name}."
            ),
        ) from error

    if not isinstance(contenido, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"El contenido de {ruta.name} no tiene "
                "la estructura esperada."
            ),
        )

    return contenido


def _fecha_modificacion(
    ruta: Path,
) -> str | None:
    """
    Devuelve la fecha de modificación de un archivo en formato ISO.
    """

    if not ruta.exists():
        return None

    try:
        timestamp = ruta.stat().st_mtime

        return datetime.fromtimestamp(
            timestamp
        ).isoformat(timespec="seconds")
    except OSError:
        return None


def _estado_archivo(
    ruta: Path,
) -> dict[str, Any]:
    """
    Obtiene el estado básico de un artefacto del pipeline.
    """

    existe = ruta.exists()

    resultado = {
        "nombre": ruta.name,
        "ruta": str(ruta),
        "existe": existe,
        "ultima_modificacion": (
            _fecha_modificacion(ruta)
        ),
        "tamano_bytes": None,
    }

    if existe:
        try:
            resultado["tamano_bytes"] = int(
                ruta.stat().st_size
            )
        except OSError:
            resultado["tamano_bytes"] = None

    return resultado


app = FastAPI(
    title="API Predictiva Nuevos Tiempos JPS",
    description=(
        "Servicio REST para consultar rankings predictivos, "
        "métricas, estado del pipeline y reporte HTML."
    ),
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.exception_handler(Exception)
async def manejar_error_no_controlado(
    request,
    error: Exception,
):
    """
    Evita devolver detalles internos del servidor al cliente.
    """

    logger.exception(
        "Error no controlado en %s: %s",
        request.url.path,
        error,
    )

    return JSONResponse(
        status_code=(
            status.HTTP_500_INTERNAL_SERVER_ERROR
        ),
        content={
            "detail": (
                "Ocurrió un error interno en el servidor."
            )
        },
    )


@app.get(
    "/",
    tags=["Estado"],
)
def home() -> dict[str, Any]:
    """
    Endpoint público para comprobar que la API está activa.
    """

    return {
        "status": "online",
        "servicio": (
            "API Predictiva Nuevos Tiempos JPS"
        ),
        "version": app.version,
        "arquitectura_modelo": (
            "ranking_binario_por_candidatos"
        ),
        "cantidad_numeros": int(
            config.NUM_CLASES
        ),
        "momentos": [
            {
                "codigo": momento,
                "nombre": config.MOMENTO_LABEL.get(
                    momento,
                    momento,
                ),
            }
            for momento in config.MOMENTOS
        ],
    }


@app.get(
    "/health",
    tags=["Estado"],
)
def health() -> dict[str, Any]:
    """
    Devuelve el estado de los principales artefactos del pipeline.

    Este endpoint no expone predicciones ni información sensible.
    """

    predicciones_disponibles = (
        config.PREDICTIONS_JSON.exists()
    )

    reporte_disponible = (
        config.REPORT_HTML.exists()
    )

    modelos_disponibles = {}

    for momento in config.MOMENTOS:
        ruta_modelo = (
            config.MODELS_DIR
            / f"modelo_{momento}.joblib"
        )

        modelos_disponibles[momento] = (
            ruta_modelo.exists()
        )

    sistema_listo = bool(
        predicciones_disponibles
        and reporte_disponible
        and all(modelos_disponibles.values())
    )

    return {
        "status": (
            "ready"
            if sistema_listo
            else "degraded"
        ),
        "predicciones_disponibles": (
            predicciones_disponibles
        ),
        "reporte_disponible": (
            reporte_disponible
        ),
        "modelos_disponibles": (
            modelos_disponibles
        ),
    }


@app.get(
    "/api/predicciones",
    tags=["Predicciones"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def obtener_predicciones() -> dict[str, Any]:
    """
    Devuelve las últimas predicciones de todos los momentos.
    """

    predicciones = _leer_json(
        config.PREDICTIONS_JSON
    )

    return {
        "status": "ok",
        "ultima_modificacion": _fecha_modificacion(
            config.PREDICTIONS_JSON
        ),
        "cantidad_momentos": len(predicciones),
        "predicciones": predicciones,
    }


@app.get(
    "/api/predicciones/{momento}",
    tags=["Predicciones"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def obtener_prediccion_momento(
    momento: str,
) -> dict[str, Any]:
    """
    Devuelve la última predicción de un momento específico.
    """

    if momento not in config.MOMENTOS:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail={
                "mensaje": (
                    "El momento solicitado no es válido."
                ),
                "momento_recibido": momento,
                "momentos_validos": list(
                    config.MOMENTOS
                ),
            },
        )

    predicciones = _leer_json(
        config.PREDICTIONS_JSON
    )

    if momento not in predicciones:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "Todavía no existe una predicción "
                f"para el momento '{momento}'."
            ),
        )

    return {
        "status": "ok",
        "momento": momento,
        "prediccion": predicciones[momento],
    }


@app.get(
    "/api/metricas",
    tags=["Modelos"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def obtener_metricas_modelos() -> dict[str, Any]:
    """
    Devuelve las métricas disponibles de todos los modelos.
    """

    metricas = {}

    for momento in config.MOMENTOS:
        ruta_metricas = (
            config.MODELS_DIR
            / f"metricas_{momento}.json"
        )

        if not ruta_metricas.exists():
            metricas[momento] = {
                "disponible": False,
                "detalle": (
                    "No existe un archivo de métricas."
                ),
            }
            continue

        try:
            contenido = _leer_json(
                ruta_metricas
            )

            metricas[momento] = {
                "disponible": True,
                "ultima_modificacion": (
                    _fecha_modificacion(
                        ruta_metricas
                    )
                ),
                "metricas": contenido,
            }
        except HTTPException as error:
            metricas[momento] = {
                "disponible": False,
                "detalle": error.detail,
            }

    return {
        "status": "ok",
        "modelos": metricas,
    }


@app.get(
    "/api/metricas/{momento}",
    tags=["Modelos"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def obtener_metricas_momento(
    momento: str,
) -> dict[str, Any]:
    """
    Devuelve las métricas del modelo de un momento específico.
    """

    if momento not in config.MOMENTOS:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail={
                "mensaje": (
                    "El momento solicitado no es válido."
                ),
                "momentos_validos": list(
                    config.MOMENTOS
                ),
            },
        )

    ruta_metricas = (
        config.MODELS_DIR
        / f"metricas_{momento}.json"
    )

    metricas = _leer_json(
        ruta_metricas
    )

    return {
        "status": "ok",
        "momento": momento,
        "ultima_modificacion": _fecha_modificacion(
            ruta_metricas
        ),
        "metricas": metricas,
    }


@app.get(
    "/api/validacion",
    tags=["Validación"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def obtener_validacion() -> dict[str, Any]:
    """
    Devuelve los resultados disponibles del test de permutación.

    El archivo walk-forward permanece disponible en un endpoint CSV
    separado.
    """

    ruta_permutacion = (
        config.DATA_DIR
        / "validacion_permutacion.json"
    )

    resultados = _leer_json(
        ruta_permutacion
    )

    return {
        "status": "ok",
        "ultima_modificacion": _fecha_modificacion(
            ruta_permutacion
        ),
        "permutacion": resultados,
    }


@app.get(
    "/api/validacion/walk-forward",
    tags=["Validación"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def descargar_walk_forward():
    """
    Descarga los resultados de walk-forward en formato CSV.
    """

    ruta = (
        config.DATA_DIR
        / "validacion_walk_forward.csv"
    )

    if not ruta.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "El archivo de validación walk-forward "
                "todavía no ha sido generado."
            ),
        )

    return FileResponse(
        path=str(ruta),
        media_type="text/csv",
        filename=ruta.name,
    )


@app.get(
    "/api/estado-artefactos",
    tags=["Estado"],
    dependencies=[
        Depends(validar_api_key),
    ],
)
def obtener_estado_artefactos() -> dict[str, Any]:
    """
    Devuelve el estado de los principales archivos generados.
    """

    artefactos = {
        "historico": _estado_archivo(
            config.PARQUET_PATH
        ),
        "predicciones_json": _estado_archivo(
            config.PREDICTIONS_JSON
        ),
        "predicciones_csv": _estado_archivo(
            config.PREDICTIONS_CSV
        ),
        "historial_predicciones": _estado_archivo(
            config.HISTORIAL_PREDICCIONES_CSV
        ),
        "reporte_html": _estado_archivo(
            config.REPORT_HTML
        ),
        "log_pipeline": _estado_archivo(
            config.LOG_FILE
        ),
    }

    modelos = {}

    for momento in config.MOMENTOS:
        modelos[momento] = {
            "modelo": _estado_archivo(
                config.MODELS_DIR
                / f"modelo_{momento}.joblib"
            ),
            "metricas": _estado_archivo(
                config.MODELS_DIR
                / f"metricas_{momento}.json"
            ),
        }

    return {
        "status": "ok",
        "artefactos": artefactos,
        "modelos": modelos,
    }


@app.get(
    "/reporte",
    tags=["Visualización"],
    response_class=HTMLResponse,
    dependencies=[
        Depends(validar_api_key),
    ],
)
def ver_reporte_html():
    """
    Muestra el reporte HTML generado por el pipeline.

    El reporte está protegido porque contiene resultados y métricas
    del sistema.
    """

    ruta_html = config.REPORT_HTML

    if not ruta_html.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "El reporte todavía no ha sido generado. "
                "Ejecuta primero pipeline.py."
            ),
        )

    try:
        contenido = ruta_html.read_text(
            encoding="utf-8"
        )
    except OSError as error:
        logger.exception(
            "No se pudo abrir el reporte HTML."
        )

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "No fue posible leer el reporte HTML."
  ),
        ) from error

    return HTMLResponse(
        content=contenido,
        status_code=status.HTTP_200_OK,
    )