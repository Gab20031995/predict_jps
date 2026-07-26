import os
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.security.api_key import APIKeyHeader
import pandas as pd

# Definición de API Key de seguridad
API_KEY_NAME = "X-API-Key"
API_KEY_SECRET = os.getenv("API_KEY_SECRET", "mi_clave_secreta_jps_2026")

api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


async def validar_api_key(api_key: str = Security(api_key_header)):
    if api_key == API_KEY_SECRET:
        return api_key
    raise HTTPException(
        status_code=403, detail="Acceso no autorizado: API Key inválida"
    )


app = FastAPI(
    title="API Predictiva - Nuevos Tiempos JPS",
    description="Servicio REST para consultar probabilidades y estado del modelo",
    version="2.0.0",
)


@app.get("/", tags=["Estado"])
def home():
    return {
        "status": "online",
        "mensaje": "API Predictiva Nuevos Tiempos JPS operando correctamente",
    }


@app.get(
    "/api/predicciones",
    tags=["Predicciones"],
    dependencies=[Depends(validar_api_key)],
)
def obtener_predicciones():
    """Devuelve las últimas predicciones calculadas en formato JSON."""
    ruta_json = os.path.join("data", "predicciones_actuales.json")
    if os.path.exists(ruta_json):
        return FileResponse(ruta_json, media_type="application/json")
    raise HTTPException(
        status_code=404, detail="Archivo de predicciones no encontrado."
    )


@app.get("/reporte", tags=["Visualización"], response_class=HTMLResponse)
def ver_reporte_html():
    """Muestra el reporte HTML interactivo directamente en el navegador."""
    ruta_html = os.path.join("reports", "reporte.html")
    if os.path.exists(ruta_html):
        with open(ruta_html, "r", encoding="utf-8") as f:
            content = f.read()
        return HTMLResponse(content=content)
    return "<h1>El reporte aún no ha sido generado. Debe ejecutarse el pipeline.</h1>"