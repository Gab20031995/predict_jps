"""
data_fetcher.py
----------------
Descarga histórica inicial (bootstrap) e incremental (solo sorteos nuevos)
de la API de Nuevos Tiempos (JPS Costa Rica).

A diferencia de p1.py (que siempre recorre todo el histórico), este módulo:
  1. Si no existe el parquet local, hace la descarga completa (como p1.py).
  2. Si ya existe, solo pide desde la última fecha guardada hasta hoy,
     y agrega (append) los sorteos nuevos sin duplicar.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

import pandas as pd
import requests

import config

logger = logging.getLogger("nt.data_fetcher")


def _descargar_rango(f_inicio: datetime, f_fin: datetime) -> list[dict]:
    """Consulta /historical para un rango de fechas y aplana la respuesta."""
    params = {
        "fechaInicio": f"{f_inicio.strftime('%Y-%m-%d')}T00:00:00",
        "fechaFin": f"{f_fin.strftime('%Y-%m-%d')}T23:59:59",
    }
    try:
        response = requests.get(
            config.URL_HISTORICAL, params=params, headers=config.HEADERS, timeout=20
        )
        if response.status_code != 200:
            logger.warning("API respondió %s para rango %s-%s", response.status_code, f_inicio, f_fin)
            return []
        data = response.json()
        if not isinstance(data, list):
            return []

        registros = []
        for dia_item in data:
            for momento in config.MOMENTOS:
                sorteo = dia_item.get(momento)
                if sorteo and isinstance(sorteo, dict) and sorteo.get("numero") is not None:
                    registros.append(
                        {
                            "fecha_sorteo": sorteo.get("fecha"),
                            "momento": momento,
                            "numero_sorteo": sorteo.get("numeroSorteo"),
                            "numero_ganador": sorteo.get("numero"),
                            "megan_numero": sorteo.get("meganNumero"),
                            "color_bolita": sorteo.get("colorBolita"),
                            "descripcion_bolita": sorteo.get("descripcionBolita"),
                        }
                    )
        return registros
    except Exception as exc:  # noqa: BLE001
        logger.warning("Error consultando %s-%s: %s", f_inicio, f_fin, exc)
        return []


def _descargar_por_bloques(f_inicio: datetime, f_fin: datetime, pausa: float = 0.1) -> list[dict]:
    """Recorre [f_inicio, f_fin] en bloques de 7 días (límite práctico de la API)."""
    registros = []
    cursor = f_inicio
    while cursor <= f_fin:
        bloque_fin = min(cursor + timedelta(days=6), f_fin)
        registros.extend(_descargar_rango(cursor, bloque_fin))
        cursor = bloque_fin + timedelta(days=1)
        time.sleep(pausa)
    return registros


def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
    df = (
        df.drop_duplicates(subset=["numero_sorteo"])
        .sort_values(by="fecha_sorteo")
        .reset_index(drop=True)
    )
    return df


def cargar_historico_local() -> pd.DataFrame:
    if config.PARQUET_PATH.exists():
        return pd.read_parquet(config.PARQUET_PATH)
    return pd.DataFrame()


def guardar_historico_local(df: pd.DataFrame) -> None:
    df.to_parquet(config.PARQUET_PATH, index=False)


def bootstrap_descarga_completa(anio_inicio: int = config.ANIO_INICIO_DESCARGA) -> pd.DataFrame:
    """Descarga TODO el histórico desde anio_inicio hasta hoy (uso único / primera vez)."""
    logger.info("Bootstrap: descargando histórico completo desde %s...", anio_inicio)
    registros = _descargar_por_bloques(datetime(anio_inicio, 1, 1), datetime.now())
    df = _normalizar(pd.DataFrame(registros))
    logger.info("Bootstrap completo: %s sorteos descargados.", len(df))
    return df


def actualizar_incremental() -> tuple[pd.DataFrame, int]:
    """
    Descarga solo lo nuevo desde el último sorteo guardado localmente y lo
    fusiona con el histórico. Devuelve (df_actualizado, cantidad_de_sorteos_nuevos).
    """
    df_local = cargar_historico_local()

    if df_local.empty:
        df_nuevo = bootstrap_descarga_completa()
        guardar_historico_local(df_nuevo)
        return df_nuevo, len(df_nuevo)

    ultima_fecha = pd.to_datetime(df_local["fecha_sorteo"]).max()
    # Pedimos desde un día antes por seguridad (evita huecos por husos horarios)
    f_inicio = (ultima_fecha - timedelta(days=1)).to_pydatetime()
    f_fin = datetime.now()

    registros_nuevos = _descargar_por_bloques(f_inicio, f_fin)
    df_nuevo_bloque = _normalizar(pd.DataFrame(registros_nuevos))

    if df_nuevo_bloque.empty:
        return df_local, 0

    df_combinado = pd.concat([df_local, df_nuevo_bloque], ignore_index=True)
    df_combinado = _normalizar(df_combinado)

    cantidad_nuevos = len(df_combinado) - len(df_local)
    if cantidad_nuevos > 0:
        guardar_historico_local(df_combinado)
        logger.info("Se agregaron %s sorteos nuevos.", cantidad_nuevos)

    return df_combinado, max(cantidad_nuevos, 0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df_final, n_nuevos = actualizar_incremental()
    print(f"Histórico total: {len(df_final)} sorteos. Nuevos en esta corrida: {n_nuevos}")
