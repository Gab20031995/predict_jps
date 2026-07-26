"""
predictor.py
------------
Calcula, para CADA momento (Mañana / Media Tarde / Tarde), la probabilidad
estimada de cada número (00-99) para el PRÓXIMO sorteo de ese momento,
usando el modelo ya entrenado y actualizado en models.py.

La fecha del próximo sorteo de cada momento se determina buscando el
siguiente día calendario para el cual todavía no existe un registro de ese
momento (por lo tanto ya incorpora automáticamente si ese día cae domingo,
festivo, etc. junto con el resto de features de calendario).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import config
import features as feat
import models

logger = logging.getLogger("nt.predictor")


def _proxima_fecha_para_momento(df_features: pd.DataFrame, momento: str) -> pd.Timestamp:
    """Siguiente fecha (día) para la que aún no hay sorteo registrado de este momento."""
    df_momento = df_features[df_features["momento"] == momento]
    ultima_fecha_momento = df_momento["fecha_sorteo"].max()
    if pd.isna(ultima_fecha_momento):
        ultima_fecha_momento = df_features["fecha_sorteo"].max()
    return (ultima_fecha_momento + timedelta(days=1)).normalize() + pd.Timedelta(
        hours=int(pd.to_datetime(ultima_fecha_momento).hour),
        minutes=int(pd.to_datetime(ultima_fecha_momento).minute),
    )


def predecir_momento(df_features: pd.DataFrame, momento: str) -> dict | None:
    modelo_data = models.cargar_modelo_momento(momento)
    if modelo_data is None:
        logger.warning("No hay modelo entrenado todavía para '%s'.", momento)
        return None

    modelo = modelo_data["modelo"]
    feature_cols = modelo_data["feature_cols"]

    fecha_objetivo = _proxima_fecha_para_momento(df_features, momento)
    fila = feat.construir_fila_prediccion(df_features, fecha_objetivo, momento)

    if fila[feature_cols].isna().any(axis=None):
        logger.warning("Fila de predicción para '%s' tiene NaNs; se completan con 0.", momento)
        fila = fila.fillna(0)

    probs = modelo.predict(fila[feature_cols])[0]  # vector de 100 probabilidades
    orden = np.argsort(probs)[::-1]
    top_n = orden[: config.TOP_N_PREDICCION]

    return {
        "momento": momento,
        "momento_label": config.MOMENTO_LABEL[momento],
        "fecha_estimada": fecha_objetivo.strftime("%Y-%m-%d"),
        "hora_aproximada": config.MOMENTO_HORA_APROX[momento],
        "top_numeros": [
            {"numero": int(idx), "probabilidad": float(probs[idx])} for idx in top_n
        ],
        "probabilidades_completas": {str(i): float(p) for i, p in enumerate(probs)},
        "generado_en": datetime.now().isoformat(timespec="seconds"),
    }


def predecir_todos_los_momentos(df_features: pd.DataFrame) -> dict:
    predicciones = {}
    for momento in config.MOMENTOS:
        pred = predecir_momento(df_features, momento)
        if pred is not None:
            predicciones[momento] = pred
    return predicciones


def guardar_predicciones(predicciones: dict) -> None:
    with open(config.PREDICTIONS_JSON, "w", encoding="utf-8") as fh:
        json.dump(predicciones, fh, indent=2, ensure_ascii=False)

    filas = []
    for momento, pred in predicciones.items():
        for rank, item in enumerate(pred["top_numeros"], start=1):
            filas.append({
                "momento": pred["momento_label"],
                "fecha_estimada": pred["fecha_estimada"],
                "hora_aproximada": pred["hora_aproximada"],
                "rank": rank,
                "numero": item["numero"],
                "probabilidad": round(item["probabilidad"], 4),
                "generado_en": pred["generado_en"],
            })
    df_out = pd.DataFrame(filas)
    df_out.to_csv(config.PREDICTIONS_CSV, index=False)

    # Además, acumulamos histórico de predicciones para poder medir después
    # si el modelo realmente acertó más que el azar (trazabilidad honesta).
    if config.HISTORIAL_PREDICCIONES_CSV.exists():
        historial_previo = pd.read_csv(config.HISTORIAL_PREDICCIONES_CSV)
        df_hist = pd.concat([historial_previo, df_out], ignore_index=True)
    else:
        df_hist = df_out
    df_hist.to_csv(config.HISTORIAL_PREDICCIONES_CSV, index=False)

    logger.info("Predicciones guardadas en %s y %s", config.PREDICTIONS_JSON, config.PREDICTIONS_CSV)


if __name__ == "__main__":
    from data_fetcher import cargar_historico_local

    logging.basicConfig(level=logging.INFO)
    df_raw = cargar_historico_local()
    df_feat = feat.construir_features(df_raw)
    preds = predecir_todos_los_momentos(df_feat)
    guardar_predicciones(preds)
    for m, p in preds.items():
        print(f"\n{p['momento_label']} ({p['fecha_estimada']} ~{p['hora_aproximada']}):")
        for item in p["top_numeros"][:5]:
            print(f"  {item['numero']:02d} -> {item['probabilidad']*100:.2f}%")
