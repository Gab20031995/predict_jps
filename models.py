"""
models.py
---------
Un modelo LightGBM MULTICLASE independiente por cada momento del sorteo
(Mañana, Media Tarde, Tarde). Cada modelo:

  - Se entrena SOLO con los sorteos históricos de su propio momento
    (features de calendario + lags que sí pueden ver sorteos de otros
    momentos, ya que esos ya ocurrieron y son información pasada válida).
  - Se persiste en disco (models_store/) junto con sus métricas.
  - Se reentrena cada vez que llega un sorteo NUEVO de ese mismo momento
    (ver pipeline.py), de forma que la predicción del próximo sorteo de
    "Mañana" se actualiza con el resultado de la Mañana anterior, la de
    "Tarde" se actualiza con el resultado de la Tarde anterior, etc.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, top_k_accuracy_score

import config
import features as feat

logger = logging.getLogger("nt.models")


def _modelo_path(momento: str) -> str:
    return str(config.MODELS_DIR / f"modelo_{momento}.joblib")


def _metricas_path(momento: str) -> str:
    return str(config.MODELS_DIR / f"metricas_{momento}.json")


def entrenar_modelo_momento(df_features: pd.DataFrame, momento: str) -> dict | None:
    """Entrena (o reentrena desde cero) el modelo de un momento específico.
    Devuelve un dict con el modelo y sus métricas, o None si no hay datos suficientes."""
    df_momento = df_features[df_features["momento"] == momento].copy()
    df_momento = df_momento.dropna(subset=feat.columnas_features_modelo() + ["numero_ganador"])

    if len(df_momento) < config.MIN_SORTEOS_PARA_ENTRENAR:
        logger.warning(
            "Momento '%s': solo %s sorteos disponibles (mínimo %s). No se entrena todavía.",
            momento, len(df_momento), config.MIN_SORTEOS_PARA_ENTRENAR,
        )
        return None

    feature_cols = feat.columnas_features_modelo()
    X = df_momento[feature_cols]
    y = df_momento["numero_ganador"].astype(int)

    split_idx = int(len(df_momento) * (1 - config.TEST_SIZE_RATIO))
    split_idx = max(split_idx, 1)

    X_train_full, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_full, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Dentro del train, separamos un pedazo de VALIDACIÓN (no es el test) para
    # early stopping: así el número de árboles se decide con datos que el
    # modelo no vio, reduciendo aún más el sobreajuste.
    val_split_idx = max(int(len(X_train_full) * 0.85), 1)
    X_train, X_val = X_train_full.iloc[:val_split_idx], X_train_full.iloc[val_split_idx:]
    y_train, y_val = y_train_full.iloc[:val_split_idx], y_train_full.iloc[val_split_idx:]

    train_data = lgb.Dataset(X_train, label=y_train)
    callbacks = []
    valid_sets = [train_data]
    if len(X_val) > 0:
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        valid_sets.append(val_data)
        callbacks.append(lgb.early_stopping(config.LGB_EARLY_STOPPING_ROUNDS, verbose=False))

    modelo = lgb.train(
        config.LGB_PARAMS,
        train_data,
        num_boost_round=config.LGB_NUM_BOOST_ROUND,
        valid_sets=valid_sets if len(valid_sets) > 1 else None,
        callbacks=callbacks if callbacks else None,
    )

    metricas = {
        "momento": momento,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
    }

    if len(X_test) > 0:
        probs_test = modelo.predict(X_test)
        preds_top1 = np.argmax(probs_test, axis=1)
        acc_top1 = accuracy_score(y_test, preds_top1)
        try:
            acc_top5 = top_k_accuracy_score(y_test, probs_test, k=5, labels=list(range(config.NUM_CLASES)))
        except ValueError:
            acc_top5 = np.mean([
                yt in np.argsort(p)[::-1][:5] for yt, p in zip(y_test, probs_test)
            ])
        metricas.update({
            "top1_accuracy": float(acc_top1),
            "top5_accuracy": float(acc_top5),
            "top1_azar_teorico": 1.0 / config.NUM_CLASES,
            "top5_azar_teorico": 5.0 / config.NUM_CLASES,
            "supera_azar_top5": bool(acc_top5 > (5.0 / config.NUM_CLASES) * 1.15),  # margen del 15%
        })
    else:
        metricas.update({"top1_accuracy": None, "top5_accuracy": None})

    joblib.dump({"modelo": modelo, "feature_cols": feature_cols}, _modelo_path(momento))
    with open(_metricas_path(momento), "w", encoding="utf-8") as fh:
        json.dump(metricas, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Modelo '%s' entrenado: top1=%.2f%% top5=%.2f%% (azar top5=%.2f%%)",
        momento, metricas.get("top1_accuracy", 0) * 100 if metricas.get("top1_accuracy") is not None else -1,
        metricas.get("top5_accuracy", 0) * 100 if metricas.get("top5_accuracy") is not None else -1,
        metricas["top5_azar_teorico"] * 100,
    )

    return {"modelo": modelo, "feature_cols": feature_cols, "metricas": metricas}


def cargar_modelo_momento(momento: str) -> dict | None:
    path = _modelo_path(momento)
    if not __import__("os").path.exists(path):
        return None
    return joblib.load(path)


def entrenar_todos_los_momentos(df_features: pd.DataFrame) -> dict:
    resultados = {}
    for momento in config.MOMENTOS:
        resultados[momento] = entrenar_modelo_momento(df_features, momento)
    return resultados


if __name__ == "__main__":
    from data_fetcher import cargar_historico_local

    logging.basicConfig(level=logging.INFO)
    df_raw = cargar_historico_local()
    df_feat = feat.construir_features(df_raw)
    entrenar_todos_los_momentos(df_feat)
