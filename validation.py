"""
validation.py
-------------
Responde a la pregunta clave: "¿el modelo realmente encuentra una señal
predictiva, o su accuracy 'alto' es casualidad estadística?"

Dos pruebas, ambas más rigurosas que un solo split train/test:

1. WALK-FORWARD VALIDATION
   En vez de un único corte 85/15, se evalúa en varias ventanas de tiempo
   sucesivas (expanding window). En cada ventana se compara el modelo
   LightGBM contra el baseline ingenuo (top-N números más frecuentes
   históricamente). Si el modelo le gana al baseline de forma consistente
   en la mayoría de las ventanas, hay indicio real. Si gana en unas y
   pierde en otras (lo esperable con un sorteo aleatorio), es ruido.

2. TEST DE PERMUTACIÓN
   Se destruye deliberadamente cualquier relación real entre las features
   y el resultado (barajando las etiquetas de entrenamiento al azar,
   MANTENIENDO las features tal cual) y se reentrena el modelo N veces.
   Esto construye una distribución "nula" de accuracy: lo que se puede
   lograr por pura casualidad/capacidad del modelo, sin ninguna señal real.
   Se compara el accuracy del modelo REAL contra esa distribución nula:
      p_value = P(accuracy_nulo >= accuracy_real)
   Un p_value bajo (< 0.05) sería evidencia de señal real. Un p_value alto
   (lo esperado en un sorteo justo) confirma que el accuracy del modelo no
   es distinguible del azar.
"""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import top_k_accuracy_score

import config
import features as feat

logger = logging.getLogger("nt.validation")


def _top5_acc(y_true, probs) -> float:
    try:
        return float(top_k_accuracy_score(y_true, probs, k=5, labels=list(range(config.NUM_CLASES))))
    except ValueError:
        return float(np.mean([yt in np.argsort(p)[::-1][:5] for yt, p in zip(y_true, probs)]))


def _baseline_top5(y_train: pd.Series, y_test: pd.Series) -> float:
    top5 = y_train.value_counts().head(5).index.tolist()
    return float(y_test.isin(top5).mean())


# --------------------------------------------------------------------------
# 1) WALK-FORWARD VALIDATION
# --------------------------------------------------------------------------
def walk_forward_validation(df_features: pd.DataFrame, momento: str, n_folds: int = config.N_WALKFORWARD_FOLDS) -> pd.DataFrame:
    feature_cols = feat.columnas_features_modelo()
    df_m = df_features[df_features["momento"] == momento].dropna(subset=feature_cols + ["numero_ganador"]).reset_index(drop=True)

    if len(df_m) < config.MIN_SORTEOS_PARA_ENTRENAR * 2:
        logger.warning("Momento '%s': datos insuficientes para walk-forward.", momento)
        return pd.DataFrame()

    # Ventanas expansivas: dividimos la porción "evaluable" (últimos 60%) en n_folds bloques.
    n = len(df_m)
    inicio_eval = int(n * 0.4)  # el primer 40% siempre es train mínimo
    tam_bloque = max((n - inicio_eval) // n_folds, 5)

    filas = []
    for fold in range(n_folds):
        test_ini = inicio_eval + fold * tam_bloque
        test_fin = n if fold == n_folds - 1 else inicio_eval + (fold + 1) * tam_bloque
        if test_ini >= test_fin or test_ini < 10:
            continue

        train = df_m.iloc[:test_ini]
        test = df_m.iloc[test_ini:test_fin]
        if len(train) < 30 or len(test) < 5:
            continue

        X_train, y_train = train[feature_cols], train["numero_ganador"].astype(int)
        X_test, y_test = test[feature_cols], test["numero_ganador"].astype(int)

        modelo = lgb.train(config.LGB_PARAMS, lgb.Dataset(X_train, label=y_train), num_boost_round=config.PERMUTATION_BOOST_ROUND)
        probs = modelo.predict(X_test)

        acc_modelo = _top5_acc(y_test, probs)
        acc_baseline = _baseline_top5(y_train, y_test)

        filas.append({
            "momento": momento,
            "fold": fold + 1,
            "n_train": len(train),
            "n_test": len(test),
            "top5_modelo": acc_modelo,
            "top5_baseline_frecuencia": acc_baseline,
            "diferencia_modelo_menos_baseline": acc_modelo - acc_baseline,
            "modelo_supera_baseline": acc_modelo > acc_baseline,
        })

    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# 2) TEST DE PERMUTACIÓN
# --------------------------------------------------------------------------
def permutation_test(df_features: pd.DataFrame, momento: str, n_permutations: int = config.N_PERMUTATIONS) -> dict:
    feature_cols = feat.columnas_features_modelo()
    df_m = df_features[df_features["momento"] == momento].dropna(subset=feature_cols + ["numero_ganador"]).reset_index(drop=True)

    if len(df_m) < config.MIN_SORTEOS_PARA_ENTRENAR:
        return {"momento": momento, "ok": False, "motivo": "datos_insuficientes"}

    split_idx = int(len(df_m) * (1 - config.TEST_SIZE_RATIO))
    train = df_m.iloc[:split_idx]
    test = df_m.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train["numero_ganador"].astype(int)
    X_test, y_test = test[feature_cols], test["numero_ganador"].astype(int)

    # --- Accuracy REAL (sin barajar) ---
    modelo_real = lgb.train(config.LGB_PARAMS, lgb.Dataset(X_train, label=y_train), num_boost_round=config.PERMUTATION_BOOST_ROUND)
    acc_real = _top5_acc(y_test, modelo_real.predict(X_test))

    # --- Distribución nula: barajamos las etiquetas de entrenamiento N veces ---
    rng = np.random.default_rng(42)
    accs_nulas = []
    y_train_arr = y_train.to_numpy()
    for i in range(n_permutations):
        y_shuffled = rng.permutation(y_train_arr)
        modelo_perm = lgb.train(config.LGB_PARAMS, lgb.Dataset(X_train, label=y_shuffled), num_boost_round=config.PERMUTATION_BOOST_ROUND)
        acc_perm = _top5_acc(y_test, modelo_perm.predict(X_test))
        accs_nulas.append(acc_perm)

    accs_nulas = np.array(accs_nulas)
    p_value = float((accs_nulas >= acc_real).sum() + 1) / (len(accs_nulas) + 1)  # +1: corrección estándar

    return {
        "momento": momento,
        "ok": True,
        "n_permutations": n_permutations,
        "accuracy_real_top5": acc_real,
        "accuracy_nula_media": float(accs_nulas.mean()),
        "accuracy_nula_std": float(accs_nulas.std()),
        "accuracy_nula_percentil_95": float(np.percentile(accs_nulas, 95)),
        "p_value": p_value,
        "hay_evidencia_de_senal_real": bool(p_value < 0.05),
        "interpretacion": (
            "p < 0.05: el accuracy real está fuera de lo que se logra por puro azar "
            "barajando las etiquetas -> evidencia de señal real."
            if p_value < 0.05 else
            "p >= 0.05: el accuracy real es indistinguible de lo que se obtiene entrenando "
            "con etiquetas completamente al azar -> NO hay evidencia de señal real "
            "(comportamiento esperado en un sorteo aleatorio)."
        ),
    }


def ejecutar_validacion_completa(df_features: pd.DataFrame) -> dict:
    logger.info("Ejecutando validación robusta (walk-forward + permutación)...")
    resultados = {"walk_forward": {}, "permutacion": {}}

    wf_frames = []
    for momento in config.MOMENTOS:
        wf = walk_forward_validation(df_features, momento)
        if not wf.empty:
            wf_frames.append(wf)
        resultados["walk_forward"][momento] = wf

    if wf_frames:
        df_wf_total = pd.concat(wf_frames, ignore_index=True)
        df_wf_total.to_csv(config.DATA_DIR / "validacion_walk_forward.csv", index=False)

    resumen_permutacion = {}
    for momento in config.MOMENTOS:
        logger.info("Test de permutación para '%s' (%s repeticiones)...", momento, config.N_PERMUTATIONS)
        res = permutation_test(df_features, momento)
        resultados["permutacion"][momento] = res
        resumen_permutacion[momento] = res
        logger.info(
            "Momento '%s': acc_real=%.2f%% | media_nula=%.2f%% | p=%.4f | %s",
            momento, res.get("accuracy_real_top5", 0) * 100, res.get("accuracy_nula_media", 0) * 100,
            res.get("p_value", 1.0), res.get("interpretacion", ""),
        )

    with open(config.DATA_DIR / "validacion_permutacion.json", "w", encoding="utf-8") as fh:
        json.dump(resumen_permutacion, fh, indent=2, ensure_ascii=False)

    logger.info("Validación robusta guardada en %s", config.DATA_DIR)
    return resultados


if __name__ == "__main__":
    from data_fetcher import cargar_historico_local

    logging.basicConfig(level=logging.INFO)
    df_raw = cargar_historico_local()
    df_feat = feat.construir_features(df_raw)
    ejecutar_validacion_completa(df_feat)
