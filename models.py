"""
models.py
---------
Entrena un modelo LightGBM binario independiente para cada momento del
sorteo: Mañana, Media Tarde y Tarde.

La unidad de análisis ya no es únicamente un sorteo. Cada sorteo contiene
100 filas candidatas, una por cada número posible del 00 al 99.

Para cada fila:

    target = 1 si el número candidato fue el ganador.
    target = 0 si el número candidato no fue el ganador.

El modelo calcula un score para cada candidato. Después, los 100 scores
de cada sorteo se normalizan para construir una distribución de
probabilidades y generar un ranking.

La separación train, validación y test se realiza por sorteos completos
y respetando el orden cronológico. Las 100 filas de un sorteo nunca se
reparten entre conjuntos diferentes.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import config
import features as feat


logger = logging.getLogger("nt.models")


COLUMNAS_REQUERIDAS = [
    "id_sorteo",
    "fecha_sorteo",
    "momento",
    "numero_candidato",
    "target",
]


def _modelo_path(momento: str) -> Path:
    """Devuelve la ruta donde se guarda el modelo del momento."""

    return config.MODELS_DIR / f"modelo_{momento}.joblib"


def _metricas_path(momento: str) -> Path:
    """Devuelve la ruta donde se guardan las métricas del modelo."""

    return config.MODELS_DIR / f"metricas_{momento}.json"


def _validar_dataframe_candidatos(df_features: pd.DataFrame) -> None:
    """
    Verifica que el DataFrame tenga la estructura requerida por el modelo
    binario de candidatos.
    """

    columnas_faltantes = [
        columna
        for columna in COLUMNAS_REQUERIDAS
        if columna not in df_features.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "El DataFrame de características no contiene las columnas "
            f"requeridas: {columnas_faltantes}. "
            "Debes generar primero la tabla expandida de 100 candidatos "
            "por sorteo desde features.py."
        )

    if df_features.empty:
        raise ValueError(
            "El DataFrame de características está vacío."
        )


def _obtener_parametros_lightgbm() -> dict[str, Any]:
    """
    Obtiene los parámetros binarios para LightGBM.

    Si config.py ya contiene LGB_BINARY_PARAMS, utiliza esa configuración.
    De lo contrario, transforma LGB_PARAMS para evitar que permanezca como
    una configuración multiclase.
    """

    if hasattr(config, "LGB_BINARY_PARAMS"):
        parametros = dict(config.LGB_BINARY_PARAMS)
    elif hasattr(config, "LGB_PARAMS"):
        parametros = dict(config.LGB_PARAMS)
    else:
        parametros = {}

    # Eliminar parámetros exclusivos de clasificación multiclase.
    parametros.pop("num_class", None)

    # Forzar la arquitectura binaria de candidatos.
    parametros["objective"] = "binary"
    parametros["metric"] = ["binary_logloss", "auc"]

    # Parámetros predeterminados, si no están definidos en config.py.
    parametros.setdefault("boosting_type", "gbdt")
    parametros.setdefault("learning_rate", 0.03)
    parametros.setdefault("num_leaves", 15)
    parametros.setdefault("max_depth", 4)
    parametros.setdefault("min_data_in_leaf", 100)
    parametros.setdefault("lambda_l1", 2.0)
    parametros.setdefault("lambda_l2", 4.0)
    parametros.setdefault("feature_fraction", 0.8)
    parametros.setdefault("bagging_fraction", 0.8)
    parametros.setdefault("bagging_freq", 5)
    parametros.setdefault("scale_pos_weight", 99.0)
    parametros.setdefault("seed", 42)
    parametros.setdefault("feature_fraction_seed", 42)
    parametros.setdefault("bagging_seed", 42)
    parametros.setdefault("data_random_seed", 42)
    parametros.setdefault("verbosity", -1)

    return parametros


def _obtener_num_boost_round() -> int:
    """Obtiene el número máximo de iteraciones de LightGBM."""

    return int(
        getattr(
            config,
            "LGB_NUM_BOOST_ROUND",
            300,
        )
    )


def _obtener_early_stopping_rounds() -> int:
    """Obtiene la paciencia utilizada por early stopping."""

    return int(
        getattr(
            config,
            "LGB_EARLY_STOPPING_ROUNDS",
            30,
        )
    )


def _tabla_sorteos_unicos(
    df_momento: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construye una tabla con un registro por sorteo.

    El orden se basa en fecha_sorteo e id_sorteo para garantizar una
    división cronológica estable.
    """

    sorteos = (
        df_momento[
            [
                "id_sorteo",
                "fecha_sorteo",
            ]
        ]
        .drop_duplicates(subset=["id_sorteo"])
        .sort_values(
            ["fecha_sorteo", "id_sorteo"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    return sorteos


def _dividir_por_sorteos(
    df_momento: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Divide cronológicamente los datos por sorteos completos.

    Distribución:

        85% histórico:
            85% entrenamiento interno.
            15% validación interna.

        15% más reciente:
            test final.

    Las 100 filas candidatas de un mismo sorteo permanecen juntas.
    """

    sorteos = _tabla_sorteos_unicos(df_momento)

    cantidad_sorteos = len(sorteos)

    if cantidad_sorteos < 3:
        raise ValueError(
            "Se necesitan al menos 3 sorteos para crear los conjuntos "
            "de entrenamiento, validación y prueba."
        )

    test_ratio = float(
        getattr(
            config,
            "TEST_SIZE_RATIO",
            0.15,
        )
    )

    split_test = int(cantidad_sorteos * (1 - test_ratio))

    # Garantizar al menos un sorteo en train y uno en test.
    split_test = min(
        max(split_test, 1),
        cantidad_sorteos - 1,
    )

    sorteos_train_full = sorteos.iloc[:split_test].copy()
    sorteos_test = sorteos.iloc[split_test:].copy()

    cantidad_train_full = len(sorteos_train_full)

    split_validacion = int(cantidad_train_full * 0.85)

    if cantidad_train_full >= 2:
        split_validacion = min(
            max(split_validacion, 1),
            cantidad_train_full - 1,
        )
    else:
        split_validacion = cantidad_train_full

    sorteos_train = sorteos_train_full.iloc[
        :split_validacion
    ].copy()

    sorteos_validacion = sorteos_train_full.iloc[
        split_validacion:
    ].copy()

    ids_train = set(sorteos_train["id_sorteo"])
    ids_validacion = set(sorteos_validacion["id_sorteo"])
    ids_test = set(sorteos_test["id_sorteo"])

    train = df_momento[
        df_momento["id_sorteo"].isin(ids_train)
    ].copy()

    validacion = df_momento[
        df_momento["id_sorteo"].isin(ids_validacion)
    ].copy()

    test = df_momento[
        df_momento["id_sorteo"].isin(ids_test)
    ].copy()

    return {
        "train": train,
        "validacion": validacion,
        "test": test,
        "sorteos_train": sorteos_train,
        "sorteos_validacion": sorteos_validacion,
        "sorteos_test": sorteos_test,
    }


def _normalizar_scores_por_sorteo(
    df_evaluacion: pd.DataFrame,
    scores: np.ndarray,
) -> pd.DataFrame:
    """
    Normaliza los scores de LightGBM dentro de cada sorteo.

    La suma de las probabilidades de los 100 candidatos de cada sorteo
    será igual a 1.
    """

    resultado = df_evaluacion[
        [
            "id_sorteo",
            "fecha_sorteo",
            "momento",
            "numero_candidato",
            "target",
        ]
    ].copy()

    resultado["score_modelo"] = np.asarray(
        scores,
        dtype=float,
    )

    resultado["score_modelo"] = resultado[
        "score_modelo"
    ].clip(lower=1e-12)

    suma_scores = resultado.groupby(
        "id_sorteo"
    )["score_modelo"].transform("sum")

    suma_scores = suma_scores.replace(0, np.nan)

    resultado["probabilidad"] = (
        resultado["score_modelo"] / suma_scores
    )

    # Respaldo uniforme si algún grupo presenta una suma inválida.
    cantidad_candidatos = resultado.groupby(
        "id_sorteo"
    )["numero_candidato"].transform("count")

    probabilidad_uniforme = 1.0 / cantidad_candidatos

    resultado["probabilidad"] = resultado[
        "probabilidad"
    ].fillna(probabilidad_uniforme)

    return resultado


def _calcular_metricas_ranking(
    df_evaluacion: pd.DataFrame,
    scores: np.ndarray,
) -> dict[str, float | int | None]:
    """
    Calcula métricas por sorteo, no por fila candidata.

    Métricas:

        top1_accuracy
        top5_accuracy
        top10_accuracy
        mean_reciprocal_rank
        log_loss_ranking
    """

    if df_evaluacion.empty:
        return {
            "n_sorteos_evaluados": 0,
            "top1_accuracy": None,
            "top5_accuracy": None,
            "top10_accuracy": None,
            "mean_reciprocal_rank": None,
            "log_loss_ranking": None,
        }

    evaluacion = _normalizar_scores_por_sorteo(
        df_evaluacion,
        scores,
    )

    resultados_sorteos = []
    perdidas_logaritmicas = []

    for id_sorteo, grupo in evaluacion.groupby(
        "id_sorteo",
        sort=False,
    ):
        grupo = grupo.sort_values(
            "probabilidad",
            ascending=False,
            kind="stable",
        ).reset_index(drop=True)

        filas_ganadoras = grupo[
            grupo["target"].astype(int) == 1
        ]

        if len(filas_ganadoras) != 1:
            logger.warning(
                "Sorteo '%s': se esperaba exactamente un target positivo, "
                "pero se encontraron %s. Se excluye de las métricas.",
                id_sorteo,
                len(filas_ganadoras),
            )
            continue

        indice_ganador = filas_ganadoras.index[0]
        posicion = int(indice_ganador + 1)

        probabilidad_ganador = float(
            filas_ganadoras.iloc[0]["probabilidad"]
        )

        probabilidad_ganador = float(
            np.clip(
                probabilidad_ganador,
                1e-15,
                1.0,
            )
        )

        resultados_sorteos.append(
            {
                "id_sorteo": id_sorteo,
                "posicion_ganador": posicion,
                "acierto_top1": posicion <= 1,
                "acierto_top5": posicion <= 5,
                "acierto_top10": posicion <= 10,
                "reciprocal_rank": 1.0 / posicion,
            }
        )

        perdidas_logaritmicas.append(
            -np.log(probabilidad_ganador)
        )

    if not resultados_sorteos:
        return {
            "n_sorteos_evaluados": 0,
            "top1_accuracy": None,
            "top5_accuracy": None,
            "top10_accuracy": None,
            "mean_reciprocal_rank": None,
            "log_loss_ranking": None,
        }

    resumen = pd.DataFrame(resultados_sorteos)

    return {
        "n_sorteos_evaluados": int(len(resumen)),
        "top1_accuracy": float(
            resumen["acierto_top1"].mean()
        ),
        "top5_accuracy": float(
            resumen["acierto_top5"].mean()
        ),
        "top10_accuracy": float(
            resumen["acierto_top10"].mean()
        ),
        "mean_reciprocal_rank": float(
            resumen["reciprocal_rank"].mean()
        ),
        "log_loss_ranking": float(
            np.mean(perdidas_logaritmicas)
        ),
    }


def _calcular_baseline_frecuencia(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, float | None]:
    """
    Calcula un baseline basado en la frecuencia histórica de cada candidato
    dentro del conjunto de entrenamiento.

    El baseline utiliza únicamente el entrenamiento y se evalúa sobre test.
    """

    if train.empty or test.empty:
        return {
            "baseline_frecuencia_top1": None,
            "baseline_frecuencia_top5": None,
            "baseline_frecuencia_top10": None,
        }

    ganadores_train = train[
        train["target"].astype(int) == 1
    ]

    frecuencia = (
        ganadores_train["numero_candidato"]
        .value_counts()
        .reindex(range(config.NUM_CLASES), fill_value=0)
        .astype(float)
    )

    # Suavizado para que ningún candidato tenga score cero.
    frecuencia = frecuencia + 1.0

    scores_baseline = test[
        "numero_candidato"
    ].map(frecuencia).to_numpy(dtype=float)

    metricas = _calcular_metricas_ranking(
        test,
        scores_baseline,
    )

    return {
        "baseline_frecuencia_top1": metricas[
            "top1_accuracy"
        ],
        "baseline_frecuencia_top5": metricas[
            "top5_accuracy"
        ],
        "baseline_frecuencia_top10": metricas[
            "top10_accuracy"
        ],
    }


def entrenar_modelo_momento(
    df_features: pd.DataFrame,
    momento: str,
) -> dict[str, Any] | None:
    """
    Entrena o reentrena el modelo binario de un momento específico.

    El DataFrame debe contener 100 candidatos por sorteo y una columna
    target con un único valor positivo por id_sorteo.
    """

    _validar_dataframe_candidatos(df_features)

    feature_cols = feat.columnas_features_modelo()

    columnas_faltantes = [
        columna
        for columna in feature_cols
        if columna not in df_features.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "Faltan características definidas por features.py: "
            f"{columnas_faltantes}"
        )

    df_momento = df_features[
        df_features["momento"] == momento
    ].copy()

    df_momento["fecha_sorteo"] = pd.to_datetime(
        df_momento["fecha_sorteo"],
        errors="coerce",
    )

    df_momento = df_momento.dropna(
        subset=(
            feature_cols
            + [
                "id_sorteo",
                "fecha_sorteo",
                "numero_candidato",
                "target",
            ]
        )
    )

    df_momento = df_momento.sort_values(
        [
            "fecha_sorteo",
            "id_sorteo",
            "numero_candidato",
        ],
        kind="stable",
    ).reset_index(drop=True)

    cantidad_sorteos = df_momento[
        "id_sorteo"
    ].nunique()

    minimo_sorteos = int(
        getattr(
            config,
            "MIN_SORTEOS_PARA_ENTRENAR",
            60,
        )
    )

    if cantidad_sorteos < minimo_sorteos:
        logger.warning(
            "Momento '%s': solo %s sorteos disponibles. "
            "El mínimo requerido es %s.",
            momento,
            cantidad_sorteos,
            minimo_sorteos,
        )
        return None

    positivos_por_sorteo = df_momento.groupby(
        "id_sorteo"
    )["target"].sum()

    sorteos_invalidos = positivos_por_sorteo[
        positivos_por_sorteo != 1
    ]

    if not sorteos_invalidos.empty:
        ejemplos = sorteos_invalidos.head(10).to_dict()

        raise ValueError(
            "Cada sorteo debe tener exactamente un target positivo. "
            f"Se encontraron sorteos inválidos: {ejemplos}"
        )

    cantidad_candidatos_por_sorteo = df_momento.groupby(
        "id_sorteo"
    )["numero_candidato"].nunique()

    sorteos_incompletos = cantidad_candidatos_por_sorteo[
        cantidad_candidatos_por_sorteo
        != config.NUM_CLASES
    ]

    if not sorteos_incompletos.empty:
        logger.warning(
            "%s sorteos del momento '%s' no contienen exactamente %s "
            "candidatos. Ejemplos: %s",
            len(sorteos_incompletos),
            momento,
            config.NUM_CLASES,
            sorteos_incompletos.head(10).to_dict(),
        )

    divisiones = _dividir_por_sorteos(df_momento)

    train = divisiones["train"]
    validacion = divisiones["validacion"]
    test = divisiones["test"]

    if train.empty:
        logger.warning(
            "Momento '%s': el conjunto de entrenamiento está vacío.",
            momento,
        )
        return None

    X_train = train[feature_cols]
    y_train = train["target"].astype(int)

    X_validacion = validacion[feature_cols]
    y_validacion = validacion["target"].astype(int)

    X_test = test[feature_cols]

    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        feature_name=feature_cols,
        free_raw_data=False,
    )

    valid_sets = [train_data]
    valid_names = ["train"]
    callbacks = []

    if not validacion.empty:
        validacion_data = lgb.Dataset(
            X_validacion,
            label=y_validacion,
            feature_name=feature_cols,
            reference=train_data,
            free_raw_data=False,
        )

        valid_sets.append(validacion_data)
        valid_names.append("validacion")

        callbacks.append(
            lgb.early_stopping(
                stopping_rounds=_obtener_early_stopping_rounds(),
                verbose=False,
            )
        )

    parametros = _obtener_parametros_lightgbm()

    logger.info(
        "Entrenando momento '%s': %s sorteos train, "
        "%s validación y %s test.",
        momento,
        train["id_sorteo"].nunique(),
        validacion["id_sorteo"].nunique(),
        test["id_sorteo"].nunique(),
    )

    modelo = lgb.train(
        parametros,
        train_data,
        num_boost_round=_obtener_num_boost_round(),
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks or None,
    )

    metricas_test = {
        "n_sorteos_evaluados": 0,
        "top1_accuracy": None,
        "top5_accuracy": None,
        "top10_accuracy": None,
        "mean_reciprocal_rank": None,
        "log_loss_ranking": None,
    }

    if not test.empty:
        scores_test = modelo.predict(
            X_test,
            num_iteration=modelo.best_iteration,
        )

        metricas_test = _calcular_metricas_ranking(
            test,
            scores_test,
        )

    baseline_frecuencia = _calcular_baseline_frecuencia(
        train,
        test,
    )

    top5_modelo = metricas_test.get("top5_accuracy")
    top5_baseline = baseline_frecuencia.get(
        "baseline_frecuencia_top5"
    )

    supera_baseline_top5 = None

    if (
        top5_modelo is not None
        and top5_baseline is not None
    ):
        supera_baseline_top5 = bool(
            top5_modelo > top5_baseline
        )

    metricas = {
        "momento": momento,
        "tipo_modelo": "lightgbm_binary_candidate_ranking",
        "fecha_entrenamiento": datetime.now().isoformat(
            timespec="seconds"
        ),
        "feature_columns": feature_cols,
        "n_features": int(len(feature_cols)),
        "n_filas_train": int(len(train)),
        "n_filas_validacion": int(len(validacion)),
        "n_filas_test": int(len(test)),
        "n_sorteos_train": int(
            train["id_sorteo"].nunique()
        ),
        "n_sorteos_validacion": int(
            validacion["id_sorteo"].nunique()
        ),
        "n_sorteos_test": int(
            test["id_sorteo"].nunique()
        ),
        "best_iteration": (
            int(modelo.best_iteration)
            if modelo.best_iteration
            else None
        ),
        "top1_accuracy": metricas_test[
            "top1_accuracy"
        ],
        "top5_accuracy": metricas_test[
            "top5_accuracy"
        ],
        "top10_accuracy": metricas_test[
            "top10_accuracy"
        ],
        "mean_reciprocal_rank": metricas_test[
            "mean_reciprocal_rank"
        ],
        "log_loss_ranking": metricas_test[
            "log_loss_ranking"
        ],
        "top1_azar_teorico": (
            1.0 / config.NUM_CLASES
        ),
        "top5_azar_teorico": (
            5.0 / config.NUM_CLASES
        ),
        "top10_azar_teorico": (
            10.0 / config.NUM_CLASES
        ),
        **baseline_frecuencia,
        "supera_baseline_frecuencia_top5": (
            supera_baseline_top5
        ),
    }

    artefacto = {
        "modelo": modelo,
        "feature_cols": feature_cols,
        "momento": momento,
        "tipo_modelo": "binary_candidate_ranking",
        "num_clases": config.NUM_CLASES,
        "metricas": metricas,
    }

    joblib.dump(
        artefacto,
        _modelo_path(momento),
    )

    with open(
        _metricas_path(momento),
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            metricas,
            archivo,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "Modelo '%s' entrenado. Top-1: %s | Top-5: %s | "
        "Top-10: %s | MRR: %s",
        momento,
        (
            f"{metricas['top1_accuracy'] * 100:.2f}%"
            if metricas["top1_accuracy"] is not None
            else "N/D"
        ),
        (
            f"{metricas['top5_accuracy'] * 100:.2f}%"
            if metricas["top5_accuracy"] is not None
            else "N/D"
        ),
        (
            f"{metricas['top10_accuracy'] * 100:.2f}%"
            if metricas["top10_accuracy"] is not None
            else "N/D"
        ),
        (
            f"{metricas['mean_reciprocal_rank']:.4f}"
            if metricas["mean_reciprocal_rank"] is not None
            else "N/D"
        ),
    )

    return artefacto


def cargar_modelo_momento(
    momento: str,
) -> dict[str, Any] | None:
    """Carga el modelo serializado de un momento."""

    path = _modelo_path(momento)

    if not path.exists():
        return None

    try:
        artefacto = joblib.load(path)
    except Exception as error:
        logger.exception(
            "No se pudo cargar el modelo '%s' desde %s: %s",
            momento,
            path,
            error,
        )
        return None

    tipo_modelo = artefacto.get("tipo_modelo")

    if tipo_modelo != "binary_candidate_ranking":
        logger.warning(
            "El modelo guardado para '%s' pertenece a la arquitectura "
            "anterior. Debe reentrenarse.",
            momento,
        )
        return None

    return artefacto


def entrenar_todos_los_momentos(
    df_features: pd.DataFrame,
) -> dict[str, dict[str, Any] | None]:
    """Entrena un modelo independiente para cada momento configurado."""

    resultados = {}

    for momento in config.MOMENTOS:
        resultados[momento] = entrenar_modelo_momento(
            df_features,
            momento,
        )

    return resultados


if __name__ == "__main__":
    from data_fetcher import cargar_historico_local

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s [%(levelname)s] "
            "%(name)s: %(message)s"
        ),
    )

    df_raw = cargar_historico_local()

    if df_raw.empty:
        raise RuntimeError(
            "No existen datos históricos locales. "
            "Ejecuta primero data_fetcher.py."
        )

    df_candidatos = feat.construir_features(df_raw)

    resultados = entrenar_todos_los_momentos(
        df_candidatos
    )

    modelos_entrenados = [
        momento
        for momento, resultado in resultados.items()
        if resultado is not None
    ]

    print(
        "Modelos entrenados correctamente:",
        modelos_entrenados,
    )