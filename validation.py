"""
validation.py
-------------
Evalúa si el modelo encuentra una señal predictiva real o si sus resultados
pueden explicarse por azar.

La tabla de características utiliza una arquitectura de candidatos:

    1 sorteo = 100 filas
    1 fila = 1 número candidato
    target = 1 para el número ganador
    target = 0 para los otros 99 números

Las evaluaciones se realizan siempre por sorteos completos.

Incluye:

1. Walk-forward validation:
   Utiliza ventanas temporales expansivas y compara el modelo contra un
   baseline construido con las frecuencias históricas de los números.

2. Test de permutación:
   Permuta los números ganadores entre sorteos del conjunto de entrenamiento,
   preservando exactamente un ganador por sorteo. Esto destruye la relación
   entre las características y el resultado sin romper la estructura de los
   datos.

Las métricas principales son:

    - Top-1 accuracy
    - Top-5 accuracy
    - Top-10 accuracy
    - Mean Reciprocal Rank
"""

from __future__ import annotations

import json
import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
import features as feat


logger = logging.getLogger("nt.validation")


COLUMNAS_REQUERIDAS = [
    "id_sorteo",
    "fecha_sorteo",
    "momento",
    "numero_candidato",
    "target",
]


def _obtener_parametros_lightgbm() -> dict[str, Any]:
    """
    Obtiene una configuración binaria compatible con la arquitectura
    de candidatos.
    """

    if hasattr(config, "LGB_BINARY_PARAMS"):
        parametros = dict(config.LGB_BINARY_PARAMS)
    elif hasattr(config, "LGB_PARAMS"):
        parametros = dict(config.LGB_PARAMS)
    else:
        parametros = {}

    parametros.pop("num_class", None)

    parametros["objective"] = "binary"
    parametros["metric"] = ["binary_logloss", "auc"]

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


def _obtener_boost_round_validacion() -> int:
    """
    Obtiene el número de iteraciones utilizado por walk-forward y
    test de permutación.
    """

    return int(
        getattr(
            config,
            "PERMUTATION_BOOST_ROUND",
            60,
        )
    )


def _validar_dataframe(df_features: pd.DataFrame) -> None:
    """
    Verifica que el DataFrame corresponda a la arquitectura de candidatos.
    """

    if df_features.empty:
        raise ValueError(
            "El DataFrame de características está vacío."
        )

    columnas_faltantes = [
        columna
        for columna in COLUMNAS_REQUERIDAS
        if columna not in df_features.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas requeridas para la validación: "
            f"{columnas_faltantes}. "
            "Primero debes generar la tabla de candidatos desde features.py."
        )


def _preparar_datos_momento(
    df_features: pd.DataFrame,
    momento: str,
) -> pd.DataFrame:
    """
    Filtra, limpia y ordena los candidatos correspondientes a un momento.
    """

    _validar_dataframe(df_features)

    feature_cols = feat.columnas_features_modelo()

    columnas_faltantes = [
        columna
        for columna in feature_cols
        if columna not in df_features.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "Faltan variables predictivas definidas por features.py: "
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

    df_momento["numero_candidato"] = df_momento[
        "numero_candidato"
    ].astype(int)

    df_momento["target"] = df_momento[
        "target"
    ].astype(int)

    df_momento = df_momento.sort_values(
        [
            "fecha_sorteo",
            "id_sorteo",
            "numero_candidato",
        ],
        kind="stable",
    ).reset_index(drop=True)

    positivos_por_sorteo = df_momento.groupby(
        "id_sorteo"
    )["target"].sum()

    sorteos_invalidos = positivos_por_sorteo[
        positivos_por_sorteo != 1
    ]

    if not sorteos_invalidos.empty:
        raise ValueError(
            "Cada sorteo debe contener exactamente un target positivo. "
            f"Sorteos inválidos: {sorteos_invalidos.head(10).to_dict()}"
        )

    candidatos_por_sorteo = df_momento.groupby(
        "id_sorteo"
    )["numero_candidato"].nunique()

    sorteos_incompletos = candidatos_por_sorteo[
        candidatos_por_sorteo != config.NUM_CLASES
    ]

    if not sorteos_incompletos.empty:
        logger.warning(
            "Se encontraron %s sorteos del momento '%s' que no tienen "
            "exactamente %s candidatos.",
            len(sorteos_incompletos),
            momento,
            config.NUM_CLASES,
        )

    return df_momento


def _tabla_sorteos(
    df_momento: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construye una tabla cronológica con una fila por sorteo.
    """

    return (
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


def _obtener_filas_por_ids(
    df_momento: pd.DataFrame,
    ids_sorteos: pd.Series | list,
) -> pd.DataFrame:
    """
    Selecciona todas las filas candidatas de los sorteos indicados.
    """

    ids = set(ids_sorteos)

    return (
        df_momento[
            df_momento["id_sorteo"].isin(ids)
        ]
        .sort_values(
            [
                "fecha_sorteo",
                "id_sorteo",
                "numero_candidato",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def _normalizar_scores_por_sorteo(
    df_evaluacion: pd.DataFrame,
    scores: np.ndarray,
) -> pd.DataFrame:
    """
    Convierte los scores independientes del modelo binario en una
    distribución de probabilidades por sorteo.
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
    Calcula las métricas del ranking por sorteo.
    """

    if df_evaluacion.empty:
        return {
            "n_sorteos": 0,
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

    filas_metricas = []
    perdidas_logaritmicas = []

    for id_sorteo, grupo in evaluacion.groupby(
        "id_sorteo",
        sort=False,
    ):
        grupo = grupo.sort_values(
            [
                "probabilidad",
                "numero_candidato",
            ],
            ascending=[False, True],
            kind="stable",
        ).reset_index(drop=True)

        posiciones_ganadoras = grupo.index[
            grupo["target"] == 1
        ].tolist()

        if len(posiciones_ganadoras) != 1:
            logger.warning(
                "Sorteo '%s' excluido: se esperaba un ganador y "
                "se encontraron %s.",
                id_sorteo,
                len(posiciones_ganadoras),
            )
            continue

        posicion = int(posiciones_ganadoras[0] + 1)

        fila_ganadora = grupo.iloc[
            posiciones_ganadoras[0]
        ]

        probabilidad_ganador = float(
            np.clip(
                fila_ganadora["probabilidad"],
                1e-15,
                1.0,
            )
        )

        filas_metricas.append(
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

    if not filas_metricas:
        return {
            "n_sorteos": 0,
            "top1_accuracy": None,
            "top5_accuracy": None,
            "top10_accuracy": None,
            "mean_reciprocal_rank": None,
            "log_loss_ranking": None,
        }

    resumen = pd.DataFrame(filas_metricas)

    return {
        "n_sorteos": int(len(resumen)),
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


def _crear_scores_baseline_frecuencia(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    """
    Asigna a cada candidato un score basado en la frecuencia de ganadores
    observada exclusivamente en el conjunto de entrenamiento.
    """

    ganadores_train = train[
        train["target"] == 1
    ]

    frecuencia = (
        ganadores_train["numero_candidato"]
        .value_counts()
        .reindex(
            range(config.NUM_CLASES),
            fill_value=0,
        )
        .astype(float)
    )

    # Suavizado de Laplace.
    frecuencia = frecuencia + 1.0

    return test[
        "numero_candidato"
    ].map(frecuencia).to_numpy(dtype=float)


def _entrenar_modelo_binario(
    train: pd.DataFrame,
) -> lgb.Booster:
    """
    Entrena un modelo binario sin early stopping para una prueba de
    validación concreta.
    """

    feature_cols = feat.columnas_features_modelo()

    X_train = train[feature_cols]
    y_train = train["target"].astype(int)

    dataset = lgb.Dataset(
        X_train,
        label=y_train,
        feature_name=feature_cols,
        free_raw_data=False,
    )

    return lgb.train(
        _obtener_parametros_lightgbm(),
        dataset,
        num_boost_round=_obtener_boost_round_validacion(),
    )


def walk_forward_validation(
    df_features: pd.DataFrame,
    momento: str,
    n_folds: int | None = None,
) -> pd.DataFrame:
    """
    Ejecuta una validación temporal con ventana expansiva.

    El primer 40% de los sorteos se utiliza como entrenamiento inicial.
    El 60% restante se divide cronológicamente entre los folds.
    """

    if n_folds is None:
        n_folds = int(
            getattr(
                config,
                "N_WALKFORWARD_FOLDS",
                5,
            )
        )

    df_momento = _preparar_datos_momento(
        df_features,
        momento,
    )

    sorteos = _tabla_sorteos(df_momento)
    cantidad_sorteos = len(sorteos)

    minimo_sorteos = int(
        getattr(
            config,
            "MIN_SORTEOS_PARA_ENTRENAR",
            60,
        )
    )

    if cantidad_sorteos < minimo_sorteos * 2:
        logger.warning(
            "Momento '%s': solo hay %s sorteos. "
            "Datos insuficientes para walk-forward.",
            momento,
            cantidad_sorteos,
        )
        return pd.DataFrame()

    inicio_evaluacion = max(
        int(cantidad_sorteos * 0.40),
        minimo_sorteos,
    )

    cantidad_evaluable = (
        cantidad_sorteos - inicio_evaluacion
    )

    if cantidad_evaluable < n_folds:
        logger.warning(
            "Momento '%s': no hay suficientes sorteos "
            "para construir %s folds.",
            momento,
            n_folds,
        )
        return pd.DataFrame()

    bloques = np.array_split(
        np.arange(
            inicio_evaluacion,
            cantidad_sorteos,
        ),
        n_folds,
    )

    filas_resultado = []

    for numero_fold, indices_test in enumerate(
        bloques,
        start=1,
    ):
        if len(indices_test) == 0:
            continue

        test_inicio = int(indices_test[0])
        test_fin = int(indices_test[-1] + 1)

        sorteos_train = sorteos.iloc[:test_inicio]
        sorteos_test = sorteos.iloc[
            test_inicio:test_fin
        ]

        train = _obtener_filas_por_ids(
            df_momento,
            sorteos_train["id_sorteo"],
        )

        test = _obtener_filas_por_ids(
            df_momento,
            sorteos_test["id_sorteo"],
        )

        if train.empty or test.empty:
            continue

        modelo = _entrenar_modelo_binario(train)

        scores_modelo = modelo.predict(
            test[feat.columnas_features_modelo()]
        )

        metricas_modelo = _calcular_metricas_ranking(
            test,
            scores_modelo,
        )

        scores_baseline = (
            _crear_scores_baseline_frecuencia(
                train,
                test,
            )
        )

        metricas_baseline = _calcular_metricas_ranking(
            test,
            scores_baseline,
        )

        top5_modelo = metricas_modelo[
            "top5_accuracy"
        ]

        top5_baseline = metricas_baseline[
            "top5_accuracy"
        ]

        diferencia_top5 = None
        supera_baseline = None

        if (
            top5_modelo is not None
            and top5_baseline is not None
        ):
            diferencia_top5 = (
                top5_modelo - top5_baseline
            )

            supera_baseline = bool(
                top5_modelo > top5_baseline
            )

        filas_resultado.append(
            {
                "momento": momento,
                "fold": numero_fold,
                "fecha_train_inicio": (
                    sorteos_train[
                        "fecha_sorteo"
                    ].min().isoformat()
                ),
                "fecha_train_fin": (
                    sorteos_train[
                        "fecha_sorteo"
                    ].max().isoformat()
                ),
                "fecha_test_inicio": (
                    sorteos_test[
                        "fecha_sorteo"
                    ].min().isoformat()
                ),
                "fecha_test_fin": (
                    sorteos_test[
                        "fecha_sorteo"
                    ].max().isoformat()
                ),
                "n_train": int(len(sorteos_train)),
                "n_test": int(len(sorteos_test)),
                "top1_modelo": metricas_modelo[
                    "top1_accuracy"
                ],
                "top5_modelo": top5_modelo,
                "top10_modelo": metricas_modelo[
                    "top10_accuracy"
                ],
                "mrr_modelo": metricas_modelo[
                    "mean_reciprocal_rank"
                ],
                "top1_baseline_frecuencia": (
                    metricas_baseline[
                        "top1_accuracy"
                    ]
                ),
                "top5_baseline_frecuencia": (
                    top5_baseline
                ),
                "top10_baseline_frecuencia": (
                    metricas_baseline[
                        "top10_accuracy"
                    ]
                ),
                "mrr_baseline_frecuencia": (
                    metricas_baseline[
                        "mean_reciprocal_rank"
                    ]
                ),
                "diferencia_modelo_menos_baseline": (
                    diferencia_top5
                ),
                "modelo_supera_baseline": (
                    supera_baseline
                ),
            }
        )

        logger.info(
            "Walk-forward '%s', fold %s: "
            "Top-5 modelo=%s | baseline=%s.",
            momento,
            numero_fold,
            (
                f"{top5_modelo * 100:.2f}%"
                if top5_modelo is not None
                else "N/D"
            ),
            (
                f"{top5_baseline * 100:.2f}%"
                if top5_baseline is not None
                else "N/D"
            ),
        )

    return pd.DataFrame(filas_resultado)


def _permutar_ganadores_por_sorteo(
    train: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Permuta los números ganadores entre sorteos.

    Este método garantiza que cada sorteo continúe teniendo exactamente
    un target positivo después de la permutación.
    """

    train_permutado = train.copy()

    ganadores = (
        train_permutado[
            train_permutado["target"] == 1
        ][
            [
                "id_sorteo",
                "numero_candidato",
            ]
        ]
        .drop_duplicates(subset=["id_sorteo"])
        .sort_values("id_sorteo", kind="stable")
        .reset_index(drop=True)
    )

    numeros_ganadores = ganadores[
        "numero_candidato"
    ].to_numpy()

    numeros_permutados = rng.permutation(
        numeros_ganadores
    )

    mapa_ganadores_permutados = dict(
        zip(
            ganadores["id_sorteo"],
            numeros_permutados,
        )
    )

    ganador_permutado_por_fila = train_permutado[
        "id_sorteo"
    ].map(mapa_ganadores_permutados)

    train_permutado["target"] = (
        train_permutado["numero_candidato"]
        == ganador_permutado_por_fila
    ).astype(int)

    validacion = train_permutado.groupby(
        "id_sorteo"
    )["target"].sum()

    if not bool((validacion == 1).all()):
        raise RuntimeError(
            "La permutación produjo sorteos con una cantidad "
            "inválida de targets positivos."
        )

    return train_permutado


def permutation_test(
    df_features: pd.DataFrame,
    momento: str,
    n_permutations: int | None = None,
) -> dict[str, Any]:
    """
    Ejecuta un test de permutación sobre el conjunto de entrenamiento.

    El test permanece fijo. Solo se permutan los ganadores del train.
    """

    if n_permutations is None:
        n_permutations = int(
            getattr(
                config,
                "N_PERMUTATIONS",
                200,
            )
        )

    df_momento = _preparar_datos_momento(
        df_features,
        momento,
    )

    sorteos = _tabla_sorteos(df_momento)
    cantidad_sorteos = len(sorteos)

    minimo_sorteos = int(
        getattr(
            config,
            "MIN_SORTEOS_PARA_ENTRENAR",
            60,
        )
    )

    if cantidad_sorteos < minimo_sorteos:
        return {
            "momento": momento,
            "ok": False,
            "motivo": "datos_insuficientes",
            "n_sorteos": cantidad_sorteos,
        }

    test_ratio = float(
        getattr(
            config,
            "TEST_SIZE_RATIO",
            0.15,
        )
    )

    split_idx = int(
        cantidad_sorteos * (1 - test_ratio)
    )

    split_idx = min(
        max(split_idx, 1),
        cantidad_sorteos - 1,
    )

    sorteos_train = sorteos.iloc[:split_idx]
    sorteos_test = sorteos.iloc[split_idx:]

    train = _obtener_filas_por_ids(
        df_momento,
        sorteos_train["id_sorteo"],
    )

    test = _obtener_filas_por_ids(
        df_momento,
        sorteos_test["id_sorteo"],
    )

    feature_cols = feat.columnas_features_modelo()

    modelo_real = _entrenar_modelo_binario(train)

    scores_reales = modelo_real.predict(
        test[feature_cols]
    )

    metricas_reales = _calcular_metricas_ranking(
        test,
        scores_reales,
    )

    accuracy_real_top5 = metricas_reales[
        "top5_accuracy"
    ]

    if accuracy_real_top5 is None:
        return {
            "momento": momento,
            "ok": False,
            "motivo": "no_se_pudo_calcular_accuracy_real",
        }

    rng = np.random.default_rng(42)
    accuracies_nulas = []

    for numero_permutacion in range(
        1,
        n_permutations + 1,
    ):
        train_permutado = _permutar_ganadores_por_sorteo(
            train,
            rng,
        )

        modelo_permutado = _entrenar_modelo_binario(
         train_permutado
        )

        scores_permutados = modelo_permutado.predict(
            test[feature_cols]
        )

        metricas_permutadas = (
            _calcular_metricas_ranking(
                test,
                scores_permutados,
            )
        )

        accuracy_permutada = metricas_permutadas[
            "top5_accuracy"
        ]

        if accuracy_permutada is not None:
            accuracies_nulas.append(
                accuracy_permutada
            )

        if numero_permutacion % 25 == 0:
            logger.info(
                "Momento '%s': %s/%s permutaciones completadas.",
                momento,
                numero_permutacion,
                n_permutations,
            )

    if not accuracies_nulas:
        return {
            "momento": momento,
            "ok": False,
            "motivo": "sin_resultados_de_permutacion",
        }

    accuracies_nulas_array = np.asarray(
        accuracies_nulas,
        dtype=float,
    )

    cantidad_nulas_superiores = int(
        (
            accuracies_nulas_array
            >= accuracy_real_top5
        ).sum()
    )

    p_value = float(
        (cantidad_nulas_superiores + 1)
        / (len(accuracies_nulas_array) + 1)
    )

    hay_senal_real = bool(p_value < 0.05)

    return {
        "momento": momento,
        "ok": True,
        "n_sorteos_train": int(
            len(sorteos_train)
        ),
        "n_sorteos_test": int(
            len(sorteos_test)
        ),
        "n_permutations": int(
            len(accuracies_nulas_array)
        ),
        "accuracy_real_top1": (
            metricas_reales["top1_accuracy"]
        ),
        "accuracy_real_top5": (
            accuracy_real_top5
        ),
        "accuracy_real_top10": (
            metricas_reales["top10_accuracy"]
        ),
        "mrr_real": (
            metricas_reales[
                "mean_reciprocal_rank"
            ]
        ),
        "accuracy_nula_media": float(
            accuracies_nulas_array.mean()
        ),
        "accuracy_nula_std": float(
            accuracies_nulas_array.std()
        ),
        "accuracy_nula_percentil_95": float(
            np.percentile(
                accuracies_nulas_array,
                95,
            )
        ),
        "p_value": p_value,
        "hay_evidencia_de_senal_real": (
            hay_senal_real
        ),
        "interpretacion": (
            "p < 0.05: el Top-5 real supera lo esperable bajo "
            "la distribución nula. Existe evidencia estadística "
            "de una posible señal, que debe confirmarse con más "
            "datos y validaciones."
            if hay_senal_real
            else
            "p >= 0.05: el Top-5 real no es estadísticamente "
            "distinguible de los resultados obtenidos al permutar "
            "los ganadores. No existe evidencia suficiente de una "
            "señal predictiva real."
        ),
    }


def ejecutar_validacion_completa(
    df_features: pd.DataFrame,
) -> dict[str, Any]:
    """
    Ejecuta walk-forward y test de permutación para todos los momentos.
    """

    _validar_dataframe(df_features)

    logger.info(
        "Ejecutando validación robusta "
        "(walk-forward + permutación)..."
    )

    resultados = {
        "walk_forward": {},
        "permutacion": {},
    }

    resultados_walk_forward = []

    for momento in config.MOMENTOS:
        logger.info(
            "Ejecutando walk-forward para '%s'...",
            momento,
        )

        resultado_momento = walk_forward_validation(
            df_features,
            momento,
        )

        resultados["walk_forward"][
            momento
        ] = resultado_momento

        if not resultado_momento.empty:
            resultados_walk_forward.append(
                resultado_momento
            )

    ruta_walk_forward = (
        config.DATA_DIR
        / "validacion_walk_forward.csv"
    )

    if resultados_walk_forward:
        df_walk_forward = pd.concat(
            resultados_walk_forward,
            ignore_index=True,
        )

        df_walk_forward.to_csv(
            ruta_walk_forward,
            index=False,
        )

        logger.info(
            "Walk-forward guardado en %s.",
            ruta_walk_forward,
        )
    else:
        logger.warning(
            "No se generaron resultados de walk-forward."
        )

    resumen_permutacion = {}

    cantidad_permutaciones = int(
        getattr(
            config,
            "N_PERMUTATIONS",
            200,
        )
    )

    for momento in config.MOMENTOS:
        logger.info(
            "Ejecutando test de permutación para '%s' "
            "con %s repeticiones...",
            momento,
            cantidad_permutaciones,
        )

        resultado_momento = permutation_test(
            df_features,
            momento,
            n_permutations=cantidad_permutaciones,
        )

        resultados["permutacion"][
            momento
        ] = resultado_momento

        resumen_permutacion[
            momento
        ] = resultado_momento

        if resultado_momento.get("ok"):
            logger.info(
                "Momento '%s': Top-5 real=%.2f%% | "
                "media nula=%.2f%% | p-value=%.4f.",
                momento,
                resultado_momento.get(
                    "accuracy_real_top5",
                    0.0,
                ) * 100,
                resultado_momento.get(
                    "accuracy_nula_media",
                    0.0,
                ) * 100,
                resultado_momento.get(
                    "p_value",
                    1.0,
                ),
            )
        else:
            logger.warning(
                "No se completó la permutación para '%s': %s.",
                momento,
                resultado_momento.get(
                    "motivo",
                    "motivo_no_especificado",
                ),
            )

    ruta_permutacion = (
        config.DATA_DIR
        / "validacion_permutacion.json"
    )

    with open(
        ruta_permutacion,
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            resumen_permutacion,
            archivo,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "Validación robusta guardada en %s.",
        config.DATA_DIR,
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
            "No hay datos históricos locales. "
            "Ejecuta primero data_fetcher.py."
        )

    df_candidatos = feat.construir_features(
        df_raw
    )

    resultados = ejecutar_validacion_completa(
        df_candidatos
    )

    print(
        "Validación completada:",
        {
            momento: resultado.get(
                "ok",
                False,
            )
            for momento, resultado in resultados[
                "permutacion"
            ].items()
        },
    )