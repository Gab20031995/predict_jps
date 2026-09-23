"""
predictor.py
------------

Genera un ranking predictivo para cada momento de Nuevos Tiempos:

- Mañana
- Media Tarde
- Tarde

El modelo evalúa 100 filas candidatas por sorteo, una para cada
número posible del 00 al 99.

Flujo:

1. Determina la próxima fecha objetivo del momento.
2. Construye las 100 filas candidatas usando el histórico real.
3. Obtiene un score binario para cada candidato.
4. Normaliza los 100 scores para que sumen 1.
5. Ordena los candidatos de mayor a menor probabilidad.
6. Guarda el Top N y las probabilidades completas.
7. Mantiene un historial sin predicciones duplicadas.

Importante:

Las probabilidades representan scores relativos del modelo dentro
del conjunto de 100 candidatos. No implican que exista capacidad
real para predecir un proceso aleatorio.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
import features as feat
import models


logger = logging.getLogger("nt.predictor")


# ============================================================
# VALIDACIÓN DEL HISTÓRICO
# ============================================================

def _validar_historico(
    df_historico: pd.DataFrame,
) -> pd.DataFrame:
    """
    Valida y ordena el histórico utilizado para la predicción.
    """
    if df_historico is None or df_historico.empty:
        raise ValueError(
            "No se pueden generar predicciones porque "
            "el histórico está vacío."
        )

    columnas_requeridas = {
        "id_sorteo",
        "fecha_sorteo",
        "momento",
        "numero_sorteo",
        "numero_ganador",
    }

    columnas_faltantes = (
        columnas_requeridas
        - set(df_historico.columns)
    )

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas requeridas en el histórico: "
            f"{sorted(columnas_faltantes)}"
        )

    df = df_historico.copy()

    df["fecha_sorteo"] = pd.to_datetime(
        df["fecha_sorteo"],
        errors="coerce",
    )

    try:
        df["fecha_sorteo"] = (
            df["fecha_sorteo"].dt.tz_localize(None)
        )
    except TypeError:
        pass

    if "momento_code" not in df.columns:
        df["momento_code"] = (
            df["momento"]
            .map(config.MOMENTO_CODE)
        )

    df = df.dropna(
        subset=[
            "fecha_sorteo",
            "momento",
            "momento_code",
            "numero_sorteo",
            "numero_ganador",
        ]
    ).copy()

    df = df[
        df["momento"].isin(config.MOMENTOS)
    ].copy()

    df = df.sort_values(
        by=[
            "fecha_sorteo",
            "momento_code",
            "numero_sorteo",
        ],
        kind="stable",
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No quedaron sorteos válidos para generar predicciones."
        )

    return df


# ============================================================
# FECHA DEL PRÓXIMO SORTEO
# ============================================================

def _obtener_hora_momento(
    momento: str,
) -> tuple[int, int]:
    """
    Convierte la hora configurada como HH:MM a hora y minuto.
    """
    if momento not in config.MOMENTO_HORA_APROX:
        raise ValueError(
            f"No existe una hora configurada para {momento!r}."
        )

    hora_texto = config.MOMENTO_HORA_APROX[momento]

    try:
        hora, minuto = hora_texto.split(":", maxsplit=1)

        return int(hora), int(minuto)

    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "La hora del momento debe utilizar el formato HH:MM. "
            f"Valor recibido para {momento!r}: {hora_texto!r}"
        ) from exc


def _proxima_fecha_para_momento(
    df_historico: pd.DataFrame,
    momento: str,
) -> pd.Timestamp:
    """
    Calcula la fecha posterior al último sorteo registrado
    para el momento solicitado.

    La hora se toma de config.MOMENTO_HORA_APROX.

    Esta función no determina por sí sola si una fecha es feriado
    o si la JPS suspendió un sorteo. Para contemplar días sin sorteo
    sería necesario incorporar un calendario oficial adicional.
    """
    if momento not in config.MOMENTOS:
        raise ValueError(
            f"Momento inválido: {momento!r}. "
            f"Valores permitidos: {config.MOMENTOS}"
        )

    df_momento = df_historico[
        df_historico["momento"] == momento
    ]

    if df_momento.empty:
        ultima_fecha = df_historico[
            "fecha_sorteo"
        ].max()
    else:
        ultima_fecha = df_momento[
            "fecha_sorteo"
        ].max()

    if pd.isna(ultima_fecha):
        raise ValueError(
            f"No existe una fecha válida para el momento {momento!r}."
        )

    hora, minuto = _obtener_hora_momento(
        momento
    )

    fecha_objetivo = (
        pd.Timestamp(ultima_fecha).normalize()
        + pd.Timedelta(days=1)
        + pd.Timedelta(hours=hora)
        + pd.Timedelta(minutes=minuto)
    )

    return fecha_objetivo


# ============================================================
# CARGA Y VALIDACIÓN DEL MODELO
# ============================================================

def _extraer_componentes_modelo(
    modelo_data: Any,
) -> tuple[Any, list[str]]:
    """
    Recupera el modelo y sus columnas predictivas.

    Se espera que models.cargar_modelo_momento() devuelva un
    diccionario con:

        modelo
        feature_cols
    """
    if not isinstance(modelo_data, dict):
        raise TypeError(
            "El modelo serializado debe ser un diccionario."
        )

    if "modelo" not in modelo_data:
        raise KeyError(
            "El modelo serializado no contiene la clave 'modelo'."
        )

    modelo = modelo_data["modelo"]

    feature_cols = modelo_data.get(
        "feature_cols",
        config.FEATURE_COLUMNS,
    )

    feature_cols = list(
        feature_cols
    )

    if not feature_cols:
        raise ValueError(
            "La lista de features del modelo está vacía."
        )

    return modelo, feature_cols


# ============================================================
# PREDICCIÓN BINARIA
# ============================================================

def _predecir_scores_binarios(
    modelo: Any,
    matriz_features: pd.DataFrame,
) -> np.ndarray:
    """
    Obtiene un score para cada candidato.

    Soporta principalmente:

    - lightgbm.Booster
    - LGBMClassifier
    - Clasificadores compatibles con predict_proba

    Para un modelo binario, se utiliza la probabilidad de la
    clase positiva cuando predict_proba devuelve dos columnas.
    """
    if hasattr(modelo, "predict_proba"):
        prediccion = modelo.predict_proba(
            matriz_features
        )

        prediccion = np.asarray(
            prediccion,
            dtype=float,
        )

        if (
            prediccion.ndim == 2
            and prediccion.shape[1] >= 2
        ):
            scores = prediccion[:, 1]
        elif (
            prediccion.ndim == 2
            and prediccion.shape[1] == 1
        ):
            scores = prediccion[:, 0]
        else:
            scores = prediccion.reshape(-1)

    elif hasattr(modelo, "predict"):
        prediccion = modelo.predict(
            matriz_features
        )

        prediccion = np.asarray(
            prediccion,
            dtype=float,
        )

        # Un Booster binario devuelve normalmente un vector
        # con un score por fila.
        if (
            prediccion.ndim == 2
            and prediccion.shape[1] == 2
        ):
            scores = prediccion[:, 1]
        else:
            scores = prediccion.reshape(-1)

    else:
        raise TypeError(
            "El objeto cargado no implementa predict "
            "ni predict_proba."
        )

    if len(scores) != config.NUM_CLASES:
        raise ValueError(
            "El modelo debe devolver exactamente "
            f"{config.NUM_CLASES} scores, pero devolvió "
            f"{len(scores)}."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "El modelo produjo scores NaN o infinitos."
        )

    return scores.astype(float)


def _normalizar_scores(
    scores: np.ndarray,
) -> np.ndarray:
    """
    Normaliza los scores de los 100 candidatos para que sumen 1.

    Cuando todos los scores son cero o inválidos, utiliza una
    distribución uniforme de 1/100.
    """
    scores = np.asarray(
        scores,
        dtype=float,
    ).reshape(-1)

    if len(scores) != config.NUM_CLASES:
        raise ValueError(
            "La normalización requiere exactamente "
            f"{config.NUM_CLASES} scores."
        )

    # Los scores negativos no representan probabilidades.
    scores = np.clip(
        scores,
        0.0,
        None,
    )

    suma_scores = float(
        scores.sum()
    )

    if (
        not np.isfinite(suma_scores)
        or suma_scores <= config.EPSILON
    ):
        logger.warning(
            "Los scores no pudieron normalizarse. "
            "Se utilizará una distribución uniforme."
        )

        return np.full(
            config.NUM_CLASES,
            config.UNIFORM_PROBABILITY,
            dtype=float,
        )

    probabilidades = (
        scores / suma_scores
    )

    # Segunda normalización para reducir pequeñas diferencias
    # provocadas por precisión de punto flotante.
    probabilidades = (
        probabilidades
        / probabilidades.sum()
    )

    return probabilidades


# ============================================================
# PREDICCIÓN POR MOMENTO
# ============================================================

def predecir_momento(
    df_historico: pd.DataFrame,
    momento: str,
) -> dict[str, Any] | None:
    """
    Genera la predicción de los números 00 al 99 para un momento.

    Devuelve None cuando todavía no existe un modelo entrenado
    para el momento solicitado.
    """
    if momento not in config.MOMENTOS:
        raise ValueError(
            f"Momento inválido: {momento!r}."
        )

    df_historico = _validar_historico(
        df_historico
    )

    modelo_data = models.cargar_modelo_momento(
        momento
    )

    if modelo_data is None:
        logger.warning(
            "No hay modelo entrenado para '%s'.",
            momento,
        )

        return None

    modelo, feature_cols = (
        _extraer_componentes_modelo(
            modelo_data
        )
    )

    fecha_objetivo = _proxima_fecha_para_momento(
        df_historico=df_historico,
        momento=momento,
    )

    # Ahora se generan 100 filas, no una sola fila.
    df_candidatos = feat.construir_fila_prediccion(
        df_historico=df_historico,
        fecha_objetivo=fecha_objetivo,
        momento=momento,
    )

    columnas_faltantes = (
        set(feature_cols)
        - set(df_candidatos.columns)
    )

    if columnas_faltantes:
        raise ValueError(
            f"El modelo de {momento!r} requiere columnas "
            "que no están disponibles en la predicción: "
            f"{sorted(columnas_faltantes)}"
        )

    matriz_features = (
        df_candidatos[
            feature_cols
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    if matriz_features.isna().any(axis=None):
        cantidad_nan = int(
            matriz_features.isna().sum().sum()
        )

        logger.warning(
            "Las features de predicción para '%s' contienen "
            "%s valores faltantes. Se completarán con 0.",
            momento,
            cantidad_nan,
        )

        matriz_features = matriz_features.fillna(
            0
        )

    scores = _predecir_scores_binarios(
        modelo=modelo,
        matriz_features=matriz_features,
    )

    if config.NORMALIZE_CANDIDATE_SCORES:
        probabilidades = _normalizar_scores(
            scores
        )
    else:
        probabilidades = scores.copy()

    numeros_candidatos = (
        df_candidatos["numero_candidato"]
        .astype(int)
        .to_numpy()
    )

    if len(np.unique(numeros_candidatos)) != config.NUM_CLASES:
        raise ValueError(
            "Los candidatos de predicción deben contener "
            "exactamente los números únicos del 00 al 99."
        )

    ranking = pd.DataFrame(
        {
            "numero": numeros_candidatos,
            "score_modelo": scores,
            "probabilidad": probabilidades,
        }
    )

    ranking = ranking.sort_values(
        by=[
            "probabilidad",
            "numero",
        ],
        ascending=[
            False,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    ranking["rank"] = (
        np.arange(
            1,
            len(ranking) + 1,
        )
    )

    top_n = ranking.head(
        config.TOP_N_PREDICCION
    )

    probabilidades_completas = {
        f"{int(fila.numero):02d}": float(
            fila.probabilidad
        )
        for fila in ranking.itertuples(
            index=False
        )
    }

    resultado = {
        "momento": momento,
        "momento_label": (
            config.MOMENTO_LABEL[momento]
        ),
        "fecha_estimada": (
            fecha_objetivo.strftime("%Y-%m-%d")
        ),
        "fecha_hora_estimada": (
            fecha_objetivo.isoformat(
                timespec="minutes"
            )
        ),
        "hora_aproximada": (
            config.MOMENTO_HORA_APROX[momento]
        ),
        "top_numeros": [
            {
                "rank": int(fila.rank),
                "numero": int(fila.numero),
                "numero_formateado": (
                    f"{int(fila.numero):02d}"
                ),
                "probabilidad": float(
                    fila.probabilidad
                ),
                "score_modelo": float(
                    fila.score_modelo
                ),
            }
            for fila in top_n.itertuples(
                index=False
            )
        ],
        "probabilidades_completas": (
            probabilidades_completas
        ),
        "suma_probabilidades": float(
            probabilidades.sum()
        ),
        "cantidad_candidatos": int(
            len(ranking)
        ),
        "metodo": (
            "ranking_binario_normalizado"
        ),
        "generado_en": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    logger.info(
        "Predicción generada para %s, fecha %s. "
        "Primer candidato: %02d con %.6f.",
        momento,
        resultado["fecha_estimada"],
        int(top_n.iloc[0]["numero"]),
        float(top_n.iloc[0]["probabilidad"]),
    )

    return resultado


# ============================================================
# PREDICCIÓN DE TODOS LOS MOMENTOS
# ============================================================

def predecir_todos_los_momentos(
    df_historico: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """
    Genera predicciones para todos los momentos configurados.
    """
    df_historico = _validar_historico(
        df_historico
    )

    predicciones: dict[
        str,
        dict[str, Any],
    ] = {}

    for momento in config.MOMENTOS:
        try:
            prediccion = predecir_momento(
                df_historico=df_historico,
                momento=momento,
            )

            if prediccion is not None:
                predicciones[momento] = prediccion

        except Exception:
            logger.exception(
                "Error generando la predicción para '%s'.",
                momento,
            )

    return predicciones


# ============================================================
# GUARDADO SEGURO
# ============================================================

def _guardar_json_atomico(
    contenido: dict[str, Any],
    ruta: Path,
) -> None:
    """
    Guarda JSON mediante un archivo temporal.
    """
    ruta.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ruta_temporal = ruta.with_suffix(
        ruta.suffix + ".tmp"
    )

    try:
        with ruta_temporal.open(
            "w",
            encoding="utf-8",
        ) as archivo:
            json.dump(
                contenido,
                archivo,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        ruta_temporal.replace(
            ruta
        )

    except Exception:
        if ruta_temporal.exists():
            ruta_temporal.unlink()

        raise


def _guardar_csv_atomico(
    df: pd.DataFrame,
    ruta: Path,
) -> None:
    """
    Guarda CSV mediante un archivo temporal.
    """
    ruta.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ruta_temporal = ruta.with_suffix(
        ruta.suffix + ".tmp"
    )

    try:
        df.to_csv(
            ruta_temporal,
            index=False,
            encoding="utf-8-sig",
        )

        ruta_temporal.replace(
            ruta
        )

    except Exception:
        if ruta_temporal.exists():
            ruta_temporal.unlink()

        raise


def guardar_predicciones(
    predicciones: dict[str, dict[str, Any]],
) -> None:
    """
    Guarda las predicciones actuales en JSON y CSV.

    También actualiza el historial, evitando duplicados por:

    - momento
    - fecha_estimada
    - rank
    - numero
    """
    if not predicciones:
        logger.warning(
            "No existen predicciones para guardar."
        )

        return

    _guardar_json_atomico(
        contenido=predicciones,
        ruta=config.PREDICTIONS_JSON,
    )

    filas: list[dict[str, Any]] = []

    for momento, prediccion in predicciones.items():
        for item in prediccion["top_numeros"]:
            filas.append(
                {
                    "momento_codigo": momento,
                    "momento": (
                        prediccion["momento_label"]
                    ),
                    "fecha_estimada": (
                        prediccion["fecha_estimada"]
                    ),
                    "hora_aproximada": (
                        prediccion["hora_aproximada"]
                    ),
                    "rank": int(
                        item["rank"]
                    ),
                    "numero": int(
                        item["numero"]
                    ),
                    "numero_formateado": (
                        item["numero_formateado"]
                    ),
                    "probabilidad": float(
                        item["probabilidad"]
                    ),
                    "score_modelo": float(
                        item["score_modelo"]
                    ),
                    "generado_en": (
                        prediccion["generado_en"]
                    ),
                }
            )

    df_actual = pd.DataFrame(
        filas
    )

    df_actual = df_actual.sort_values(
        by=[
            "fecha_estimada",
            "momento_codigo",
            "rank",
        ],
        kind="stable",
    ).reset_index(drop=True)

    _guardar_csv_atomico(
        df=df_actual,
        ruta=config.PREDICTIONS_CSV,
    )

    # --------------------------------------------------------
    # Historial de predicciones
    # --------------------------------------------------------

    if config.HISTORIAL_PREDICCIONES_CSV.exists():
        try:
            historial_previo = pd.read_csv(
                config.HISTORIAL_PREDICCIONES_CSV,
                dtype={
                    "momento_codigo": "string",
                    "numero_formateado": "string",
                },
            )

        except Exception:
            logger.exception(
                "No fue posible leer el historial previo. "
                "Se conservarán únicamente las predicciones actuales."
            )

            historial_previo = pd.DataFrame()

        df_historial = pd.concat(
            [
                historial_previo,
                df_actual,
            ],
            ignore_index=True,
        )

    else:
        df_historial = df_actual.copy()

    columnas_deduplicacion = [
        "momento_codigo",
        "fecha_estimada",
        "rank",
        "numero",
    ]

    columnas_deduplicacion = [
        columna
        for columna in columnas_deduplicacion
        if columna in df_historial.columns
    ]

    if columnas_deduplicacion:
        df_historial = (
            df_historial
            .drop_duplicates(
                subset=columnas_deduplicacion,
                keep="last",
            )
        )

    columnas_orden = [
        columna
        for columna in [
            "fecha_estimada",
            "momento_codigo",
            "rank",
        ]
        if columna in df_historial.columns
    ]

    if columnas_orden:
        df_historial = (
            df_historial
            .sort_values(
                columnas_orden,
                kind="stable",
            )
        )

    df_historial = df_historial.reset_index(
        drop=True
    )

    _guardar_csv_atomico(
        df=df_historial,
        ruta=config.HISTORIAL_PREDICCIONES_CSV,
    )

    logger.info(
        "Predicciones guardadas en %s, %s y %s.",
        config.PREDICTIONS_JSON,
        config.PREDICTIONS_CSV,
        config.HISTORIAL_PREDICCIONES_CSV,
    )


# ============================================================
# EJECUCIÓN DIRECTA
# ============================================================

if __name__ == "__main__":
    from data_fetcher import cargar_historico_local

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    historico = cargar_historico_local()

    if historico.empty:
        raise SystemExit(
            "El histórico local está vacío. "         "Ejecuta primero data_fetcher.py."
        )

    predicciones_generadas = (
        predecir_todos_los_momentos(
            historico
        )
    )

    guardar_predicciones(
        predicciones_generadas
    )

    if not predicciones_generadas:
        print(
            "No se generaron predicciones. "
            "Verifica que existan modelos entrenados."
        )

    for _, prediccion in predicciones_generadas.items():
        print(
            f"\n{prediccion['momento_label']} "
            f"({prediccion['fecha_estimada']} "
            f"~{prediccion['hora_aproximada']}):"
        )

        for item in prediccion["top_numeros"]:
            print(
                f"  #{item['rank']:02d} "
                f"{item['numero']:02d} -> "
                f"{item['probabilidad'] * 100:.4f}%"
            )

        print(
            "  Suma de probabilidades: "
            f"{prediccion['suma_probabilidades']:.8f}"
        )