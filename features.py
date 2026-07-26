"""
features.py
------------
Construye las variables (features) usadas tanto para el modelo predictivo
como para el análisis de correlación.

Se distingue explícitamente entre:
  - Variables PREDICTIVAS: conocidas ANTES de que ocurra el sorteo
    (fecha, hora, día de la semana, lags de sorteos previos, frecuencias).
  - Variables de RESULTADO: solo se conocen al momento del sorteo
    (numero_ganador, color_bolita, descripcion_bolita, megan_numero).
    Estas NUNCA se usan como input del modelo (evita fuga de información /
    "leakage"), pero sí se usan en el módulo de correlaciones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DIAS_SEMANA_ES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

MOMENTO_MAP = {"manana": 0, "mediaTarde": 1, "tarde": 2}

# Columnas de resultado (NO usar como input del modelo)
COLUMNAS_RESULTADO = ["numero_ganador", "megan_numero", "color_bolita", "descripcion_bolita"]


def _agregar_calendario(df: pd.DataFrame) -> pd.DataFrame:
    f = df["fecha_sorteo"]
    df["anio"] = f.dt.year
    df["mes"] = f.dt.month
    df["dia_mes"] = f.dt.day
    df["dia_anio"] = f.dt.dayofyear
    df["hora"] = f.dt.hour
    df["minuto"] = f.dt.minute
    df["day_of_week"] = f.dt.dayofweek  # 0=Lunes ... 6=Domingo
    df["dia_semana_nombre"] = df["day_of_week"].map(lambda i: DIAS_SEMANA_ES[i])
    df["es_fin_de_semana"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["es_domingo"] = (df["day_of_week"] == 6).astype(int)
    df["es_quincena"] = df["dia_mes"].isin([15, 30, 31, 1]).astype(int)  # días de pago comunes en CR

    # Codificación cíclica (evita que el modelo trate el 6 y el 0 como "lejanos")
    df["sin_day_of_week"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["cos_day_of_week"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["sin_day_of_year"] = np.sin(2 * np.pi * df["dia_anio"] / 365.25)
    df["cos_day_of_year"] = np.cos(2 * np.pi * df["dia_anio"] / 365.25)
    df["sin_month"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * df["mes"] / 12.0)
    return df


def _agregar_momento(df: pd.DataFrame) -> pd.DataFrame:
    df["momento_code"] = df["momento"].map(MOMENTO_MAP).fillna(0).astype(int)
    return df


def _agregar_lags_y_frecuencias(df: pd.DataFrame) -> pd.DataFrame:
    """Lags cruzados (todos los momentos) y lags dentro del mismo momento,
    más frecuencias móviles de repetición del número."""
    df = df.sort_values("fecha_sorteo").reset_index(drop=True)

    # --- Lags globales (cronológicos, sin importar el momento) ---
    for k in (1, 2, 3):
        df[f"lag_{k}"] = df["numero_ganador"].shift(k)

    df["lag_1_es_par"] = (df["lag_1"] % 2 == 0).astype("float")
    df["lag_1_decena"] = (df["lag_1"] // 10)
    df["lag_1_unidad"] = (df["lag_1"] % 10)
    df["lag_1_suma_digitos"] = df["lag_1_decena"] + df["lag_1_unidad"]

    # --- Lags dentro del mismo momento (Mañana con Mañana, etc.) ---
    for k in (1, 2, 3):
        df[f"lag_same_momento_{k}"] = df.groupby("momento_code")["numero_ganador"].shift(k)

    # --- Lags dentro del mismo día de la semana (todos los lunes entre sí, etc.) ---
    df["lag_same_dow_1"] = df.groupby("day_of_week")["numero_ganador"].shift(1)

    # --- Frecuencia móvil: cuántas veces salió el ÚLTIMO número ganador
    #     en las N jugadas anteriores (proxy de "número caliente/frío") ---
    def freq_rolling(serie: pd.Series, ventana: int) -> pd.Series:
        return serie.rolling(window=ventana, closed="left").apply(
            lambda x: (x == x.iloc[-1]).sum() if len(x) > 0 else 0, raw=False
        )

    df["freq_10"] = freq_rolling(df["numero_ganador"], 10)
    df["freq_30"] = freq_rolling(df["numero_ganador"], 30)
    df["freq_same_momento_10"] = df.groupby("momento_code")["numero_ganador"].transform(
        lambda s: freq_rolling(s, 10)
    )

    # --- Racha: sorteos desde la última vez que salió el número del lag_1 ---
    df["dias_desde_ultimo_lag1"] = df.groupby("lag_1").cumcount()

    return df


def construir_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Pipeline completo: recibe el histórico crudo y devuelve el dataframe con
    todas las variables predictivas + de resultado, ordenado cronológicamente."""
    df = df_raw.copy()
    df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
    df = df.sort_values("fecha_sorteo").reset_index(drop=True)

    df = _agregar_calendario(df)
    df = _agregar_momento(df)
    df = _agregar_lags_y_frecuencias(df)
    return df


def columnas_features_modelo() -> list[str]:
    """Lista de columnas PREDICTIVAS (sin fuga de información) para el modelo."""
    return [
        "day_of_week", "dia_mes", "dia_anio", "mes", "anio", "hora", "minuto",
        "es_fin_de_semana", "es_domingo", "es_quincena",
        "sin_day_of_week", "cos_day_of_week",
        "sin_day_of_year", "cos_day_of_year",
        "sin_month", "cos_month",
        "momento_code",
        "lag_1", "lag_2", "lag_3",
        "lag_1_es_par", "lag_1_decena", "lag_1_unidad", "lag_1_suma_digitos",
        "lag_same_momento_1", "lag_same_momento_2", "lag_same_momento_3",
        "lag_same_dow_1",
        "freq_10", "freq_30", "freq_same_momento_10",
        "dias_desde_ultimo_lag1",
    ]


def construir_fila_prediccion(df_features: pd.DataFrame, fecha_objetivo: pd.Timestamp, momento: str) -> pd.DataFrame:
    """Construye la fila de features para un sorteo FUTURO (fecha y momento conocidos
    de antemano por el calendario oficial), usando los últimos valores reales
    disponibles como lags."""
    ultimo_global = df_features.iloc[-1]
    momento_code = MOMENTO_MAP[momento]

    df_momento = df_features[df_features["momento_code"] == momento_code]
    df_dow = df_features[df_features["day_of_week"] == fecha_objetivo.dayofweek]

    fila = {
        "day_of_week": fecha_objetivo.dayofweek,
        "dia_mes": fecha_objetivo.day,
        "dia_anio": fecha_objetivo.dayofyear,
        "mes": fecha_objetivo.month,
        "anio": fecha_objetivo.year,
        "hora": fecha_objetivo.hour,
        "minuto": fecha_objetivo.minute,
        "es_fin_de_semana": int(fecha_objetivo.dayofweek in (5, 6)),
        "es_domingo": int(fecha_objetivo.dayofweek == 6),
        "es_quincena": int(fecha_objetivo.day in (1, 15, 30, 31)),
        "sin_day_of_week": np.sin(2 * np.pi * fecha_objetivo.dayofweek / 7.0),
        "cos_day_of_week": np.cos(2 * np.pi * fecha_objetivo.dayofweek / 7.0),
        "sin_day_of_year": np.sin(2 * np.pi * fecha_objetivo.dayofyear / 365.25),
        "cos_day_of_year": np.cos(2 * np.pi * fecha_objetivo.dayofyear / 365.25),
        "sin_month": np.sin(2 * np.pi * fecha_objetivo.month / 12.0),
        "cos_month": np.cos(2 * np.pi * fecha_objetivo.month / 12.0),
        "momento_code": momento_code,
        "lag_1": ultimo_global["numero_ganador"],
        "lag_2": ultimo_global["lag_1"],
        "lag_3": ultimo_global["lag_2"],
        "lag_1_es_par": float(ultimo_global["numero_ganador"] % 2 == 0),
        "lag_1_decena": ultimo_global["numero_ganador"] // 10,
        "lag_1_unidad": ultimo_global["numero_ganador"] % 10,
        "lag_1_suma_digitos": (ultimo_global["numero_ganador"] // 10) + (ultimo_global["numero_ganador"] % 10),
        "lag_same_momento_1": df_momento["numero_ganador"].iloc[-1] if len(df_momento) >= 1 else np.nan,
        "lag_same_momento_2": df_momento["numero_ganador"].iloc[-2] if len(df_momento) >= 2 else np.nan,
        "lag_same_momento_3": df_momento["numero_ganador"].iloc[-3] if len(df_momento) >= 3 else np.nan,
        "lag_same_dow_1": df_dow["numero_ganador"].iloc[-1] if len(df_dow) >= 1 else np.nan,
        "freq_10": ultimo_global["freq_10"],
        "freq_30": ultimo_global["freq_30"],
        "freq_same_momento_10": df_momento["freq_same_momento_10"].iloc[-1] if len(df_momento) >= 1 else 0,
        "dias_desde_ultimo_lag1": 0,
    }
    return pd.DataFrame([fila])[columnas_features_modelo()]
