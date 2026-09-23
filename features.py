"""
features.py
-----------

Construye las variables predictivas del pipeline de Nuevos Tiempos.

Nueva unidad de análisis:

    1 fila = 1 número candidato dentro de 1 sorteo

Cada sorteo histórico genera 100 filas:

    candidato 00 -> target 0 o 1
    candidato 01 -> target 0 o 1
    ...
    candidato 99 -> target 0 o 1

Solamente el candidato correspondiente al número ganador recibe target = 1.

Prevención de fuga de información:

Las características del sorteo actual se calculan antes de incorporar
su resultado al historial. Por lo tanto, todas las frecuencias, tasas,
ventanas y rachas utilizan únicamente sorteos anteriores.
"""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

import config


logger = logging.getLogger("nt.features")


DIAS_SEMANA_ES = [
    "Lunes",
    "Martes",
    "Miércoles",
    "Jueves",
    "Viernes",
    "Sábado",
    "Domingo",
]


# Columnas de resultado.
# No deben utilizarse directamente como variables predictivas.
COLUMNAS_RESULTADO = [
    "numero_ganador",
    "megan_numero",
    "color_bolita",
    "descripcion_bolita",
]


# ============================================================
# VALIDACIÓN Y PREPARACIÓN DEL HISTÓRICO
# ============================================================

def _validar_historico(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Valida y ordena el histórico antes de generar características.

    Requisitos mínimos:
    - id_sorteo
    - fecha_sorteo
    - momento
    - numero_sorteo
    - numero_ganador
    """
    if df_raw is None or df_raw.empty:
        raise ValueError(
            "No se puede construir features porque el histórico está vacío."
        )

    columnas_requeridas = {
        "id_sorteo",
        "fecha_sorteo",
        "momento",
        "numero_sorteo",
        "numero_ganador",
    }

    columnas_faltantes = columnas_requeridas - set(df_raw.columns)

    if columnas_faltantes:
        raise ValueError(
            "Faltan columnas requeridas en el histórico: "
            f"{sorted(columnas_faltantes)}"
        )

    df = df_raw.copy()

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

    df["momento"] = (
        df["momento"]
        .astype("string")
        .str.strip()
    )

    df["momento_code"] = (
        df["momento"]
        .map(config.MOMENTO_CODE)
        .astype("Int64")
    )

    df["numero_sorteo"] = pd.to_numeric(
        df["numero_sorteo"],
        errors="coerce",
    ).astype("Int64")

    df["numero_ganador"] = pd.to_numeric(
        df["numero_ganador"],
        errors="coerce",
    ).astype("Int64")

    df = df.dropna(
        subset=[
            "id_sorteo",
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

    df = df[
        df["numero_ganador"].between(
            0,
            config.NUM_CLASES - 1,
            inclusive="both",
        )
    ].copy()

    df["momento_code"] = df["momento_code"].astype(int)
    df["numero_sorteo"] = df["numero_sorteo"].astype(int)
    df["numero_ganador"] = df["numero_ganador"].astype(int)

    df = df.drop_duplicates(
        subset=["id_sorteo"],
        keep="last",
    )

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
            "No quedaron sorteos válidos después de normalizar el histórico."
        )

    return df


# ============================================================
# VARIABLES TEMPORALES
# ============================================================

def _clasificar_periodo_mes(dia: int) -> str:
    """
    Clasifica el día del mes como inicio, quincena, fin o regular.
    """
    if dia <= config.INICIO_MES_DIA_FINAL:
        return "inicio"

    if (
        config.QUINCENA_DIA_INICIAL
        <= dia
        <= config.QUINCENA_DIA_FINAL
    ):
        return "quincena"

    if dia >= config.FIN_MES_DIA_INICIAL:
        return "fin"

    return "regular"


def _crear_variables_temporales(
    fecha: pd.Timestamp,
    momento: str,
) -> dict[str, Any]:
    """
    Genera las variables temporales (calendario, cíclicas y de momento)
    para un sorteo dado.
    """
    fecha = pd.Timestamp(fecha)

    day_of_week = int(fecha.dayofweek)
    dia_mes = int(fecha.day)
    mes = int(fecha.month)
    anio = int(fecha.year)
    dia_anio = int(fecha.dayofyear)

    hora_texto, minuto_texto = config.MOMENTO_HORA_APROX[momento].split(":")
    hora = int(hora_texto)
    minuto = int(minuto_texto)

    periodo_mes = _clasificar_periodo_mes(dia_mes)

    dias_en_anio = 366 if fecha.is_leap_year else 365

    return {
        "day_of_week": day_of_week,
        "dia_semana_nombre": DIAS_SEMANA_ES[day_of_week],
        "dia_mes": dia_mes,
        "mes": mes,
        "anio": anio,
        "dia_anio": dia_anio,
        "hora": hora,
        "minuto": minuto,
        "periodo_mes": periodo_mes,
        "es_inicio_mes": int(periodo_mes == "inicio"),
        "es_quincena": int(periodo_mes == "quincena"),
        "es_fin_mes": int(periodo_mes == "fin"),
        "es_fin_de_semana": int(day_of_week >= 5),
        "es_domingo": int(day_of_week == 6),
        "sin_day_of_week": float(np.sin(2 * np.pi * day_of_week / 7)),
        "cos_day_of_week": float(np.cos(2 * np.pi * day_of_week / 7)),
        "sin_day_of_year": float(np.sin(2 * np.pi * dia_anio / dias_en_anio)),
        "cos_day_of_year": float(np.cos(2 * np.pi * dia_anio / dias_en_anio)),
        "sin_month": float(np.sin(2 * np.pi * mes / 12)),
        "cos_month": float(np.cos(2 * np.pi * mes / 12)),
        "momento_code": int(config.MOMENTO_CODE[momento]),
    }


def _validar_dataset_expandido(
    df_features: pd.DataFrame,
) -> None:
    """
    Verifica las reglas estructurales del dataset expandido.
    """

    if df_features.empty:
        raise ValueError(
            "El dataset de candidatos quedó vacío."
        )

    columnas_faltantes = (
        set(columnas_features_modelo())
        - set(df_features.columns)
    )

    if columnas_faltantes:
        raise ValueError(
            "Faltan variables definidas en "
            "columnas_features_modelo(): "
            f"{sorted(columnas_faltantes)}"
        )

    target_column = getattr(
        config,
        "TARGET_COLUMN",
        "target",
    )

    if target_column not in df_features.columns:
        raise ValueError(
            "No existe la columna objetivo "
            f"{target_column!r}."
        )

    columnas_estructurales = {
        "id_sorteo",
        "numero_candidato",
        "fecha_sorteo",
        "momento",
    }

    columnas_estructurales_faltantes = (
        columnas_estructurales
        - set(df_features.columns)
    )

    if columnas_estructurales_faltantes:
        raise ValueError(
            "Faltan columnas estructurales: "
            f"{sorted(columnas_estructurales_faltantes)}"
        )

    filas_por_sorteo = (
        df_features
        .groupby("id_sorteo")
        .size()
    )

    sorteos_incompletos = filas_por_sorteo[
        filas_por_sorteo != config.NUM_CLASES
    ]

    if not sorteos_incompletos.empty:
        raise ValueError(
            "Existen sorteos que no tienen exactamente "
            f"{config.NUM_CLASES} candidatos. "
            "Ejemplos: "
            f"{sorteos_incompletos.head(10).to_dict()}"
        )

    positivos_por_sorteo = (
        df_features
        .groupby("id_sorteo")[target_column]
        .sum()
    )

    sorteos_target_invalido = positivos_por_sorteo[
        positivos_por_sorteo != 1
    ]

    if not sorteos_target_invalido.empty:
        raise ValueError(
            "Cada sorteo debe tener exactamente un target positivo. "
            "Ejemplos: "
            f"{sorteos_target_invalido.head(10).to_dict()}"
        )

    candidatos_unicos = (
        df_features
        .groupby("id_sorteo")["numero_candidato"]
        .nunique()
    )

    sorteos_candidatos_invalidos = candidatos_unicos[
        candidatos_unicos != config.NUM_CLASES
    ]

    if not sorteos_candidatos_invalidos.empty:
        raise ValueError(
            "Existen sorteos con candidatos repetidos o faltantes. "
            "Ejemplos: "
            f"{sorteos_candidatos_invalidos.head(10).to_dict()}"
        )

    duplicados = df_features.duplicated(
        subset=[
            "id_sorteo",
            "numero_candidato",
        ],
        keep=False,
    )

    if duplicados.any():
        ejemplos = (
            df_features.loc[
                duplicados,
                [
                    "id_sorteo",
                    "numero_candidato",
                ],
            ]
            .head(10)
            .to_dict(orient="records")
        )

        raise ValueError(
            "Se encontraron candidatos duplicados dentro "
            f"del mismo sorteo: {ejemplos}"
        )

# ============================================================
# CARACTERÍSTICAS DEL CANDIDATO
# ============================================================

def _crear_variables_candidato(
    numero_candidato: int,
) -> dict[str, int]:
    """
    Construye características numéricas del candidato 00 al 99.
    """
    numero_candidato = int(numero_candidato)

    decena = numero_candidato // 10
    unidad = numero_candidato % 10

    return {
        "numero_candidato": numero_candidato,
        "decena_candidato": decena,
        "unidad_candidato": unidad,
        "es_par_candidato": int(
            numero_candidato % 2 == 0
        ),
        "suma_digitos_candidato": decena + unidad,
    }


# ============================================================
# FUNCIONES DE APOYO PARA VENTANAS
# ============================================================

def _contar_apariciones_ventana(
    fechas_apariciones: list[pd.Timestamp],
    fecha_actual: pd.Timestamp,
    dias: int,
) -> int:
    """
    Cuenta apariciones dentro de una ventana de días calendario.

    La fecha actual nunca está incluida porque el resultado del
    sorteo actual todavía no ha sido incorporado al historial.
    """
    if not fechas_apariciones:
        return 0

    limite_inferior = (
        pd.Timestamp(fecha_actual)
        - pd.Timedelta(days=dias)
    )

    posicion = bisect_left(
        fechas_apariciones,
        limite_inferior,
    )

    return len(fechas_apariciones) - posicion


def _calcular_tasa(
    frecuencia: int,
    total_observaciones: int,
) -> float:
    """
    Calcula una tasa histórica de manera segura.
    """
    if total_observaciones <= 0:
        return 0.0

    return float(
        frecuencia / total_observaciones
    )


def _calcular_temperatura(
    apariciones_ventana: int,
    total_sorteos_ventana: int,
    tasa_global: float,
) -> float:
    """
    Compara la tasa reciente con la tasa histórica global.

    Interpretación aproximada:

    - Mayor que 1: frecuencia reciente superior al histórico.
    - Cercana a 1: comportamiento reciente similar al histórico.
    - Menor que 1: frecuencia reciente inferior al histórico.
    - Igual a 0: sin apariciones recientes.

    Cuando no existe suficiente información histórica, devuelve 0.
    """
    if total_sorteos_ventana <= 0:
        return 0.0

    tasa_reciente = (
        apariciones_ventana
        / total_sorteos_ventana
    )

    if tasa_global <= config.EPSILON:
        return 0.0

    return float(
        tasa_reciente / tasa_global
    )


# ============================================================
# ESTADO HISTÓRICO
# ============================================================

def _crear_estado_historico() -> dict[str, Any]:
    """
    Crea los acumuladores utilizados durante la construcción
    secuencial de las características.
    """
    return {
        "total_sorteos": 0,
        "frecuencia_global": Counter(),
        "frecuencia_dow": defaultdict(Counter),
        "frecuencia_momento": defaultdict(Counter),
        "frecuencia_dow_momento": defaultdict(Counter),
        "total_dow": Counter(),
        "total_momento": Counter(),
        "total_dow_momento": Counter(),
        "fechas_por_numero": defaultdict(list),
        "fechas_por_numero_momento": defaultdict(list),
        "ultimo_indice_por_numero": {},
        "fechas_todos_sorteos": [],
    }


def _actualizar_estado_historico(
    estado: dict[str, Any],
    numero_ganador: int,
    fecha_sorteo: pd.Timestamp,
    day_of_week: int,
    momento: str,
    indice_sorteo: int,
) -> None:
    """
    Incorpora un resultado al estado histórico.

    Esta función debe ejecutarse únicamente después de haber
    generado las características del sorteo actual.
    """
    numero_ganador = int(numero_ganador)
    fecha_sorteo = pd.Timestamp(fecha_sorteo)

    clave_dow_momento = (
        int(day_of_week),
        str(momento),
    )

    clave_numero_momento = (
        numero_ganador,
        str(momento),
    )

    estado["total_sorteos"] += 1

    estado["frecuencia_global"][
        numero_ganador
    ] += 1

    estado["frecuencia_dow"][
        int(day_of_week)
    ][numero_ganador] += 1

    estado["frecuencia_momento"][
        str(momento)
    ][numero_ganador] += 1

    estado["frecuencia_dow_momento"][
        clave_dow_momento
    ][numero_ganador] += 1

    estado["total_dow"][
        int(day_of_week)
    ] += 1

    estado["total_momento"][
        str(momento)
    ] += 1

    estado["total_dow_momento"][
        clave_dow_momento
    ] += 1

    estado["fechas_por_numero"][
        numero_ganador
    ].append(fecha_sorteo)

    estado["fechas_por_numero_momento"][
        clave_numero_momento
    ].append(fecha_sorteo)

    estado["ultimo_indice_por_numero"][
        numero_ganador
    ] = int(indice_sorteo)

    estado["fechas_todos_sorteos"].append(
        fecha_sorteo
    )


# ============================================================
# CONTEO DE SORTEOS EN VENTANAS
# ============================================================

def _contar_sorteos_en_ventana(
    fechas_sorteos: list[pd.Timestamp],
    fecha_actual: pd.Timestamp,
    dias: int,
) -> int:
    """
    Cuenta cuántos sorteos históricos ocurrieron dentro de una
    ventana de días calendario.
    """
    if not fechas_sorteos:
        return 0

    limite_inferior = (
        pd.Timestamp(fecha_actual)
        - pd.Timedelta(days=dias)
    )

    posicion = bisect_left(
        fechas_sorteos,
        limite_inferior,
    )

    return len(fechas_sorteos) - posicion


# ============================================================
# FEATURES HISTÓRICAS DE UN CANDIDATO
# ============================================================

def _crear_features_historicas_candidato(
    estado: dict[str, Any],
    numero_candidato: int,
    fecha_sorteo: pd.Timestamp,
    day_of_week: int,
    momento: str,
    indice_sorteo: int,
) -> dict[str, Any]:
    """
    Calcula frecuencias, tasas, ventanas, rachas y temperaturas
    para un número candidato usando exclusivamente el historial
    anterior al sorteo actual.
    """
    numero_candidato = int(numero_candidato)
    fecha_sorteo = pd.Timestamp(fecha_sorteo)

    clave_dow_momento = (
        int(day_of_week),
        str(momento),
    )

    clave_numero_momento = (
        numero_candidato,
        str(momento),
    )

    frecuencia_global = int(
        estado["frecuencia_global"].get(
            numero_candidato,
            0,
        )
    )

    frecuencia_dia_semana = int(
        estado["frecuencia_dow"][
            int(day_of_week)
        ].get(
            numero_candidato,
            0,
        )
    )

    frecuencia_momento = int(
        estado["frecuencia_momento"][
            str(momento)
        ].get(
            numero_candidato,
            0,
        )
    )

    frecuencia_dia_momento = int(
        estado["frecuencia_dow_momento"][
            clave_dow_momento
        ].get(
            numero_candidato,
            0,
        )
    )

    total_global = int(
        estado["total_sorteos"]
    )

    total_dia_semana = int(
        estado["total_dow"].get(
            int(day_of_week),
            0,
        )
    )

    total_momento = int(
        estado["total_momento"].get(
            str(momento),
            0,
        )
    )

    total_dia_momento = int(
        estado["total_dow_momento"].get(
            clave_dow_momento,
            0,
        )
    )

    tasa_global = _calcular_tasa(
        frecuencia_global,
        total_global,
    )

    tasa_dia_semana = _calcular_tasa(
        frecuencia_dia_semana,
        total_dia_semana,
    )

    tasa_momento = _calcular_tasa(
        frecuencia_momento,
        total_momento,
    )

    tasa_dia_momento = _calcular_tasa(
        frecuencia_dia_momento,
        total_dia_momento,
    )

    fechas_numero = estado[
        "fechas_por_numero"
    ].get(
        numero_candidato,
        [],
    )

    fechas_numero_momento = estado[
        "fechas_por_numero_momento"
    ].get(
        clave_numero_momento,
        [],
    )

    apariciones_ventana: dict[int, int] = {}
    total_sorteos_ventana: dict[int, int] = {}

    for dias in config.ROLLING_WINDOWS_DAYS:
        apariciones_ventana[dias] = (
            _contar_apariciones_ventana(
                fechas_apariciones=fechas_numero,
                fecha_actual=fecha_sorteo,
                dias=dias,
            )
        )

        total_sorteos_ventana[dias] = (
            _contar_sorteos_en_ventana(
                fechas_sorteos=estado[
                    "fechas_todos_sorteos"
                ],
                fecha_actual=fecha_sorteo,
                dias=dias,
            )
        )

    if fechas_numero:
        dias_desde_ultima_aparicion = max(
            int(
                (
                    fecha_sorteo
                    - fechas_numero[-1]
                ).days
            ),
            0,
        )
    else:
        dias_desde_ultima_aparicion = (
            config.DIAS_SIN_APARICION_DEFAULT
        )

    if fechas_numero_momento:
        dias_desde_ultima_aparicion_momento = max(
            int(
                (
                    fecha_sorteo
                    - fechas_numero_momento[-1]
                ).days
            ),
            0,
        )
    else:
        dias_desde_ultima_aparicion_momento = (
            config.DIAS_SIN_APARICION_DEFAULT
        )

    ultimo_indice = estado[
        "ultimo_indice_por_numero"
    ].get(numero_candidato)

    if ultimo_indice is None:
        sorteos_desde_ultima_aparicion = (
            config.SORTEOS_SIN_APARICION_DEFAULT
        )
    else:
        sorteos_desde_ultima_aparicion = max(
            int(indice_sorteo - ultimo_indice - 1),
            0,
        )

    fila = {
        "frecuencia_global": frecuencia_global,
        "frecuencia_dia_semana": frecuencia_dia_semana,
        "frecuencia_momento": frecuencia_momento,
        "frecuencia_dia_momento": frecuencia_dia_momento,
        "tasa_global": tasa_global,
        "tasa_dia_semana": tasa_dia_semana,
        "tasa_momento": tasa_momento,
        "tasa_dia_momento": tasa_dia_momento,
        "dias_desde_ultima_aparicion": (
            dias_desde_ultima_aparicion
        ),
        "sorteos_desde_ultima_aparicion": (
            sorteos_desde_ultima_aparicion
        ),
        "dias_desde_ultima_aparicion_momento": (
            dias_desde_ultima_aparicion_momento
        ),
    }

    for dias in config.ROLLING_WINDOWS_DAYS:
        fila[f"apariciones_{dias}d"] = int(
            apariciones_ventana[dias]
        )

    for dias in config.TEMPERATURE_WINDOWS_DAYS:
        fila[f"temperatura_{dias}d"] = (
            _calcular_temperatura(
                apariciones_ventana=(
                    apariciones_ventana[dias]
                ),
                total_sorteos_ventana=(
                    total_sorteos_ventana[dias]
                ),
                tasa_global=tasa_global,
            )
        )

    return fila


# ============================================================
# CONSTRUCCIÓN DEL DATASET DE CANDIDATOS
# ============================================================

def construir_features(
    df_raw: pd.DataFrame,
    guardar: bool = False,
) -> pd.DataFrame:
    """
    Expande el histórico a 100 candidatos por sorteo.

    Parameters
    ----------
    df_raw:
        Histórico normalizado generado por data_fetcher.py.

    guardar:
        Cuando es True, guarda el dataset expandido en
        config.CANDIDATE_FEATURES_PATH.

    Returns
    -------
    pd.DataFrame:
        Dataset con 100 filas por cada sorteo histórico.
    """
    df = _validar_historico(df_raw)

    estado = _crear_estado_historico()
    filas: list[dict[str, Any]] = []

    total_sorteos = len(df)

    logger.info(
        "Construyendo dataset de candidatos para %s sorteos.",
        total_sorteos,
    )

    for indice_sorteo, sorteo in df.iterrows():
        fecha_sorteo = pd.Timestamp(
            sorteo["fecha_sorteo"]
        )

        momento = str(
            sorteo["momento"]
        )

        numero_ganador = int(
            sorteo["numero_ganador"]
        )

        variables_temporales = (
            _crear_variables_temporales(
                fecha=fecha_sorteo,
                momento=momento,
            )
        )

        day_of_week = int(
            variables_temporales["day_of_week"]
        )

        for numero_candidato in config.NUMEROS_CANDIDATOS:
            fila = {
                "id_sorteo": str(
                    sorteo["id_sorteo"]
                ),
                "numero_sorteo": int(
                    sorteo["numero_sorteo"]
                ),
                "fecha_sorteo": fecha_sorteo,
                "momento": momento,
                "numero_ganador": numero_ganador,
                "target": int(
                    numero_candidato
                    == numero_ganador
                ),
            }

            fila.update(
                variables_temporales
            )

            fila.update(
                _crear_variables_candidato(
                    numero_candidato
                )
            )

            fila.update(
                _crear_features_historicas_candidato(
                    estado=estado,
                    numero_candidato=numero_candidato,
                    fecha_sorteo=fecha_sorteo,
                    day_of_week=day_of_week,
                    momento=momento,
                    indice_sorteo=indice_sorteo,
                )
            )

            filas.append(fila)

        # El resultado actual se agrega únicamente después de
        # generar las 100 filas candidatas.
        _actualizar_estado_historico(
            estado=estado,
            numero_ganador=numero_ganador,
            fecha_sorteo=fecha_sorteo,
            day_of_week=day_of_week,
            momento=momento,
            indice_sorteo=indice_sorteo,
        )

    df_features = pd.DataFrame(filas)

    df_features = df_features.sort_values(
        by=[
            "fecha_sorteo",
            "momento_code",
            "numero_sorteo",
            "numero_candidato",
        ],
        kind="stable",
    ).reset_index(drop=True)

    _validar_dataset_expandido(
        df_features
    )

    if guardar:
        guardar_features(
            df_features
        )

    logger.info(
        "Dataset construido: %s sorteos, %s filas candidatas.",
        df_features["id_sorteo"].nunique(),
        len(df_features),
    )

    return df_features


# Nombre alternativo más explícito.
construir_dataset_candidatos = construir_features


# ============================================================
# ALMACENAMIENTO DEL DATASET
# ============================================================

def guardar_features(
    df_features: pd.DataFrame,
) -> None:
    """
    Guarda el dataset expandido en formato Parquet.
    """
    _validar_dataset_expandido(
        df_features
    )

    config.CANDIDATE_FEATURES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporal_path = config.CANDIDATE_FEATURES_PATH.with_suffix(
        ".parquet.tmp"
    )

    try:
        df_features.to_parquet(
            temporal_path,
            index=False,
        )

        temporal_path.replace(
            config.CANDIDATE_FEATURES_PATH
        )

        logger.info(
            "Features guardadas en %s.",
            config.CANDIDATE_FEATURES_PATH,
        )

    except Exception:
        if temporal_path.exists():
            temporal_path.unlink()

        logger.exception(
            "No fue posible guardar las features."
        )

        raise


def cargar_features() -> pd.DataFrame:
    """
    Carga el dataset expandido previamente generado.
    """
    if not config.CANDIDATE_FEATURES_PATH.exists():
        raise FileNotFoundError(
            "No existe el archivo de features: "
            f"{config.CANDIDATE_FEATURES_PATH}"
        )

    df_features = pd.read_parquet(
        config.CANDIDATE_FEATURES_PATH
    )

    _validar_dataset_expandido(
        df_features
    )

    return df_features


# ============================================================
# LISTA OFICIAL DE FEATURES
# ============================================================

def columnas_features_modelo() -> list[str]:
    """
    Devuelve las variables predictivas utilizadas por el modelo.

    Esta lista debe contener únicamente información disponible antes
    del resultado del sorteo. No debe incluir target, numero_ganador,
    color_bolita ni otras variables conocidas después del sorteo.
    """

    return [
        # Variables temporales
        "day_of_week",
        "dia_mes",
        "mes",
        "anio",
        "dia_anio",
        "hora",
        "minuto",
        "es_inicio_mes",
        "es_quincena",
        "es_fin_mes",
        "es_fin_de_semana",
        "es_domingo",
        "sin_day_of_week",
        "cos_day_of_week",
        "sin_day_of_year",
        "cos_day_of_year",
        "sin_month",
        "cos_month",

        # Momento del sorteo
        "momento_code",

        # Características del número candidato
        "numero_candidato",
        "decena_candidato",
        "unidad_candidato",
        "es_par_candidato",
        "suma_digitos_candidato",

        # Frecuencias históricas acumuladas
        "frecuencia_global",
        "frecuencia_dia_semana",
        "frecuencia_momento",
        "frecuencia_dia_momento",

        # Tasas históricas
        "tasa_global",
        "tasa_dia_semana",
        "tasa_momento",
        "tasa_dia_momento",

        # Apariciones en ventanas temporales
        "apariciones_7d",
        "apariciones_15d",
        "apariciones_30d",
        "apariciones_60d",
        "apariciones_90d",

        # Rachas
        "dias_desde_ultima_aparicion",
        "sorteos_desde_ultima_aparicion",
        "dias_desde_ultima_aparicion_momento",

        # Temperatura relativa
        "temperatura_7d",
        "temperatura_15d",
        "temperatura_30d",
    ]


# ============================================================
# ESTADO A PARTIR DEL HISTÓRICO
# ============================================================

def _reconstruir_estado_desde_historico(
    df_raw: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Reconstruye los acumuladores utilizando todos los sorteos
    históricos entregados.
    """
    df = _validar_historico(df_raw)

    estado = _crear_estado_historico()

    for indice_sorteo, sorteo in df.iterrows():
        fecha_sorteo = pd.Timestamp(
            sorteo["fecha_sorteo"]
        )

        momento = str(
            sorteo["momento"]
        )

        day_of_week = int(
            fecha_sorteo.dayofweek
        )

        _actualizar_estado_historico(
            estado=estado,
            numero_ganador=int(
                sorteo["numero_ganador"]
            ),
            fecha_sorteo=fecha_sorteo,
            day_of_week=day_of_week,
            momento=momento,
            indice_sorteo=indice_sorteo,
        )

    return estado, df


# ============================================================
# CANDIDATOS PARA UNA PREDICCIÓN FUTURA
# ============================================================

def construir_fila_prediccion(
    df_historico: pd.DataFrame,
    fecha_objetivo: pd.Timestamp,
    momento: str,
) -> pd.DataFrame:
    """
    Construye las 100 filas candidatas para un sorteo futuro.

    A diferencia de la implementación anterior, esta función
    no devuelve una sola fila. Devuelve una fila para cada
    número candidato del 00 al 99.

    El DataFrame retornado contiene:
    - numero_candidato
    - todas las columnas de config.FEATURE_COLUMNS

    El target no se incluye porque el resultado futuro todavía
    no es conocido.
    """
    if momento not in config.MOMENTOS:
        raise ValueError(
            f"Momento inválido: {momento!r}. "
            f"Valores permitidos: {config.MOMENTOS}"
        )

    fecha_objetivo = pd.Timestamp(
        fecha_objetivo
    )

    estado, df_ordenado = (
        _reconstruir_estado_desde_historico(
            df_historico
        )
    )

    variables_temporales = (
        _crear_variables_temporales(
            fecha=fecha_objetivo,
            momento=momento,
        )
    )

    day_of_week = int(
        variables_temporales["day_of_week"]
    )

    indice_futuro = len(
        df_ordenado
    )

    filas: list[dict[str, Any]] = []

    for numero_candidato in config.NUMEROS_CANDIDATOS:
        fila: dict[str, Any] = {}

        fila.update(
            variables_temporales
        )

        fila.update(
            _crear_variables_candidato(
                numero_candidato
            )
        )

        fila.update(
            _crear_features_historicas_candidato(
                estado=estado,
                numero_candidato=numero_candidato,
                fecha_sorteo=fecha_objetivo,
                day_of_week=day_of_week,
                momento=momento,
                indice_sorteo=indice_futuro,
            )
        )

        filas.append(fila)

    df_prediccion = pd.DataFrame(
        filas
    )

    columnas_salida = list(
        dict.fromkeys(
            [
                "numero_candidato",
                *config.FEATURE_COLUMNS,
            ]
        )
    )

    columnas_faltantes = (
        set(config.FEATURE_COLUMNS)
        - set(df_prediccion.columns)
    )

    if columnas_faltantes:
        raise ValueError(
            "No fue posible construir todas las features "
            f"para predicción: {sorted(columnas_faltantes)}"
        )

    df_prediccion = (
        df_prediccion[
            columnas_salida
        ]
        .sort_values(
            "numero_candidato"
        )
        .reset_index(drop=True)
    )

    if len(df_prediccion) != config.NUM_CLASES:
        raise ValueError(
            "La predicción debe contener exactamente "
            f"{config.NUM_CLASES} candidatos."
        )

    return df_prediccion