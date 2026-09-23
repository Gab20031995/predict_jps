"""
correlations.py
---------------
Análisis exploratorio de relaciones estadísticas para la arquitectura
de candidatos del proyecto Nuevos Tiempos.

La tabla generada por features.py contiene:

    1 sorteo = 100 filas
    1 fila = 1 número candidato
    target = 1 para el número ganador
    target = 0 para los otros 99 números

Este módulo diferencia entre dos niveles de análisis:

1. Nivel candidato:
   Analiza la relación entre características históricas de cada candidato
   y la variable objetivo binaria target.

2. Nivel sorteo:
   Conserva únicamente la fila ganadora de cada sorteo para analizar la
   distribución del número ganador por día, mes, momento y fecha.

Los resultados son exploratorios. En un sorteo aleatorio es esperable que
la mayoría de asociaciones sean débiles o no significativas.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import config


logger = logging.getLogger("nt.correlations")


VARIABLES_NUMERICAS_CANDIDATO = [
    "target",
    "numero_candidato",
    "decena_candidato",
    "unidad_candidato",
    "es_par_candidato",
    "suma_digitos_candidato",
    "day_of_week",
    "dia_mes",
    "dia_anio",
    "mes",
    "anio",
    "hora",
    "minuto",
    "momento_code",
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
    "frecuencia_global",
    "frecuencia_dia_semana",
    "frecuencia_momento",
    "frecuencia_dia_momento",
    "tasa_global",
    "tasa_dia_semana",
    "tasa_momento",
    "tasa_dia_momento",
    "apariciones_7d",
    "apariciones_15d",
    "apariciones_30d",
    "apariciones_60d",
    "apariciones_90d",
    "dias_desde_ultima_aparicion",
    "sorteos_desde_ultima_aparicion",
    "dias_desde_ultima_aparicion_momento",
    "temperatura_7d",
    "temperatura_15d",
    "temperatura_30d",
]


VARIABLES_CATEGORICAS_CANDIDATO = [
    "momento",
    "dia_semana_nombre",
    "periodo_mes",
]


VARIABLES_CATEGORICAS_SORTEO = [
    "momento",
    "dia_semana_nombre",
    "periodo_mes",
    "color_bolita",
    "descripcion_bolita",
]


COMPONENTES_FECHA = [
    "dia_mes",
    "mes",
    "anio",
    "hora",
    "minuto",
    "day_of_week",
]


COLUMNAS_REQUERIDAS = [
    "id_sorteo",
    "fecha_sorteo",
    "momento",
    "numero_candidato",
    "target",
]


def _validar_dataframe(df_features: pd.DataFrame) -> None:
    """
    Verifica que el DataFrame corresponda a la arquitectura expandida
    de candidatos.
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
            "Faltan columnas requeridas para el análisis: "
            f"{columnas_faltantes}. "
            "Primero debes generar la tabla expandida desde features.py."
        )


def _obtener_sorteos_ganadores(
    df_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Obtiene una sola fila por sorteo utilizando el candidato ganador.

    La columna numero_candidato de la fila target=1 se renombra como
    numero_ganador.
    """

    _validar_dataframe(df_features)

    ganadores = df_features[
        df_features["target"].astype(int) == 1
    ].copy()

    if ganadores.empty:
        raise ValueError(
            "No se encontraron filas con target igual a 1."
        )

    positivos_por_sorteo = ganadores.groupby(
        "id_sorteo"
    ).size()

    sorteos_invalidos = positivos_por_sorteo[
        positivos_por_sorteo != 1
    ]

    if not sorteos_invalidos.empty:
        raise ValueError(
            "Cada sorteo debe tener exactamente una fila ganadora. "
            f"Sorteos inválidos: {sorteos_invalidos.head(10).to_dict()}"
        )

    ganadores["numero_ganador"] = ganadores[
        "numero_candidato"
    ].astype(int)

    ganadores["fecha_sorteo"] = pd.to_datetime(
        ganadores["fecha_sorteo"],
        errors="coerce",
    )

    ganadores = (
        ganadores
        .drop_duplicates(
            subset=["id_sorteo"],
            keep="first",
        )
        .sort_values(
            ["fecha_sorteo", "id_sorteo"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    return ganadores


def _cramers_v(
    x: pd.Series,
    y: pd.Series,
) -> float:
    """
    Calcula Cramér's V entre dos variables categóricas.

    Resultado:
        0 representa ausencia de asociación.
        1 representa asociación máxima.
    """

    datos = pd.DataFrame(
        {
            "x": x,
            "y": y,
        }
    ).dropna()

    if datos.empty:
        return np.nan

    tabla = pd.crosstab(
        datos["x"],
        datos["y"],
    )

    if (
        tabla.size == 0
        or tabla.shape[0] < 2
        or tabla.shape[1] < 2
    ):
        return np.nan

    try:
        chi2 = stats.chi2_contingency(
            tabla,
            correction=False,
        )[0]
    except ValueError:
        return np.nan

    n = tabla.to_numpy().sum()

    if n <= 1:
        return np.nan

    filas, columnas = tabla.shape

    phi2 = chi2 / n

    # Corrección de sesgo de Bergsma.
    phi2_corregido = max(
        0.0,
        phi2
        - (
            (columnas - 1)
            * (filas - 1)
        )
        / (n - 1),
    )

    filas_corregidas = filas - (
        (filas - 1) ** 2
    ) / (n - 1)

    columnas_corregidas = columnas - (
        (columnas - 1) ** 2
    ) / (n - 1)

    denominador = min(
        columnas_corregidas - 1,
        filas_corregidas - 1,
    )

    if denominador <= 0:
        return np.nan

    return float(
        np.sqrt(
            phi2_corregido / denominador
        )
    )


def matriz_correlacion_numerica(
    df: pd.DataFrame,
    metodo: str = "pearson",
) -> pd.DataFrame:
    """
    Calcula la matriz de correlación entre las variables numéricas
    disponibles en la tabla de candidatos.
    """

    if metodo not in {"pearson", "spearman"}:
        raise ValueError(
            "El método debe ser 'pearson' o 'spearman'."
        )

    columnas = [
        columna
        for columna in VARIABLES_NUMERICAS_CANDIDATO
        if columna in df.columns
    ]

    if not columnas:
        return pd.DataFrame()

    datos = df[columnas].copy()

    for columna in columnas:
        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="coerce",
        )

    columnas_validas = [
        columna
        for columna in columnas
        if datos[columna].notna().sum() > 1
        and datos[columna].nunique(dropna=True) > 1
    ]

    if not columnas_validas:
        return pd.DataFrame()

    return datos[columnas_validas].corr(
        method=metodo
    )


def correlacion_features_vs_target(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula Pearson y Spearman de cada característica numérica contra
    el target binario.

    Pearson con un target binario equivale conceptualmente a una
    correlación punto-biserial.
    """

    if "target" not in df.columns:
        return pd.DataFrame()

    target = pd.to_numeric(
        df["target"],
        errors="coerce",
    )

    filas = []

    for columna in VARIABLES_NUMERICAS_CANDIDATO:
        if columna == "target":
            continue

        if columna not in df.columns:
            continue

        valores = pd.to_numeric(
            df[columna],
            errors="coerce",
        )

        datos = pd.DataFrame(
            {
                "feature": valores,
                "target": target,
            }
        ).dropna()

        if (
            len(datos) < 3
            or datos["feature"].nunique() < 2
            or datos["target"].nunique() < 2
        ):
            pearson = np.nan
            spearman = np.nan
            p_value_punto_biserial = np.nan
        else:
            pearson = datos["feature"].corr(
                datos["target"],
                method="pearson",
            )

            spearman = datos["feature"].corr(
                datos["target"],
                method="spearman",
            )

            try:
                _, p_value_punto_biserial = (
                    stats.pointbiserialr(
                        datos["target"],
                        datos["feature"],
                    )
                )
            except ValueError:
                p_value_punto_biserial = np.nan

        filas.append(
            {
                "variable": columna,
                "pearson_vs_target": (
                    float(pearson)
                    if pd.notna(pearson)
                    else None
                ),
                "spearman_vs_target": (
                    float(spearman)
                    if pd.notna(spearman)
                    else None
                ),
                "p_value_punto_biserial": (
                    float(p_value_punto_biserial)
                    if pd.notna(
                        p_value_punto_biserial
                    )
                    else None
                ),
                "valor_absoluto_pearson": (
                    float(abs(pearson))
                    if pd.notna(pearson)
                    else None
                ),
            }
        )

    resultado = pd.DataFrame(filas)

    if resultado.empty:
        return resultado

    return resultado.sort_values(
        "valor_absoluto_pearson",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)


def matriz_asociacion_categorica(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula Cramér's V entre las variables categóricas disponibles.
    """

    columnas = [
        columna
        for columna in VARIABLES_CATEGORICAS_CANDIDATO
        if columna in df.columns
    ]

    if not columnas:
        return pd.DataFrame()

    resultado = pd.DataFrame(
        index=columnas,
        columns=columnas,
        dtype=float,
    )

    for columna_a in columnas:
        for columna_b in columnas:
            if columna_a == columna_b:
                resultado.loc[
                    columna_a,
                    columna_b,
                ] = 1.0
            else:
                resultado.loc[
                    columna_a,
                    columna_b,
                ] = _cramers_v(
                    df[columna_a],
                    df[columna_b],
                )

    return resultado


def asociacion_categorica_vs_target(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula Cramér's V entre las variables categóricas y el target binario.
    """

    if "target" not in df.columns:
        return pd.DataFrame()

    filas = []

    for columna in VARIABLES_CATEGORICAS_CANDIDATO:
        if columna not in df.columns:
            continue

        valor = _cramers_v(
            df[columna],
            df["target"].astype(str),
        )

        filas.append(
            {
                "variable": columna,
                "cramers_v_vs_target": (
                    float(valor)
                    if pd.notna(valor)
                    else None
                ),
            }
        )

    resultado = pd.DataFrame(filas)

    if resultado.empty:
        return resultado

    return resultado.sort_values(
        "cramers_v_vs_target",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)


def asociacion_categorica_vs_numero(
    df_sorteos: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula Cramér's V entre cada variable categórica del sorteo y la
    decena del número ganador.

    Las decenas se agrupan así:

        00-09
        10-19
        ...
        90-99
    """

    if "numero_ganador" not in df_sorteos.columns:
        return pd.DataFrame()

    datos = df_sorteos.copy()

    datos["decena_ganadora"] = (
        datos["numero_ganador"] // 10
    ).astype(int).astype(str)

    filas = []

    for columna in VARIABLES_CATEGORICAS_SORTEO:
        if columna not in datos.columns:
            continue

        valor = _cramers_v(
            datos[columna],
            datos["decena_ganadora"],
        )

        filas.append(
            {
                "variable": columna,
                "cramers_v_vs_decena_numero_ganador": (
                    float(valor)
                    if pd.notna(valor)
                    else None
                ),
            }
        )

    resultado = pd.DataFrame(filas)

    if resultado.empty:
        return resultado

    return resultado.sort_values(
        "cramers_v_vs_decena_numero_ganador",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)


def correlacion_por_dia_semana(
    df_sorteos: pd.DataFrame,
) -> dict[str, Any]:
    """
    Compara la distribución del número ganador entre los días de la semana.

    Este análisis usa una sola fila ganadora por sorteo.
    """

    from features import DIAS_SEMANA_ES

    if "dia_semana_nombre" not in df_sorteos.columns:
        raise ValueError(
            "No existe la columna dia_semana_nombre."
        )

    resumen = (
        df_sorteos
        .groupby(
            "dia_semana_nombre",
            observed=False,
        )["numero_ganador"]
        .agg(
            count="count",
            mean="mean",
            std="std",
            median="median",
            minimo="min",
            maximo="max",
        )
        .reindex(DIAS_SEMANA_ES)
    )

    top_por_dia = {}

    for dia in DIAS_SEMANA_ES:
        numeros = df_sorteos.loc[
            df_sorteos["dia_semana_nombre"] == dia,
            "numero_ganador",
        ]

        conteos = numeros.value_counts().head(5)

        top_por_dia[dia] = {
            str(int(numero)): int(cantidad)
            for numero, cantidad in conteos.items()
        }

    grupos = []

    for dia in DIAS_SEMANA_ES:
        grupo = df_sorteos.loc[
            df_sorteos["dia_semana_nombre"] == dia,
            "numero_ganador",
        ].dropna().to_numpy()

        if len(grupo) > 0:
            grupos.append(grupo)

    h_stat = np.nan
    p_value = np.nan

    if len(grupos) >= 2:
        try:
            h_stat, p_value = stats.kruskal(
                *grupos
            )
        except ValueError:
            logger.warning(
                "No fue posible ejecutar Kruskal-Wallis "
                "por día de la semana."
            )

    p_value_salida = (
        float(p_value)
        if pd.notna(p_value)
        else None
    )

    if p_value_salida is None:
        interpretacion = (
            "No se pudo calcular el test de Kruskal-Wallis."
        )
    elif p_value_salida < 0.05:
        interpretacion = (
            "p < 0.05: se observa una diferencia estadísticamente "
            "significativa entre al menos dos días. Esto no demuestra "
            "capacidad predictiva y debe confirmarse con validaciones "
            "temporales y corrección por pruebas múltiples."
        )
    else:
        interpretacion = (
            "p >= 0.05: no existe evidencia estadística suficiente "
            "de que la distribución del número ganador cambie según "
            "el día de la semana."
        )

    return {
        "resumen_por_dia": resumen,
        "top5_numeros_por_dia": top_por_dia,
        "kruskal_wallis_h": (
            float(h_stat)
            if pd.notna(h_stat)
            else None
        ),
        "kruskal_wallis_p_value": (
            p_value_salida
        ),
        "interpretacion": interpretacion,
    }


def correlacion_componentes_fecha(
    df_sorteos: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calcula Pearson y Spearman entre los componentes de fecha y el
    número ganador.
    """

    filas = []

    for componente in COMPONENTES_FECHA:
        if componente not in df_sorteos.columns:
            continue

        datos = df_sorteos[
            [
                componente,
                "numero_ganador",
            ]
        ].copy()

        datos[componente] = pd.to_numeric(
            datos[componente],
            errors="coerce",
        )

        datos["numero_ganador"] = pd.to_numeric(
            datos["numero_ganador"],
            errors="coerce",
        )

        datos = datos.dropna()

        if (
            len(datos) < 3
            or datos[componente].nunique() < 2
            or datos["numero_ganador"].nunique() < 2
        ):
            pearson = np.nan
            spearman = np.nan
        else:
            pearson = datos[componente].corr(
                datos["numero_ganador"],
                method="pearson",
            )

            spearman = datos[componente].corr(
                datos["numero_ganador"],
                method="spearman",
            )

        filas.append(
            {
                "componente_fecha": componente,
                "pearson_vs_numero_ganador": (
                    float(pearson)
                    if pd.notna(pearson)
                    else None
                ),
                "spearman_vs_numero_ganador": (
                    float(spearman)
                    if pd.notna(spearman)
                    else None
                ),
            }
        )

    return pd.DataFrame(filas)


def prueba_uniformidad_numeros(
    df_sorteos: pd.DataFrame,
) -> dict[str, Any]:
    """
    Ejecuta una prueba chi-cuadrado para comparar las frecuencias observadas
    de los números 00-99 contra una distribución uniforme.
    """

    conteos = (
        df_sorteos["numero_ganador"]
        .value_counts()
        .reindex(
            range(config.NUM_CLASES),
            fill_value=0,
        )
        .sort_index()
    )

    total_sorteos = int(conteos.sum())

    if total_sorteos == 0:
        return {
            "chi2": None,
            "p_value": None,
            "n_sorteos": 0,
            "interpretacion": (
                "No existen sorteos suficientes para evaluar "
                "la uniformidad."
            ),
        }

    frecuencia_esperada = np.full(
        config.NUM_CLASES,
        total_sorteos / config.NUM_CLASES,
        dtype=float,
    )

    chi2, p_value = stats.chisquare(
        f_obs=conteos.to_numpy(dtype=float),
        f_exp=frecuencia_esperada,
    )

    if p_value < 0.05:
        interpretacion = (
            "p < 0.05: las frecuencias observadas presentan una "
            "diferencia estadísticamente significativa respecto de "
            "la distribución uniforme. Esto no implica que la "
            "diferencia sea estable o predictiva."
        )
    else:
        interpretacion = (
            "p >= 0.05: no existe evidencia estadística suficiente "
            "para rechazar la distribución uniforme de los números."
        )

    return {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "n_sorteos": total_sorteos,
        "frecuencia_esperada_por_numero": float(
            total_sorteos / config.NUM_CLASES
        ),
        "interpretacion": interpretacion,
    }


def top_numeros_por_momento(
    df_sorteos: pd.DataFrame,
    top_n: int = 5,
) -> dict[str, dict[str, int]]:
    """
    Calcula los números que más veces han salido como ganadores,
    desglosados por jugada (momento): mañana, media tarde, tarde.

    Devuelve un diccionario:
        {
            "Mañana": {"numero_formateado": cantidad, ...},
            "Media Tarde": {...},
            "Tarde": {...},
        }
    """

    if "momento" not in df_sorteos.columns:
        raise ValueError(
            "No existe la columna momento."
        )

    resultado: dict[str, dict[str, int]] = {}

    for momento in config.MOMENTOS:
        etiqueta = config.MOMENTO_LABEL.get(
            momento,
            momento,
        )

        numeros = df_sorteos.loc[
            df_sorteos["momento"] == momento,
            "numero_ganador",
        ]

        conteos = numeros.value_counts().head(
            top_n
        )

        resultado[etiqueta] = {
            f"{int(numero):02d}": int(cantidad)
            for numero, cantidad in conteos.items()
        }

    return resultado


def resumen_frecuencias_numeros(
    df_sorteos: pd.DataFrame,
) -> pd.DataFrame:
    """
    Genera una tabla de frecuencias y porcentajes para los números 00-99.
    """

    conteos = (
        df_sorteos["numero_ganador"]
        .value_counts()
        .reindex(
            range(config.NUM_CLASES),
            fill_value=0,
        )
        .sort_index()
    )

    total = int(conteos.sum())

    resultado = pd.DataFrame(
        {
            "numero": conteos.index.astype(int),
            "frecuencia": conteos.to_numpy(dtype=int),
        }
    )

    if total > 0:
        resultado["porcentaje"] = (
            resultado["frecuencia"] / total
        )
    else:
        resultado["porcentaje"] = 0.0

    resultado["numero_formateado"] = resultado[
        "numero"
    ].map(lambda numero: f"{numero:02d}")

    return resultado[
        [
            "numero",
            "numero_formateado",
            "frecuencia",
            "porcentaje",
        ]
    ]


def ejecutar_analisis_completo(
    df_features: pd.DataFrame,
) -> dict[str, Any]:
    """
    Ejecuta todos los análisis estadísticos y guarda los resultados.
    """

    _validar_dataframe(df_features)

    logger.info(
        "Ejecutando análisis de correlación completo..."
    )

    config.CORR_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df_sorteos = _obtener_sorteos_ganadores(
        df_features
    )

    corr_num_pearson = matriz_correlacion_numerica(
        df_features,
        metodo="pearson",
    )

    corr_num_spearman = matriz_correlacion_numerica(
        df_features,
        metodo="spearman",
    )

    features_vs_target = correlacion_features_vs_target(
        df_features
    )

    corr_cat = matriz_asociacion_categorica(
        df_features
    )

    cat_vs_target = asociacion_categorica_vs_target(
        df_features
    )

    cat_vs_numero = asociacion_categorica_vs_numero(
        df_sorteos
    )

    por_dia_semana = correlacion_por_dia_semana(
        df_sorteos
    )

    por_fecha = correlacion_componentes_fecha(
        df_sorteos
    )

    uniformidad = prueba_uniformidad_numeros(
        df_sorteos
    )

    frecuencias_numeros = resumen_frecuencias_numeros(
        df_sorteos
    )

    top_por_momento = top_numeros_por_momento(
        df_sorteos
    )

    corr_num_pearson.to_csv(
        config.CORR_DIR
        / "correlacion_numerica_pearson.csv"
    )

    corr_num_spearman.to_csv(
        config.CORR_DIR
        / "correlacion_numerica_spearman.csv"
    )

    features_vs_target.to_csv(
        config.CORR_DIR
        / "features_vs_target.csv",
        index=False,
    )

    corr_cat.to_csv(
        config.CORR_DIR
        / "asociacion_categorica_cramers_v.csv"
    )

    cat_vs_target.to_csv(
        config.CORR_DIR
        / "categorica_vs_target.csv",
        index=False,
    )

    cat_vs_numero.to_csv(
        config.CORR_DIR
        / "categorica_vs_numero_ganador.csv",
        index=False,
    )

    por_dia_semana[
        "resumen_por_dia"
    ].to_csv(
        config.CORR_DIR
        / "resumen_por_dia_semana.csv"
    )

    por_fecha.to_csv(
        config.CORR_DIR
        / "correlacion_componentes_fecha.csv",
        index=False,
    )

    frecuencias_numeros.to_csv(
        config.CORR_DIR
        / "frecuencias_numeros_00_99.csv",
        index=False,
    )

    with open(
        config.CORR_DIR
        / "top_numeros_por_momento.json",
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            top_por_momento,
            archivo,
            indent=2,
            ensure_ascii=False,
        )

    resumen_json = {
        "cantidad_sorteos_analizados": int(
            df_sorteos["id_sorteo"].nunique()
        ),
        "cantidad_filas_candidatas": int(
            len(df_features)
        ),
        "kruskal_wallis_dia_semana": {
            "h_stat": por_dia_semana[
                "kruskal_wallis_h"
            ],
            "p_value": por_dia_semana[
                "kruskal_wallis_p_value"
            ],
            "interpretacion": por_dia_semana[
                "interpretacion"
            ],
        },
        "prueba_uniformidad_00_99": uniformidad,
        "top5_numeros_por_dia": por_dia_semana[
            "top5_numeros_por_dia"
        ],
        "top_numeros_por_momento": top_por_momento,
        "cramers_v_categorica_vs_numero": (
            cat_vs_numero.to_dict(
                orient="records"
            )
        ),
        "cramers_v_categorica_vs_target": (
            cat_vs_target.to_dict(
                orient="records"
            )
        ),
        "correlacion_features_vs_target": (
            features_vs_target.to_dict(
                orient="records"
            )
        ),
        "correlacion_fecha_vs_numero": (
            por_fecha.to_dict(
                orient="records"
            )
        ),
    }

    with open(
        config.CORR_DIR
        / "resumen_correlaciones.json",
        "w",
        encoding="utf-8",
    ) as archivo:
        json.dump(
            resumen_json,
            archivo,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "Análisis de correlación guardado en %s.",
        config.CORR_DIR,
    )

    return {
        "corr_num_pearson": corr_num_pearson,
        "corr_num_spearman": corr_num_spearman,
        "features_vs_target": features_vs_target,
        "corr_cat": corr_cat,
        "cat_vs_target": cat_vs_target,
        "cat_vs_numero": cat_vs_numero,
        "por_dia_semana": por_dia_semana,
        "por_fecha": por_fecha,
        "uniformidad": uniformidad,
        "frecuencias_numeros": frecuencias_numeros,
        "top_por_momento": top_por_momento,
        "df_sorteos": df_sorteos,
    }


if __name__ == "__main__":
    import features as feat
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

    df_features = feat.construir_features(
        df_raw
    )

    resultados = ejecutar_analisis_completo(
        df_features
    )

    print("\nResumen por día de la semana:")
    print(
        resultados[
            "por_dia_semana"
        ]["resumen_por_dia"]
    )

    print("\nKruskal-Wallis p-value:")  
    print(
        resultados[
            "por_dia_semana"
        ]["kruskal_wallis_p_value"]
    )

    print("\nPrueba de uniformidad:")
    print(
        resultados["uniformidad"]
    )

    print(
        "\nPrincipales variables relacionadas con target:"
    )
    print(
        resultados[
            "features_vs_target"
        ].head(10)
    )