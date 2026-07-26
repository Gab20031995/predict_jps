"""
correlations.py
----------------
Análisis exploratorio de correlación pedido explícitamente por el usuario:

 1. Correlación entre TODAS las variables numéricas (Pearson y Spearman).
 2. Correlación/asociación entre variables NO numéricas (categóricas) usando
    Cramér's V (equivalente a correlación para variables categóricas).
 3. Correlación de la variable objetivo (numero_ganador) por día de la
    semana (Lunes, Martes, Miércoles...) — distribución y test estadístico
    de si el día de la semana influye en el resultado.
 4. Correlación con los componentes de fecha/hora: día, mes, año, hora, minuto.

IMPORTANTE (léase antes de interpretar resultados):
Nuevos Tiempos es un sorteo aleatorio. Es esperable que TODAS estas
correlaciones den valores cercanos a 0 y que ningún test sea
estadísticamente significativo. Ese resultado no es un error del código:
es la evidencia de que el sorteo se comporta como un proceso aleatorio.
Este módulo existe para que ustedes puedan VERIFICARLO con datos, no para
forzar una señal donde no la hay.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy import stats

import config

logger = logging.getLogger("nt.correlations")

VARIABLES_NUMERICAS = [
    "numero_ganador", "megan_numero", "anio", "mes", "dia_mes", "dia_anio",
    "hora", "minuto", "day_of_week", "momento_code",
    "lag_1", "lag_2", "lag_3", "freq_10", "freq_30",
]

VARIABLES_CATEGORICAS = [
    "momento", "dia_semana_nombre", "color_bolita", "descripcion_bolita",
    "es_fin_de_semana", "es_domingo",
]

COMPONENTES_FECHA = ["dia_mes", "mes", "anio", "hora", "minuto", "day_of_week"]


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Cramér's V: mide asociación entre dos variables CATEGÓRICAS (0=nada, 1=total)."""
    tabla = pd.crosstab(x, y)
    if tabla.size == 0 or tabla.shape[0] < 2 or tabla.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(tabla, correction=False)[0]
    n = tabla.sum().sum()
    phi2 = chi2 / n
    r, k = tabla.shape
    denom = min(k - 1, r - 1)
    if denom == 0:
        return np.nan
    return float(np.sqrt(phi2 / denom))


def matriz_correlacion_numerica(df: pd.DataFrame, metodo: str = "pearson") -> pd.DataFrame:
    cols = [c for c in VARIABLES_NUMERICAS if c in df.columns]
    return df[cols].corr(method=metodo)


def matriz_asociacion_categorica(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in VARIABLES_CATEGORICAS if c in df.columns]
    resultado = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            resultado.loc[a, b] = _cramers_v(df[a], df[b])
    return resultado


def asociacion_categorica_vs_numero(df: pd.DataFrame) -> pd.DataFrame:
    """Cramér's V entre cada variable categórica y el número ganador (agrupado en decenas
    para que la tabla de contingencia sea manejable: 00-09, 10-19, ... 90-99)."""
    df = df.copy()
    df["decena_ganadora"] = (df["numero_ganador"] // 10).astype(str)
    cols = [c for c in VARIABLES_CATEGORICAS if c in df.columns]
    filas = []
    for c in cols:
        v = _cramers_v(df[c], df["decena_ganadora"])
        filas.append({"variable": c, "cramers_v_vs_decena_numero_ganador": v})
    return pd.DataFrame(filas).sort_values("cramers_v_vs_decena_numero_ganador", ascending=False)


def correlacion_por_dia_semana(df: pd.DataFrame) -> dict:
    """
    Compara la distribución del número ganador entre los 7 días de la semana:
      - estadísticas descriptivas (media, desviación, número más frecuente) por día
      - test de Kruskal-Wallis: ¿hay diferencia estadísticamente significativa
        entre las distribuciones de los distintos días?
    """
    from features import DIAS_SEMANA_ES

    resumen = (
        df.groupby("dia_semana_nombre")["numero_ganador"]
        .agg(["count", "mean", "std", "median"])
        .reindex(DIAS_SEMANA_ES)
    )

    top_por_dia = {}
    for dia in DIAS_SEMANA_ES:
        subset = df[df["dia_semana_nombre"] == dia]["numero_ganador"]
        top_por_dia[dia] = subset.value_counts().head(5).to_dict()

    grupos = [df[df["dia_semana_nombre"] == d]["numero_ganador"].values for d in DIAS_SEMANA_ES]
    grupos = [g for g in grupos if len(g) > 0]
    try:
        h_stat, p_value = stats.kruskal(*grupos)
    except ValueError:
        h_stat, p_value = np.nan, np.nan

    return {
        "resumen_por_dia": resumen,
        "top5_numeros_por_dia": top_por_dia,
        "kruskal_wallis_h": float(h_stat) if not np.isnan(h_stat) else None,
        "kruskal_wallis_p_value": float(p_value) if not np.isnan(p_value) else None,
        "interpretacion": (
            "p < 0.05 sugeriría que el día de la semana SÍ influye en el número. "
            "p >= 0.05 (lo esperado en un sorteo justo) indica que NO hay evidencia "
            "de que el día de la semana influya."
        ),
    }


def correlacion_componentes_fecha(df: pd.DataFrame) -> pd.DataFrame:
    """Correlación (Pearson y Spearman) entre cada componente de fecha/hora y numero_ganador."""
    filas = []
    for comp in COMPONENTES_FECHA:
        if comp not in df.columns:
            continue
        pear = df[comp].corr(df["numero_ganador"], method="pearson")
        spear = df[comp].corr(df["numero_ganador"], method="spearman")
        filas.append({"componente_fecha": comp, "pearson_vs_numero_ganador": pear, "spearman_vs_numero_ganador": spear})
    return pd.DataFrame(filas)


def ejecutar_analisis_completo(df_features: pd.DataFrame) -> dict:
    """Corre todos los análisis de correlación y los guarda en config.CORR_DIR."""
    logger.info("Ejecutando análisis de correlación completo...")

    corr_num_pearson = matriz_correlacion_numerica(df_features, "pearson")
    corr_num_spearman = matriz_correlacion_numerica(df_features, "spearman")
    corr_cat = matriz_asociacion_categorica(df_features)
    cat_vs_numero = asociacion_categorica_vs_numero(df_features)
    por_dia_semana = correlacion_por_dia_semana(df_features)
    por_fecha = correlacion_componentes_fecha(df_features)

    corr_num_pearson.to_csv(config.CORR_DIR / "correlacion_numerica_pearson.csv")
    corr_num_spearman.to_csv(config.CORR_DIR / "correlacion_numerica_spearman.csv")
    corr_cat.to_csv(config.CORR_DIR / "asociacion_categorica_cramers_v.csv")
    cat_vs_numero.to_csv(config.CORR_DIR / "categorica_vs_numero_ganador.csv", index=False)
    por_dia_semana["resumen_por_dia"].to_csv(config.CORR_DIR / "resumen_por_dia_semana.csv")
    por_fecha.to_csv(config.CORR_DIR / "correlacion_componentes_fecha.csv", index=False)

    resumen_json = {
        "kruskal_wallis_dia_semana": {
            "h_stat": por_dia_semana["kruskal_wallis_h"],
            "p_value": por_dia_semana["kruskal_wallis_p_value"],
            "interpretacion": por_dia_semana["interpretacion"],
        },
        "top5_numeros_por_dia": por_dia_semana["top5_numeros_por_dia"],
        "cramers_v_categorica_vs_numero": cat_vs_numero.to_dict(orient="records"),
        "correlacion_fecha_vs_numero": por_fecha.to_dict(orient="records"),
    }
    with open(config.CORR_DIR / "resumen_correlaciones.json", "w", encoding="utf-8") as fh:
        json.dump(resumen_json, fh, indent=2, ensure_ascii=False)

    logger.info("Análisis de correlación guardado en %s", config.CORR_DIR)

    return {
        "corr_num_pearson": corr_num_pearson,
        "corr_num_spearman": corr_num_spearman,
        "corr_cat": corr_cat,
        "cat_vs_numero": cat_vs_numero,
        "por_dia_semana": por_dia_semana,
        "por_fecha": por_fecha,
    }


if __name__ == "__main__":
    import features as feat
    from data_fetcher import cargar_historico_local

    logging.basicConfig(level=logging.INFO)
    df_raw = cargar_historico_local()
    df_feat = feat.construir_features(df_raw)
    resultados = ejecutar_analisis_completo(df_feat)
    print(resultados["por_dia_semana"]["resumen_por_dia"])
    print("\nKruskal-Wallis p-value (día semana):", resultados["por_dia_semana"]["kruskal_wallis_p_value"])
