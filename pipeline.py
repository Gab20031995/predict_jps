"""
pipeline.py
-----------
Orquesta un ciclo completo del sistema:

1. Carga el histórico anterior.
2. Descarga únicamente sorteos nuevos.
3. Detecta qué momentos recibieron nuevos resultados.
4. Construye la tabla expandida de características:
       1 sorteo = 100 candidatos.
5. Valida la integridad de la tabla de candidatos.
6. Ejecuta el análisis estadístico.
7. Reentrena únicamente los modelos necesarios.
8. Genera las predicciones del próximo sorteo.
9. Guarda las predicciones.
10. Genera el reporte HTML.

Uso normal:

    python pipeline.py

Forzar reentrenamiento de todos los modelos:

    python pipeline.py --forzar-reentrenamiento

Ejecutar también la validación robusta:

    python pipeline.py --validar

Combinar ambas opciones:

    python pipeline.py --forzar-reentrenamiento --validar
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import pandas as pd

import config
import correlations
import data_fetcher
import features as feat
import models
import predictor
import report


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s [%(levelname)s] "
        "%(name)s: %(message)s"
    ),
    handlers=[
        logging.FileHandler(
            config.LOG_FILE,
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("nt.pipeline")


COLUMNAS_REQUERIDAS_CANDIDATOS = [
    "id_sorteo",
    "fecha_sorteo",
    "momento",
    "numero_candidato",
    "target",
]


def _crear_clave_sorteo(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Construye una llave estable para comparar sorteos antes y después de
    la descarga incremental.

    Se utiliza numero_sorteo y momento cuando numero_sorteo está
    disponible. Si no existe, se utiliza fecha_sorteo y momento.
    """

    if df is None or df.empty:
        return pd.Series(dtype="string")

    momento = df["momento"].astype("string")

    if "numero_sorteo" in df.columns:
        numero_sorteo = df[
            "numero_sorteo"
        ].astype("string")

        clave_numero = (
            numero_sorteo.fillna("")
            + "|"
            + momento.fillna("")
        )

        if "fecha_sorteo" not in df.columns:
            return clave_numero

        fecha = pd.to_datetime(
            df["fecha_sorteo"],
            errors="coerce",
        ).astype("string")

        clave_fecha = (
            fecha.fillna("")
            + "|"
            + momento.fillna("")
        )

        numero_valido = (
            df["numero_sorteo"].notna()
            & (
                numero_sorteo.str.strip()
                != ""
            )
        )

        return clave_numero.where(
            numero_valido,
            clave_fecha,
        )

    if "fecha_sorteo" not in df.columns:
        raise ValueError(
            "No es posible identificar los sorteos porque faltan "
            "numero_sorteo y fecha_sorteo."
        )

    fecha = pd.to_datetime(
        df["fecha_sorteo"],
        errors="coerce",
    ).astype("string")

    return (
        fecha.fillna("")
        + "|"
        + momento.fillna("")
    )


def _momentos_con_sorteos_nuevos(
    df_antes: pd.DataFrame | None,
    df_despues: pd.DataFrame,
) -> set[str]:
    """
    Identifica los momentos que recibieron sorteos nuevos.

    La comparación utiliza una llave compuesta para evitar asumir que
    numero_sorteo es único entre todos los momentos.
    """

    if df_despues is None or df_despues.empty:
        return set()

    if df_antes is None or df_antes.empty:
        return set(config.MOMENTOS)

    claves_antes = set(
        _crear_clave_sorteo(
            df_antes
        ).dropna()
    )

    claves_despues = _crear_clave_sorteo(
        df_despues
    )

    mascara_nuevos = ~claves_despues.isin(
        claves_antes
    )

    df_nuevos = df_despues.loc[
        mascara_nuevos
    ].copy()

    if df_nuevos.empty:
        return set()

    momentos = set(
        df_nuevos[
            "momento"
        ].dropna().astype(str)
    )

    momentos_validos = momentos.intersection(
        set(config.MOMENTOS)
    )

    momentos_desconocidos = (
        momentos - momentos_validos
    )

    if momentos_desconocidos:
        logger.warning(
            "Se detectaron momentos no configurados: %s.",
            sorted(momentos_desconocidos),
        )

    return momentos_validos


def _validar_features_candidatos(
    df_features: pd.DataFrame,
) -> dict[str, Any]:
    """
    Verifica la integridad de la tabla expandida de candidatos.

    Condiciones principales:

    - Debe contener las columnas requeridas.
    - Cada sorteo debe tener exactamente un target positivo.
    - Cada sorteo debe tener NUM_CLASES candidatos únicos.
    - Los números candidatos deben estar entre 0 y NUM_CLASES - 1.
    """

    if df_features is None or df_features.empty:
        raise ValueError(
            "La construcción de características devolvió un "
            "DataFrame vacío."
        )

    columnas_faltantes = [
        columna
        for columna in COLUMNAS_REQUERIDAS_CANDIDATOS
        if columna not in df_features.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            "La tabla de características no tiene la arquitectura "
            "de candidatos esperada. Faltan las columnas: "
            f"{columnas_faltantes}"
        )

    feature_cols = feat.columnas_features_modelo()

    features_faltantes = [
        columna
        for columna in feature_cols
        if columna not in df_features.columns
    ]

    if features_faltantes:
        raise ValueError(
            "Faltan variables predictivas definidas en features.py: "
            f"{features_faltantes}"
        )

    datos = df_features.copy()

    datos["target"] = pd.to_numeric(
        datos["target"],
        errors="coerce",
    )

    datos["numero_candidato"] = pd.to_numeric(
        datos["numero_candidato"],
        errors="coerce",
    )

    if datos["target"].isna().any():
        raise ValueError(
            "La columna target contiene valores nulos o no numéricos."
        )

    valores_target = set(
        datos["target"].astype(int).unique()
    )

    if not valores_target.issubset({0, 1}):
        raise ValueError(
            "La columna target solamente puede contener los "
            "valores 0 y 1."
        )

    if datos["numero_candidato"].isna().any():
        raise ValueError(
            "La columna numero_candidato contiene valores nulos "
            "o no numéricos."
        )

    numero_minimo = int(
        datos["numero_candidato"].min()
    )

    numero_maximo = int(
        datos["numero_candidato"].max()
    )

    if (
        numero_minimo < 0
        or numero_maximo >= config.NUM_CLASES
    ):
        raise ValueError(
            "Los números candidatos están fuera del rango permitido. "
            f"Rango encontrado: {numero_minimo}-{numero_maximo}. "
            f"Rango esperado: 0-{config.NUM_CLASES - 1}."
        )

    positivos_por_sorteo = datos.groupby(
        "id_sorteo"
    )["target"].sum()

    sorteos_target_invalido = (
        positivos_por_sorteo[
            positivos_por_sorteo != 1
        ]
    )

    if not sorteos_target_invalido.empty:
        raise ValueError(
            "Cada sorteo debe tener exactamente un target positivo. "
            "Ejemplos de sorteos inválidos: "
            f"{sorteos_target_invalido.head(10).to_dict()}"
        )

    candidatos_por_sorteo = datos.groupby(
        "id_sorteo"
    )["numero_candidato"].nunique()

    sorteos_incompletos = (
        candidatos_por_sorteo[
            candidatos_por_sorteo
            != config.NUM_CLASES
        ]
    )

    if not sorteos_incompletos.empty:
        raise ValueError(
            "Cada sorteo debe contener exactamente "
            f"{config.NUM_CLASES} candidatos únicos. "
            "Ejemplos de sorteos incompletos: "
            f"{sorteos_incompletos.head(10).to_dict()}"
        )

    duplicados = datos.duplicated(
        subset=[
            "id_sorteo",
            "numero_candidato",
        ],
        keep=False,
    )

    if duplicados.any():
        ejemplos = (
            datos.loc[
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
            "Se encontraron candidatos duplicados dentro de un "
            f"mismo sorteo. Ejemplos: {ejemplos}"
        )

    cantidad_sorteos = int(
        datos["id_sorteo"].nunique()
    )

    cantidad_filas = int(
        len(datos)
    )

    cantidad_esperada = (
        cantidad_sorteos
        * config.NUM_CLASES
    )

    if cantidad_filas != cantidad_esperada:
        raise ValueError(
            "La cantidad total de filas candidatas no coincide con "
            "la cantidad esperada. "
            f"Filas encontradas: {cantidad_filas}. "
            f"Filas esperadas: {cantidad_esperada}."
        )

    resumen = {
        "cantidad_sorteos": cantidad_sorteos,
        "cantidad_filas_candidatas": cantidad_filas,
        "candidatos_por_sorteo": int(
            config.NUM_CLASES
        ),
        "cantidad_features": int(
            len(feature_cols)
        ),
    }

    logger.info(
        "Tabla de candidatos validada: %s sorteos, "
        "%s filas y %s variables predictivas.",
        resumen["cantidad_sorteos"],
        resumen["cantidad_filas_candidatas"],
        resumen["cantidad_features"],
    )

    return resumen


def _determinar_momentos_a_reentrenar(
    df_antes: pd.DataFrame | None,
    df_despues: pd.DataFrame,
    forzar_reentrenamiento: bool,
) -> set[str]:
    """
    Determina qué modelos deben entrenarse durante el ciclo.
    """

    if forzar_reentrenamiento:
        return set(config.MOMENTOS)

    momentos = _momentos_con_sorteos_nuevos(
        df_antes,
        df_despues,
    )

    for momento in config.MOMENTOS:
        modelo_existente = (
            models.cargar_modelo_momento(
                momento
            )
        )

        if modelo_existente is None:
            momentos.add(momento)

    return momentos


def _entrenar_modelos_necesarios(
    df_features: pd.DataFrame,
    momentos_a_reentrenar: set[str],
) -> dict[str, Any]:
    """
    Entrena los modelos correspondientes y devuelve un resumen.
    """

    resultados = {}

    if not momentos_a_reentrenar:
        logger.info(
            "No hay modelos pendientes de reentrenamiento."
        )
        return resultados

    logger.info(
        "Reentrenando modelos para: %s.",
        sorted(momentos_a_reentrenar),
    )

    for momento in sorted(
        momentos_a_reentrenar
    ):
        try:
            resultado = (
                models.entrenar_modelo_momento(
                    df_features,
                    momento,
                )
            )

            resultados[momento] = resultado

            if resultado is None:
                logger.warning(
                    "El modelo de '%s' no se entrenó. "
                    "Revisa la cantidad y calidad de los datos.",
                    momento,
                )
        except Exception:
            logger.exception(
                "Error entrenando el modelo del momento '%s'.",
                momento,
            )
            raise

    return resultados


def ejecutar_ciclo(
    forzar_reentrenamiento: bool = False,
    ejecutar_validacion: bool = False,
) -> dict[str, Any]:
    """
    Ejecuta un ciclo completo del pipeline.

    Si ejecutar_validacion es True, corre la validación robusta después
    de entrenar y antes de generar el reporte.
    """

    logger.info("=" * 70)
    logger.info("Iniciando ciclo del pipeline.")

    try:
        df_antes = (
            data_fetcher.cargar_historico_local()
        )

        df_actualizado, n_nuevos = (
            data_fetcher.actualizar_incremental()
        )

        if (
            df_actualizado is None
            or df_actualizado.empty
        ):
            logger.error(
                "No hay datos disponibles. "
                "Se cancela el ciclo."
            )

            return {
                "ok": False,
                "motivo": "sin_datos",
            }

        momentos_a_reentrenar = (
            _determinar_momentos_a_reentrenar(
                df_antes=df_antes,
                df_despues=df_actualizado,
                forzar_reentrenamiento=(
                    forzar_reentrenamiento
                ),
            )
        )

        logger.info(
            "Construyendo tabla expandida de candidatos..."
        )

        df_features = feat.construir_features(
            df_actualizado
        )

        resumen_features = (
            _validar_features_candidatos(
                df_features
            )
        )

        logger.info(
            "Ejecutando análisis estadístico y "
            "de correlaciones..."
        )

        resultados_correlacion = (
            correlations.ejecutar_analisis_completo(
                df_features
            )
        )

        resultados_entrenamiento = (
            _entrenar_modelos_necesarios(
                df_features,
                momentos_a_reentrenar,
            )
        )

        logger.info(
            "Generando predicciones actualizadas..."
        )

        predicciones = (
            predictor.predecir_todos_los_momentos(
                df_features
            )
        )

        if not predicciones:
            logger.warning(
                "No se generaron predicciones. "
                "Verifica que existan modelos entrenados "
                "para los momentos configurados."
            )
        else:
            predictor.guardar_predicciones(
                predicciones
            )

        resultados_validacion = None

        if ejecutar_validacion:
            import validation

            logger.info(
                "Ejecutando validación robusta "
                "bajo demanda..."
            )

            resultados_validacion = (
                validation.ejecutar_validacion_completa(
                    df_features
                )
            )

        logger.info(
            "Generando reporte HTML..."
        )

        ruta_reporte = report.generar_reporte(
            df_features,
            predicciones,
            resultados_correlacion,
            n_sorteos_nuevos=n_nuevos,
        )

        momentos_entrenados = [
            momento
            for momento, resultado
            in resultados_entrenamiento.items()
            if resultado is not None
        ]

        resultado_ciclo = {
            "ok": True,
            "n_sorteos_nuevos": int(
                n_nuevos
            ),
            "resumen_features": resumen_features,
            "momentos_programados_para_reentrenar": (
                sorted(
                    momentos_a_reentrenar
                )
            ),
            "momentos_reentrenados": sorted(
                momentos_entrenados
            ),
            "predicciones": predicciones,
            "validacion_ejecutada": bool(
                ejecutar_validacion
            ),
            "resultados_validacion": (
                resultados_validacion
            ),
            "reporte_html": ruta_reporte,
        }

        logger.info(
            "Ciclo completo. Sorteos nuevos: %s | "
            "Modelos reentrenados: %s | Reporte: %s",
            n_nuevos,
            sorted(momentos_entrenados),
            ruta_reporte,
        )

        return resultado_ciclo

    except Exception as error:
        logger.exception(
            "El pipeline terminó con un error: %s",
            error,
        )

        return {
            "ok": False,
            "motivo": "error_pipeline",
            "error": str(error),
        }


def _crear_parser_argumentos() -> argparse.ArgumentParser:
    """
    Configura los argumentos admitidos por línea de comandos.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta el pipeline de análisis, entrenamiento, "
            "predicción y reporte."
        )
    )

    parser.add_argument(
        "--forzar-reentrenamiento",
        action="store_true",
        help=(
            "Reentrena todos los modelos aunque no existan "
            "sorteos nuevos."
        ),
    )

    parser.add_argument(
        "--validar",
        action="store_true",
        help=(
            "Ejecuta walk-forward y test de permutación "
            "antes de generar el reporte."
        ),
    )

    return parser


def main() -> int:
    """
    Punto de entrada para la ejecución por consola.
    """

    parser = _crear_parser_argumentos()
    argumentos = parser.parse_args()

    resultado = ejecutar_ciclo(
        forzar_reentrenamiento=(
            argumentos.forzar_reentrenamiento
        ),
        ejecutar_validacion=(
            argumentos.validar
        ),
    )

    if resultado.get("ok"):
        print("Pipeline ejecutado correctamente.")
        print(
       "Sorteos nuevos:",
            resultado.get(
                "n_sorteos_nuevos",
                0,
            ),
        )
        print(
            "Modelos reentrenados:",
            resultado.get(
                "momentos_reentrenados",
                [],
            ),
        )
        print(
            "Reporte:",
            resultado.get(
                "reporte_html",
                "no generado",
            ),
        )
        return 0

    print("El pipeline no se completó correctamente.")
    print(
        "Motivo:",
        resultado.get(
            "motivo",
            "desconocido",
        ),
    )

    if resultado.get("error"):
        print(
            "Error:",
            resultado["error"],
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())