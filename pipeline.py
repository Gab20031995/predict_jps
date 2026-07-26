"""
pipeline.py
-----------
Un CICLO completo del sistema:
  1. Descarga incremental (solo sorteos nuevos desde la última corrida).
  2. Reconstruye las features sobre el histórico actualizado.
  3. Corre el análisis de correlación (se recalcula siempre, es barato).
  4. Reentrena los modelos SOLO de los momentos que tuvieron sorteos nuevos
     (o si todavía no existe un modelo guardado para ese momento).
  5. Genera las predicciones actualizadas para el próximo sorteo de cada momento.
  6. Genera el reporte HTML.

Se puede correr una vez (`python pipeline.py`) o repetidamente desde run_loop.py.
"""
from __future__ import annotations

import logging

import config
import correlations
import data_fetcher
import features as feat
import models
import predictor
import report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(config.LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger("nt.pipeline")


def _momentos_con_sorteos_nuevos(df_antes, df_despues) -> set[str]:
    if df_antes is None or df_antes.empty:
        return set(config.MOMENTOS)  # primera corrida: entrenar todo
    sorteos_nuevos_ids = set(df_despues["numero_sorteo"]) - set(df_antes["numero_sorteo"])
    if not sorteos_nuevos_ids:
        return set()
    df_nuevos = df_despues[df_despues["numero_sorteo"].isin(sorteos_nuevos_ids)]
    return set(df_nuevos["momento"].unique())


def ejecutar_ciclo(forzar_reentrenamiento: bool = False) -> dict:
    logger.info("=" * 70)
    logger.info("Iniciando ciclo del pipeline...")

    df_antes = data_fetcher.cargar_historico_local()
    df_actualizado, n_nuevos = data_fetcher.actualizar_incremental()

    if df_actualizado.empty:
        logger.error("No hay datos disponibles (ni locales ni descargados). Abortando ciclo.")
        return {"ok": False, "motivo": "sin_datos"}

    momentos_a_reentrenar = _momentos_con_sorteos_nuevos(df_antes, df_actualizado)
    if forzar_reentrenamiento:
        momentos_a_reentrenar = set(config.MOMENTOS)

    # Si algún momento aún no tiene modelo guardado, también lo entrenamos
    for momento in config.MOMENTOS:
        if models.cargar_modelo_momento(momento) is None:
            momentos_a_reentrenar.add(momento)

    df_features = feat.construir_features(df_actualizado)

    logger.info("Ejecutando análisis de correlaciones...")
    resultados_correlacion = correlations.ejecutar_analisis_completo(df_features)

    if momentos_a_reentrenar:
        logger.info("Reentrenando modelos para: %s", sorted(momentos_a_reentrenar))
        for momento in momentos_a_reentrenar:
            models.entrenar_modelo_momento(df_features, momento)
    else:
        logger.info("No hay sorteos nuevos: se reutilizan los modelos existentes.")

    logger.info("Generando predicciones actualizadas...")
    predicciones = predictor.predecir_todos_los_momentos(df_features)
    predictor.guardar_predicciones(predicciones)

    logger.info("Generando reporte HTML...")
    ruta_reporte = report.generar_reporte(df_features, predicciones, resultados_correlacion, n_sorteos_nuevos=n_nuevos)

    logger.info("Ciclo completo. Sorteos nuevos: %s | Reporte: %s", n_nuevos, ruta_reporte)
    return {
        "ok": True,
        "n_sorteos_nuevos": n_nuevos,
        "momentos_reentrenados": sorted(momentos_a_reentrenar),
        "predicciones": predicciones,
        "reporte_html": ruta_reporte,
    }


if __name__ == "__main__":
    import sys

    resultado = ejecutar_ciclo()
    if "--validar" in sys.argv:
        import features as feat
        import validation
        from data_fetcher import cargar_historico_local

        logger.info("Ejecutando validación robusta bajo demanda (--validar)...")
        df_feat = feat.construir_features(cargar_historico_local())
        validation.ejecutar_validacion_completa(df_feat)
        # Regenerar el reporte para que incluya la nueva sección de validación
        resultado = ejecutar_ciclo()
    print(resultado.get("ok"))
