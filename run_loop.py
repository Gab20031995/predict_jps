"""
run_loop.py
-----------
Proceso de ejecución continua del pipeline.

El programa ejecuta el pipeline cada cierto intervalo para:

1. Consultar resultados nuevos.
2. Actualizar el histórico local.
3. Reconstruir las características.
4. Reentrenar únicamente los modelos necesarios.
5. Generar nuevas predicciones.
6. Actualizar el reporte HTML.

Uso:

    python run_loop.py

Forzar el reentrenamiento de todos los modelos en el primer ciclo:

    python run_loop.py --forzar-reentrenamiento

Ejecutar la validación robusta en el primer ciclo:

    python run_loop.py --validar

Definir un máximo de ciclos para pruebas:

    python run_loop.py --max-ciclos 2

Detener:

    Ctrl + C
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from typing import Any

import config
from pipeline import ejecutar_ciclo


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

logger = logging.getLogger("nt.run_loop")


_detener = False


def _manejar_senal(
    signum: int,
    frame: Any,
) -> None:
    """
    Atiende las señales de cierre del sistema.

    El proceso termina después de que finalice el ciclo que se encuentre
    en ejecución.
    """

    del frame

    global _detener

    nombre_senal = {
        getattr(signal, "SIGINT", None): "SIGINT",
        getattr(signal, "SIGTERM", None): "SIGTERM",
    }.get(
        signum,
        str(signum),
    )

    logger.info(
        "Señal de detención recibida: %s. "
        "El proceso finalizará de forma segura.",
        nombre_senal,
    )

    _detener = True


def _registrar_senales() -> None:
    """
    Registra las señales disponibles en el sistema operativo.

    SIGINT corresponde normalmente a Ctrl+C.
    SIGTERM puede no estar disponible en todos los entornos.
    """

    signal.signal(
        signal.SIGINT,
        _manejar_senal,
    )

    if hasattr(signal, "SIGTERM"):
        signal.signal(
            signal.SIGTERM,
            _manejar_senal,
        )


def _obtener_intervalo_normal() -> int:
    """
    Obtiene y valida el intervalo normal entre ciclos.
    """

    intervalo = int(
        getattr(
            config,
            "POLL_INTERVAL_SECONDS",
            300,
        )
    )

    if intervalo < 1:
        logger.warning(
            "POLL_INTERVAL_SECONDS tiene un valor inválido: %s. "
            "Se utilizarán 300 segundos.",
            intervalo,
        )

        return 300

    return intervalo


def _obtener_intervalo_error() -> int:
    """
    Obtiene y valida el intervalo de espera después de un error.
    """

    intervalo = int(
        getattr(
            config,
            "REINTENTO_ERROR_SECONDS",
            60,
        )
    )

    if intervalo < 1:
        logger.warning(
            "REINTENTO_ERROR_SECONDS tiene un valor inválido: %s. "
            "Se utilizarán 60 segundos.",
            intervalo,
        )

        return 60

    return intervalo


def _esperar_con_interrupcion(
    segundos: int,
) -> None:
    """
    Espera el intervalo indicado, revisando periódicamente si se recibió
    una señal de detención.

    Se utiliza una espera interrumpible para responder rápidamente a
    Ctrl+C, sin quedar bloqueado durante todo el intervalo.
    """

    if segundos <= 0:
        return

    momento_final = time.monotonic() + segundos

    while not _detener:
        tiempo_restante = (
            momento_final - time.monotonic()
        )

        if tiempo_restante <= 0:
            break

        time.sleep(
            min(
                1.0,
                tiempo_restante,
            )
        )


def _resumir_resultado(
    resultado: dict[str, Any],
    numero_ciclo: int,
) -> None:
    """
    Registra un resumen del resultado obtenido por el pipeline.
    """

    if resultado.get("ok"):
        logger.info(
            "Ciclo %s completado correctamente. "
            "Sorteos nuevos: %s | "
            "Modelos reentrenados: %s | "
            "Reporte: %s",
            numero_ciclo,
            resultado.get(
                "n_sorteos_nuevos",
                0,
            ),
            resultado.get(
                "momentos_reentrenados",
                [],
            ),
            resultado.get(
                "reporte_html",
                "no generado",
            ),
        )

        return

    logger.warning(
        "El ciclo %s no se completó correctamente. "
        "Motivo: %s | Error: %s",
        numero_ciclo,
        resultado.get(
            "motivo",
            "desconocido",
        ),
        resultado.get(
            "error",
            "sin detalle",
        ),
    )


def ejecutar_loop(
    forzar_primer_reentrenamiento: bool = False,
    validar_primer_ciclo: bool = False,
    max_ciclos: int | None = None,
) -> int:
    """
    Ejecuta el pipeline continuamente.

    Parámetros
    ----------
    forzar_primer_reentrenamiento:
        Si es True, el primer ciclo reentrena todos los modelos.

    validar_primer_ciclo:
        Si es True, el primer ciclo ejecuta walk-forward y el test de
        permutación. La validación no se repite en cada ciclo.

    max_ciclos:
        Cantidad máxima de ciclos. Si es None, el proceso continúa hasta
        recibir una señal de cierre.
    """

    global _detener

    intervalo_normal = (
        _obtener_intervalo_normal()
    )

    intervalo_error = (
        _obtener_intervalo_error()
    )

    numero_ciclo = 0

    logger.info(
        "Iniciando loop continuo. "
        "Intervalo normal: %s segundos | "
        "Intervalo después de error: %s segundos.",
        intervalo_normal,
        intervalo_error,
    )

    if max_ciclos is not None:
        logger.info(
            "Modo de prueba: se ejecutarán como máximo %s ciclos.",
            max_ciclos,
        )

    while not _detener:
        if (
            max_ciclos is not None
            and numero_ciclo >= max_ciclos
        ):
            logger.info(
                "Se alcanzó el máximo configurado de %s ciclos.",
                max_ciclos,
            )
            break

        numero_ciclo += 1

        logger.info(
            "=" * 70
        )

        logger.info(
            "Iniciando ciclo %s.",
            numero_ciclo,
        )

        es_primer_ciclo = (
            numero_ciclo == 1
        )

        forzar_reentrenamiento = bool(
            es_primer_ciclo
            and forzar_primer_reentrenamiento
        )

        ejecutar_validacion = bool(
            es_primer_ciclo
            and validar_primer_ciclo
        )

        try:
            resultado = ejecutar_ciclo(
                forzar_reentrenamiento=(
                    forzar_reentrenamiento
                ),
                ejecutar_validacion=(
                    ejecutar_validacion
                ),
            )

            _resumir_resultado(
                resultado,
                numero_ciclo,
            )

            if resultado.get("ok"):
                espera = intervalo_normal
            else:
                espera = intervalo_error

        except KeyboardInterrupt:
            logger.info(
                "Interrupción de teclado recibida."
            )

            _detener = True
            break

        except Exception as error:
            logger.exception(
                "Error inesperado ejecutando el ciclo %s: %s",
                numero_ciclo,
                error,
            )

            espera = intervalo_error

        if _detener:
            break

        if (
            max_ciclos is not None
            and numero_ciclo >= max_ciclos
        ):
            continue

        logger.info(
            "Próxima revisión en %s segundos.",
            espera,
        )

        _esperar_con_interrupcion(
            espera
        )

    logger.info(
        "Loop detenido correctamente después de %s ciclos.",
        numero_ciclo,
    )

    return 0


def _crear_parser_argumentos() -> argparse.ArgumentParser:
    """
    Define los argumentos disponibles por línea de comandos.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta continuamente el pipeline de descarga, "
            "entrenamiento, predicción y reporte."
        )
    )

    parser.add_argument(
        "--forzar-reentrenamiento",
        action="store_true",
        help=(
            "Fuerza el reentrenamiento de todos los modelos "
            "solamente durante el primer ciclo."
        ),
    )

    parser.add_argument(
        "--validar",
        action="store_true",
        help=(
            "Ejecuta la validación robusta solamente durante "
            "el primer ciclo."
        ),
    )

    parser.add_argument(
        "--max-ciclos",
        type=int,
        default=None,
        help=(
            "Cantidad máxima de ciclos. Es útil para probar el loop "
            "sin dejarlo ejecutándose indefinidamente."
        ),
    )

    return parser


def main() -> int:
    """
    Punto de entrada del programa.
    """

    _registrar_senales()

    parser = _crear_parser_argumentos()
    argumentos = parser.parse_args()

    if (
        argumentos.max_ciclos is not None
        and argumentos.max_ciclos < 1
    ):
        parser.error(
            "--max-ciclos debe ser un número entero mayor que cero."
        )

    return ejecutar_loop(
        forzar_primer_reentrenamiento=(
            argumentos.forzar_reentrenamiento
        ),
        validar_primer_ciclo=(
            argumentos.validar
        ),
        max_ciclos=(
            argumentos.max_ciclos
        ),
    )


if __name__ == "__main__":
    sys.exit(main())