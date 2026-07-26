"""
run_loop.py
-----------
Proceso de larga duración: ejecuta el pipeline completo cada
config.POLL_INTERVAL_SECONDS. Cada vez que detecta sorteos nuevos,
reentrena los modelos afectados y regenera predicciones + reporte HTML.

Uso:
    python run_loop.py

Detener con Ctrl+C. Para dejarlo corriendo en segundo plano en un
servidor/PC, usar herramientas del sistema operativo, por ejemplo:

    # Linux / macOS (nohup)
    nohup python run_loop.py > loop.out 2>&1 &

    # Windows (PowerShell, en segundo plano)
    Start-Process python -ArgumentList "run_loop.py" -WindowStyle Hidden
"""
from __future__ import annotations

import logging
import signal
import sys
import time

import config
from pipeline import ejecutar_ciclo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(config.LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger("nt.run_loop")

_detener = False


def _manejar_senal(signum, frame):  # noqa: ARG001
    global _detener
    logger.info("Señal de detención recibida. Terminando después del ciclo actual...")
    _detener = True


signal.signal(signal.SIGINT, _manejar_senal)
signal.signal(signal.SIGTERM, _manejar_senal)


def main():
    logger.info(
        "Iniciando loop continuo. Revisa cada %s segundos si hay sorteos nuevos.",
        config.POLL_INTERVAL_SECONDS,
    )
    primera_vez = True
    while not _detener:
        try:
            resultado = ejecutar_ciclo(forzar_reentrenamiento=primera_vez)
            primera_vez = False
            if not resultado.get("ok"):
                logger.warning("Ciclo no exitoso: %s", resultado)
            espera = config.POLL_INTERVAL_SECONDS
        except Exception as exc:  # noqa: BLE001
            logger.exception("Error inesperado en el ciclo: %s", exc)
            espera = config.REINTENTO_ERROR_SECONDS

        for _ in range(int(espera)):
            if _detener:
                break
            time.sleep(1)

    logger.info("Loop detenido correctamente.")
    sys.exit(0)


if __name__ == "__main__":
    main()
