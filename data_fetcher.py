"""
data_fetcher.py
---------------

Descarga histórica inicial e incremental de los sorteos de
Nuevos Tiempos desde la API de la JPS Costa Rica.

Funcionamiento:

1. Si no existe el histórico local, descarga todos los sorteos
   desde config.ANIO_INICIO_DESCARGA.

2. Si el histórico ya existe, consulta nuevamente desde un día
   antes del último registro almacenado.

3. Normaliza fechas, momentos, números y tipos de datos.

4. Elimina duplicados utilizando una llave compuesta del sorteo.

5. Genera un id_sorteo estable que posteriormente permitirá
   dividir train, validación y test sin separar las 100 filas
   candidatas pertenecientes al mismo sorteo.

6. Guarda el histórico consolidado en formato Parquet.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

import config


logger = logging.getLogger("nt.data_fetcher")


# ============================================================
# COLUMNAS Y TIPOS ESPERADOS
# ============================================================

HISTORICAL_COLUMNS = [
    "id_sorteo",
    "fecha_sorteo",
    "momento",
    "momento_code",
    "numero_sorteo",
    "numero_ganador",
    "megan_numero",
    "color_bolita",
    "descripcion_bolita",
]

# Columnas usadas para identificar un sorteo.
#
# No se utiliza solamente numero_sorteo porque esto podría
# eliminar registros válidos si la numeración se repite entre
# diferentes momentos, fechas o periodos.
DRAW_KEY_COLUMNS = [
    "fecha_sorteo",
    "momento",
    "numero_sorteo",
]


# ============================================================
# UTILIDADES INTERNAS
# ============================================================

def _crear_dataframe_vacio() -> pd.DataFrame:
    """
    Crea un DataFrame vacío con la estructura estándar
    del histórico.
    """
    return pd.DataFrame(columns=HISTORICAL_COLUMNS)


def _fecha_actual_sin_hora() -> datetime:
    """
    Devuelve la fecha local actual sin componente de hora.

    Se utiliza para evitar que la hora de ejecución provoque
    rangos inconsistentes en las consultas.
    """
    ahora = datetime.now()

    return datetime(
        year=ahora.year,
        month=ahora.month,
        day=ahora.day,
    )


def _convertir_numero(
    valor: Any,
    minimo: int | None = None,
    maximo: int | None = None,
) -> int | None:
    """
    Convierte un valor a entero.

    Devuelve None cuando:
    - El valor está vacío.
    - No puede convertirse a número.
    - Está fuera del rango permitido.
    """
    if valor is None:
        return None

    try:
        numero = int(float(str(valor).strip()))
    except (TypeError, ValueError):
        return None

    if minimo is not None and numero < minimo:
        return None

    if maximo is not None and numero > maximo:
        return None

    return numero


def _limpiar_texto(valor: Any) -> str | None:
    """
    Convierte un valor en texto limpio.

    Los valores vacíos se convierten en None.
    """
    if valor is None:
        return None

    texto = str(valor).strip()

    if not texto:
        return None

    return texto


def _construir_id_sorteo(df: pd.DataFrame) -> pd.Series:
    """
    Construye un identificador estable para cada sorteo.

    Formato:

        YYYYMMDD_momento_numeroSorteo

    Ejemplo:

        20260921_manana_12345

    Este identificador será utilizado posteriormente para:
    - Expandir cada sorteo a 100 candidatos.
    - Mantener juntas las filas de un mismo sorteo.
    - Ejecutar la división temporal 85% / 15%.
    - Evaluar métricas por sorteo.
    """
    fecha = df["fecha_sorteo"].dt.strftime("%Y%m%d")
    momento = df["momento"].astype("string").fillna("sin_momento")

    numero_sorteo = (
        df["numero_sorteo"]
        .astype("Int64")
        .astype("string")
        .fillna("sin_numero")
    )

    return fecha + "_" + momento + "_" + numero_sorteo


# ============================================================
# CONSULTA DE LA API
# ============================================================

def _descargar_rango(
    f_inicio: datetime,
    f_fin: datetime,
) -> list[dict[str, Any]]:
    """
    Consulta el endpoint historical para un rango de fechas.

    La API devuelve los sorteos agrupados por día. Esta función
    transforma la respuesta en una lista plana con una fila
    por sorteo.

    Incluye:
    - Timeout configurable.
    - Reintentos configurables.
    - Validación del status HTTP.
    - Validación del formato JSON.
    """
    params = {
        "fechaInicio": (
            f"{f_inicio.strftime('%Y-%m-%d')}T00:00:00"
        ),
        "fechaFin": (
            f"{f_fin.strftime('%Y-%m-%d')}T23:59:59"
        ),
    }

    ultimo_error: Exception | None = None

    for intento in range(1, config.MAX_REQUEST_RETRIES + 1):
        try:
            response = requests.get(
                config.URL_HISTORICAL,
                params=params,
                headers=config.HEADERS,
                timeout=config.REQUEST_TIMEOUT_SECONDS,
            )

            response.raise_for_status()

            data = response.json()

            if not isinstance(data, list):
                logger.warning(
                    "La API devolvió un formato inesperado para %s a %s. "
                    "Tipo recibido: %s",
                    f_inicio.date(),
                    f_fin.date(),
                    type(data).__name__,
                )
                return []

            registros: list[dict[str, Any]] = []

            for dia_item in data:
                if not isinstance(dia_item, dict):
                    continue

                for momento in config.MOMENTOS:
                    sorteo = dia_item.get(momento)

                    if not isinstance(sorteo, dict):
                        continue

                    numero_ganador = _convertir_numero(
                        sorteo.get("numero"),
                        minimo=0,
                        maximo=config.NUM_CLASES - 1,
                    )

                    # Solo se conservan registros con un número
                    # ganador válido entre 00 y 99.
                    if numero_ganador is None:
                        continue

                    registros.append(
                        {
                            "fecha_sorteo": sorteo.get("fecha"),
                            "momento": momento,
                            "numero_sorteo": sorteo.get(
                                "numeroSorteo"
                            ),
                            "numero_ganador": numero_ganador,
                            "megan_numero": sorteo.get(
                                "meganNumero"
                            ),
                            "color_bolita": sorteo.get(
                                "colorBolita"
                            ),
                            "descripcion_bolita": sorteo.get(
                                "descripcionBolita"
                            ),
                        }
                    )

            logger.debug(
                "Rango %s a %s descargado correctamente: %s registros.",
                f_inicio.date(),
                f_fin.date(),
                len(registros),
            )

            return registros

        except requests.RequestException as exc:
            ultimo_error = exc

            logger.warning(
                "Error HTTP consultando %s a %s. "
                "Intento %s de %s: %s",
                f_inicio.date(),
                f_fin.date(),
                intento,
                config.MAX_REQUEST_RETRIES,
                exc,
            )

        except ValueError as exc:
            ultimo_error = exc

            logger.warning(
                "La API devolvió JSON inválido para %s a %s. "
                "Intento %s de %s: %s",
                f_inicio.date(),
                f_fin.date(),
                intento,
                config.MAX_REQUEST_RETRIES,
                exc,
            )

        if intento < config.MAX_REQUEST_RETRIES:
            time.sleep(config.REINTENTO_ERROR_SECONDS)

    logger.error(
        "No fue posible descargar el rango %s a %s después de "
        "%s intentos. Último error: %s",
        f_inicio.date(),
        f_fin.date(),
        config.MAX_REQUEST_RETRIES,
        ultimo_error,
    )

    return []


def _descargar_por_bloques(
    f_inicio: datetime,
    f_fin: datetime,
    pausa: float = 0.1,
) -> list[dict[str, Any]]:
    """
    Descarga un rango dividiéndolo en bloques de siete días.

    Los bloques pequeños reducen la posibilidad de respuestas
    incompletas o excesivamente grandes.
    """
    if f_inicio > f_fin:
        logger.warning(
            "Rango de descarga inválido: %s es posterior a %s.",
            f_inicio,
            f_fin,
        )
        return []

    registros: list[dict[str, Any]] = []

    cursor = f_inicio

    while cursor <= f_fin:
        bloque_fin = min(
            cursor + timedelta(days=6),
            f_fin,
        )

        logger.debug(
            "Descargando bloque %s a %s.",
            cursor.date(),
            bloque_fin.date(),
        )

        registros.extend(
            _descargar_rango(
                f_inicio=cursor,
                f_fin=bloque_fin,
            )
        )

        cursor = bloque_fin + timedelta(days=1)

        if cursor <= f_fin and pausa > 0:
            time.sleep(pausa)

    return registros


# ============================================================
# NORMALIZACIÓN
# ============================================================

def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normaliza y valida el histórico de sorteos.

    Acciones realizadas:
    - Convierte fecha_sorteo a datetime.
    - Elimina zonas horarias si fueran recibidas.
    - Normaliza los momentos.
    - Codifica el orden de los momentos.
    - Convierte números a tipos enteros.
    - Valida que numero_ganador esté entre 0 y 99.
    - Elimina registros esenciales incompletos.
    - Elimina duplicados con una llave compuesta.
    - Genera id_sorteo.
    - Ordena cronológicamente de manera estable.
    """
    if df is None or df.empty:
        return _crear_dataframe_vacio()

    df = df.copy()

    # Garantizar la existencia de las columnas recibidas
    columnas_base = [
        "fecha_sorteo",
        "momento",
        "numero_sorteo",
        "numero_ganador",
        "megan_numero",
        "color_bolita",
        "descripcion_bolita",
    ]

    for columna in columnas_base:
        if columna not in df.columns:
            df[columna] = pd.NA

    # --------------------------------------------------------
    # Fechas
    # --------------------------------------------------------

    df["fecha_sorteo"] = pd.to_datetime(
        df["fecha_sorteo"],
        errors="coerce",
    )

    # Eliminar zona horaria cuando la API proporcione timestamps
    # con información de timezone.
    try:
        df["fecha_sorteo"] = (
            df["fecha_sorteo"].dt.tz_localize(None)
        )
    except TypeError:
        # La serie ya era timezone-naive.
        pass

    # --------------------------------------------------------
    # Momento
    # --------------------------------------------------------

    df["momento"] = (
        df["momento"]
        .astype("string")
        .str.strip()
    )

    df.loc[
        ~df["momento"].isin(config.MOMENTOS),
        "momento",
    ] = pd.NA

    df["momento_code"] = (
        df["momento"]
        .map(config.MOMENTO_CODE)
        .astype("Int64")
    )

    # --------------------------------------------------------
    # Números
    # --------------------------------------------------------

    df["numero_sorteo"] = pd.to_numeric(
        df["numero_sorteo"],
        errors="coerce",
    ).astype("Int64")

    df["numero_ganador"] = pd.to_numeric(
        df["numero_ganador"],
        errors="coerce",
    ).astype("Int64")

    df["megan_numero"] = pd.to_numeric(
        df["megan_numero"],
        errors="coerce",
    ).astype("Int64")

    # El número ganador siempre debe estar entre 00 y 99.
    mascara_numero_valido = df["numero_ganador"].between(
        0,
        config.NUM_CLASES - 1,
        inclusive="both",
    )

    df = df.loc[mascara_numero_valido].copy()

    # --------------------------------------------------------
    # Variables de texto
    # --------------------------------------------------------

    for columna in [
        "color_bolita",
        "descripcion_bolita",
    ]:
        df[columna] = (
            df[columna]
            .astype("string")
            .str.strip()
        )

        df[columna] = df[columna].replace(
            {
                "": pd.NA,
                "None": pd.NA,
                "nan": pd.NA,
                "<NA>": pd.NA,
            }
        )

    # --------------------------------------------------------
    # Integridad mínima
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "fecha_sorteo",
            "momento",
            "numero_sorteo",
            "numero_ganador",
        ]
    )

    # --------------------------------------------------------
    # Duplicados
    # --------------------------------------------------------

    # El orden antes de drop_duplicates permite conservar
    # la versión más reciente cuando la API actualiza un registro.
    df = df.reset_index(drop=True)

    df = df.drop_duplicates(
        subset=DRAW_KEY_COLUMNS,
        keep="last",
    )

    # --------------------------------------------------------
    # Identificador del sorteo
    # --------------------------------------------------------

    df["id_sorteo"] = _construir_id_sorteo(df)

    # Validación adicional del identificador
    df = df.drop_duplicates(
        subset=["id_sorteo"],
        keep="last",
    )

    # --------------------------------------------------------
    # Orden cronológico estable
    # --------------------------------------------------------

    df = df.sort_values(
        by=[
            "fecha_sorteo",
            "momento_code",
            "numero_sorteo",
        ],
        kind="stable",
    ).reset_index(drop=True)

    # Mantener un orden de columnas consistente
    for columna in HISTORICAL_COLUMNS:
        if columna not in df.columns:
            df[columna] = pd.NA

    return df[HISTORICAL_COLUMNS]


# ============================================================
# ALMACENAMIENTO LOCAL
# ============================================================

def cargar_historico_local() -> pd.DataFrame:
    """
    Carga y normaliza el histórico local.

    Si el archivo no existe o no puede leerse, devuelve un
    DataFrame vacío con la estructura esperada.
    """
    if not config.PARQUET_PATH.exists():
        logger.info(
            "No existe histórico local en %s.",
            config.PARQUET_PATH,
        )
        return _crear_dataframe_vacio()

    try:
        df = pd.read_parquet(config.PARQUET_PATH)

        df = _normalizar(df)

        logger.info(
            "Histórico local cargado: %s sorteos.",
            len(df),
        )

        return df

    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "No fue posible cargar el histórico local %s: %s",
            config.PARQUET_PATH,
            exc,
        )

        return _crear_dataframe_vacio()


def guardar_historico_local(df: pd.DataFrame) -> None:
    """
    Normaliza y guarda el histórico en formato Parquet.

    La escritura se realiza primero en un archivo temporal y
    posteriormente se reemplaza el archivo principal. Esto
    reduce el riesgo de dejar un Parquet incompleto si la
    ejecución se interrumpe durante el guardado.
    """
    df_normalizado = _normalizar(df)

    if df_normalizado.empty:
        logger.warning(
            "No se guardó el histórico porque está vacío."
        )
        return

    config.PARQUET_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporal_path = Path(
        f"{config.PARQUET_PATH}.tmp"
    )

    try:
        df_normalizado.to_parquet(
            temporal_path,
            index=False,
        )

        temporal_path.replace(config.PARQUET_PATH)

        logger.info(
            "Histórico guardado correctamente: %s sorteos en %s.",
            len(df_normalizado),
            config.PARQUET_PATH,
        )

    except Exception:
        if temporal_path.exists():
            temporal_path.unlink()

        logger.exception(
            "Error guardando el histórico en %s.",
            config.PARQUET_PATH,
        )

        raise


# ============================================================
# DESCARGA INICIAL
# ============================================================

def bootstrap_descarga_completa(
    anio_inicio: int = config.ANIO_INICIO_DESCARGA,
) -> pd.DataFrame:
    """
    Descarga el histórico completo desde el 1 de enero del
    año indicado hasta la fecha actual   """
    if anio_inicio < 2000:
        raise ValueError(
            "anio_inicio debe ser un año válido igual o posterior a 2000."
        )

    fecha_inicio = datetime(
        year=anio_inicio,
        month=1,
        day=1,
    )

    fecha_fin = _fecha_actual_sin_hora()

    logger.info(
        "Bootstrap: descargando histórico desde %s hasta %s.",
        fecha_inicio.date(),
        fecha_fin.date(),
    )

    registros = _descargar_por_bloques(
        f_inicio=fecha_inicio,
        f_fin=fecha_fin,
    )

    df = _normalizar(
        pd.DataFrame(registros)
    )

    logger.info(
        "Bootstrap completo: %s sorteos válidos descargados.",
        len(df),
    )

    return df


# ============================================================
# ACTUALIZACIÓN INCREMENTAL
# ============================================================

def actualizar_incremental() -> tuple[pd.DataFrame, int]:
    """
    Descarga los sorteos recientes y los combina con el
    histórico local.

    Devuelve:
        tuple:
            - DataFrame histórico actualizado.
            - Cantidad real de id_sorteo nuevos.

    La cantidad de sorteos nuevos se calcula comparando IDs,
    no solamente restando longitudes. Esto permite detectar
    adecuadamente registros agregados cuando también hubo
    correcciones o reemplazos de registros existentes.
    """
    df_local = cargar_historico_local()

    # --------------------------------------------------------
    # Primera ejecución
    # --------------------------------------------------------

    if df_local.empty:
        df_nuevo = bootstrap_descarga_completa()

        if not df_nuevo.empty:
            guardar_historico_local(df_nuevo)

        return df_nuevo, len(df_nuevo)

    # --------------------------------------------------------
    # Descarga incremental
    # --------------------------------------------------------

    ultima_fecha = df_local["fecha_sorteo"].max()

    if pd.isna(ultima_fecha):
        logger.warning(
            "El histórico local no contiene fechas válidas. "
            "Se ejecutará nuevamente el bootstrap."
        )

        df_nuevo = bootstrap_descarga_completa()

        if not df_nuevo.empty:
            guardar_historico_local(df_nuevo)

        return df_nuevo, len(df_nuevo)

    # Se consulta desde un día antes para recuperar sorteos
    # tardíos, ajustes o correcciones publicadas por la API.
    f_inicio = (
        pd.Timestamp(ultima_fecha)
        - timedelta(days=1)
    ).to_pydatetime()

    f_fin = _fecha_actual_sin_hora()

    logger.info(
        "Actualización incremental desde %s hasta %s.",
        f_inicio.date(),
        f_fin.date(),
    )

    registros_nuevos = _descargar_por_bloques(
        f_inicio=f_inicio,
        f_fin=f_fin,
    )

    df_nuevo_bloque = _normalizar(
        pd.DataFrame(registros_nuevos)
    )

    if df_nuevo_bloque.empty:
        logger.info(
            "La API no devolvió sorteos válidos nuevos."
        )

        return df_local, 0

    # --------------------------------------------------------
    # Comparación por identificadores
    # --------------------------------------------------------

    ids_anteriores = set(
        df_local["id_sorteo"]
        .dropna()
        .astype(str)
    )

    df_combinado = pd.concat(
        [
            df_local,
            df_nuevo_bloque,
        ],
        ignore_index=True,
    )

    # Debido a que el bloque nuevo aparece después del histórico
    # local, keep="last" conservará la versión más reciente.
    df_combinado = _normalizar(df_combinado)

    ids_actualizados = set(
        df_combinado["id_sorteo"]
        .dropna()
        .astype(str)
    )

    ids_nuevos = ids_actualizados - ids_anteriores
    cantidad_nuevos = len(ids_nuevos)

    # Guardar también cuando la cantidad total no cambie, ya que
    # la API pudo corregir un resultado previamente almacenado.
    hubo_cambios = not df_combinado.equals(df_local)

    if hubo_cambios:
        guardar_historico_local(df_combinado)

    if cantidad_nuevos > 0:
        logger.info(
            "Se agregaron %s sorteos nuevos.",
            cantidad_nuevos,
        )
    elif hubo_cambios:
        logger.info(
            "No se agregaron sorteos, pero se actualizaron "
            "registros existentes."
        )
    else:
        logger.info(
            "El histórico local ya estaba actualizado."
        )

    return df_combinado, cantidad_nuevos


# ============================================================
# EJECUCIÓN DIRECTA
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    df_final, n_nuevos = actualizar_incremental()

    print(
        f"Histórico total: {len(df_final)} sorteos. "
        f"Nuevos en esta ejecución: {n_nuevos}"
    )

    if not df_final.empty:
        print("\nÚltimos sorteos registrados:")

        columnas_muestra = [
            "id_sorteo",
            "fecha_sorteo",
            "momento",
            "numero_sorteo",
            "numero_ganador",
        ]

        print(
            df_final[
                columnas_muestra
            ].tail(10).to_string(index=False)
        )