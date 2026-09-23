"""
Configuración centralizada del pipeline de Nuevos Tiempos.

Este archivo concentra:
- Rutas del proyecto.
- Configuración de la API.
- Definición de sorteos y números candidatos.
- Parámetros de ingeniería de características.
- División temporal de los datos.
- Configuración de LightGBM.
- Parámetros de validación.
- Configuración del ciclo de automatización.

El modelo utiliza una arquitectura de ranking binario:
cada sorteo se expande a 100 números candidatos, donde solamente
el número ganador tiene target = 1.
"""

from pathlib import Path


# ============================================================
# RUTAS DEL PROYECTO
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models_store"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

CORR_DIR = DATA_DIR / "correlaciones"
FEATURES_DIR = DATA_DIR / "features"
VALIDATION_DIR = DATA_DIR / "validation"


# Datos históricos originales
PARQUET_PATH = DATA_DIR / "nuevos_tiempos_historico.parquet"

# Dataset expandido:
# 100 filas candidatas por cada sorteo
CANDIDATE_FEATURES_PATH = FEATURES_DIR / "candidate_features.parquet"

# Predicciones actuales
PREDICTIONS_JSON = DATA_DIR / "predicciones_actuales.json"
PREDICTIONS_CSV = DATA_DIR / "predicciones_actuales.csv"

# Historial para medir resultados reales
HISTORIAL_PREDICCIONES_CSV = (
    DATA_DIR / "historial_predicciones.csv"
)

# Métricas de entrenamiento y validación
TRAINING_METRICS_JSON = VALIDATION_DIR / "training_metrics.json"
VALIDATION_RESULTS_CSV = VALIDATION_DIR / "validation_results.csv"
FEATURE_IMPORTANCE_CSV = VALIDATION_DIR / "feature_importance.csv"

# Reporte HTML
REPORT_HTML = REPORTS_DIR / "reporte.html"

# Archivo de logs
LOG_FILE = LOGS_DIR / "pipeline.log"


# Crear automáticamente los directorios requeridos
DIRECTORIES = (
    DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    LOGS_DIR,
    CORR_DIR,
    FEATURES_DIR,
    VALIDATION_DIR,
)

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# API JPS
# ============================================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36"
    ),
    "Accept": "application/json",
}

URL_HISTORICAL = (
    "https://integration.jps.go.cr/api/App/"
    "nuevostiempos/historical"
)

REQUEST_TIMEOUT_SECONDS = 30
MAX_REQUEST_RETRIES = 3


# ============================================================
# CONFIGURACIÓN DE LOS SORTEOS
# ============================================================

# Valores utilizados por la API de Nuevos Tiempos
MOMENTOS = [
    "manana",
    "mediaTarde",
    "tarde",
]

# Etiquetas para reportes y dashboard
MOMENTO_LABEL = {
    "manana": "Mañana",
    "mediaTarde": "Media Tarde",
    "tarde": "Tarde",
}

# Orden cronológico dentro de cada día
MOMENTO_CODE = {
    "manana": 0,
    "mediaTarde": 1,
    "tarde": 2,
}

# Horarios aproximados para mostrar en reportes
MOMENTO_HORA_APROX = {
    "manana": "12:55",
    "mediaTarde": "16:30",
    "tarde": "19:30",
}

# Números posibles del 00 al 99
NUM_CLASES = 100
NUMEROS_CANDIDATOS = list(range(NUM_CLASES))


# ============================================================
# VARIABLES TEMPORALES
# ============================================================

# Periodos utilizados para clasificar el día del mes
INICIO_MES_DIA_FINAL = 5

QUINCENA_DIA_INICIAL = 13
QUINCENA_DIA_FINAL = 17

FIN_MES_DIA_INICIAL = 26

PERIODOS_MES = (
    "inicio",
    "regular",
    "quincena",
    "fin",
)


# ============================================================
# FRECUENCIAS, RACHAS Y TEMPERATURA
# ============================================================

# Ventanas basadas en días calendario reales
ROLLING_WINDOWS_DAYS = (
    7,
    15,
    30,
    60,
    90,
)

# Ventanas utilizadas para calcular temperatura
TEMPERATURE_WINDOWS_DAYS = (
    7,
    15,
    30,
)

# Valor utilizado para evitar divisiones entre cero
EPSILON = 1e-12

# Valor inicial para candidatos que nunca han aparecido.
# Se mantiene como valor configurable para facilitar pruebas.
DIAS_SIN_APARICION_DEFAULT = 9999
SORTEOS_SIN_APARICION_DEFAULT = 9999


# ============================================================
# DIVISIÓN TEMPORAL
# ============================================================

# 85% de los sorteos más antiguos para desarrollo del modelo
TRAIN_SIZE_RATIO = 0.85

# 15% de los sorteos más recientes para prueba final
TEST_SIZE_RATIO = 0.15

# Dentro del 85% de desarrollo, se reserva un 15% para
# validación temporal y early stopping.
VALIDATION_SIZE_RATIO = 0.15

# La división debe realizarse por id_sorteo, nunca directamente
# sobre las filas del dataset expandido.
SPLIT_GROUP_COLUMN = "id_sorteo"
SPLIT_DATE_COLUMN = "fecha_sorteo"


# ============================================================
# ENTRENAMIENTO
# ============================================================

ANIO_INICIO_DESCARGA = 2024

# Mínimo de sorteos históricos por momento.
# Cada sorteo posteriormente genera 100 candidatos.
MIN_SORTEOS_PARA_ENTRENAR = 60

# Cantidad de números incluidos en el ranking final
TOP_N_PREDICCION = 10

# Reentrenar cuando ingrese esta cantidad de sorteos nuevos
REENTRENAR_CADA_N_SORTEOS_NUEVOS = 1

# Semilla global para reproducibilidad
RANDOM_STATE = 42


# ============================================================
# COLUMNAS DE FEATURES DEL MODELO
# ============================================================
# Debe coincidir exactamente con features.columnas_features_modelo(),
# ya que se usa como respaldo al cargar modelos y al construir las
# filas de predicción futura (construir_fila_prediccion).

FEATURE_COLUMNS = [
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

# Columna objetivo del dataset expandido de candidatos.
TARGET_COLUMN = "target"


# ============================================================
# PREDICCIÓN
# ============================================================

# Si es True, los scores crudos del modelo se normalizan para que
# las probabilidades de los 100 candidatos sumen 1.
NORMALIZE_CANDIDATE_SCORES = True

# Probabilidad usada como respaldo cuando los scores no se pueden
# normalizar (por ejemplo, si todos son cero o inválidos).
UNIFORM_PROBABILITY = 1.0 / NUM_CLASES




# ===================