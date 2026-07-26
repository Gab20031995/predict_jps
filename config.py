"""
Configuración centralizada del MVP de Nuevos Tiempos.
Ajusta aquí rutas, horarios y parámetros del loop sin tocar el resto del código.
"""
from pathlib import Path

# --- Rutas ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models_store"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

PARQUET_PATH = DATA_DIR / "nuevos_tiempos_historico.parquet"
PREDICTIONS_JSON = DATA_DIR / "predicciones_actuales.json"
PREDICTIONS_CSV = DATA_DIR / "predicciones_actuales.csv"
HISTORIAL_PREDICCIONES_CSV = DATA_DIR / "historial_predicciones.csv"  # para medir aciertos reales en el tiempo
CORR_DIR = DATA_DIR / "correlaciones"
REPORT_HTML = REPORTS_DIR / "reporte.html"
LOG_FILE = LOGS_DIR / "pipeline.log"

for d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR, CORR_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- API JPS ---
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )
}
URL_HISTORICAL = "https://integration.jps.go.cr/api/App/nuevostiempos/historical"

# --- Sorteos ---
# Horarios oficiales aproximados (hora Costa Rica) de cada momento del día
MOMENTOS = ["manana", "mediaTarde", "tarde"]
MOMENTO_LABEL = {"manana": "Mañana", "mediaTarde": "Media Tarde", "tarde": "Tarde"}
MOMENTO_HORA_APROX = {"manana": "12:55", "mediaTarde": "16:30", "tarde": "19:30"}
NUM_CLASES = 100  # números posibles: 00-99

# --- Loop continuo ---
POLL_INTERVAL_SECONDS = 5 * 60  # cada cuánto revisa si hay sorteo nuevo (5 min)
REINTENTO_ERROR_SECONDS = 60    # espera si falla la consulta a la API

# --- Entrenamiento ---
ANIO_INICIO_DESCARGA = 2024
MIN_SORTEOS_PARA_ENTRENAR = 60      # mínimo de sorteos por momento para entrenar
TEST_SIZE_RATIO = 0.15              # división temporal train/test
TOP_N_PREDICCION = 10               # cuántos números reportar en la predicción
REENTRENAR_CADA_N_SORTEOS_NUEVOS = 1  # reentrena cada vez que llega 1 sorteo nuevo del mismo momento

LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": NUM_CLASES,
    "metric": "multi_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 7,
    "max_depth": 3,
    "min_data_in_leaf": 40,
    "lambda_l1": 2.0,
    "lambda_l2": 2.0,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 5,
    "random_state": 42,
    "verbose": -1,
}
# Con ~900-1000 sorteos por momento repartidos en 100 clases posibles (~9-10
# ejemplos por número), un modelo muy flexible memoriza ruido y da
# probabilidades sobreconfiadas (ej. 70% a un solo número) aunque su accuracy
# real en test siga siendo igual al azar. Los parámetros de arriba son
# deliberadamente conservadores (pocas hojas, regularización L1/L2, poca
# profundidad) para evitar ese sobreajuste y que las probabilidades
# reportadas sean más honestas/realistas.
LGB_NUM_BOOST_ROUND = 120
LGB_EARLY_STOPPING_ROUNDS = 20

# --- Validación robusta (walk-forward + test de permutación) ---
N_WALKFORWARD_FOLDS = 5         # ventanas móviles de validación temporal
N_PERMUTATIONS = 200            # repeticiones del test de permutación (subir a 500-1000 para más rigor)
PERMUTATION_BOOST_ROUND = 60    # menos árboles en el test de permutación, para que sea rápido de correr
