import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import chi2_contingency
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

PATH_PARQUET = "nuevos_tiempos_historico.parquet"


# ==========================================
# 1. FEATURE ENGINEERING AMPLIADO
# ==========================================
def construir_features_avanzadas(filepath: str) -> pd.DataFrame:
    df = pd.read_parquet(filepath)
    df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
    df = df.sort_values(by="fecha_sorteo").reset_index(drop=True)

    # A. Componentes de Fecha, Día, Mes, Año, Hora, Minutos
    df["anio"] = df["fecha_sorteo"].dt.year
    df["mes"] = df["fecha_sorteo"].dt.month
    df["dia_mes"] = df["fecha_sorteo"].dt.day
    df["dia_semana"] = df["fecha_sorteo"].dt.dayofweek  # 0=Lunes ... 6=Domingo
    df["dia_anio"] = df["fecha_sorteo"].dt.dayofyear
    df["hora"] = df["fecha_sorteo"].dt.hour
    df["minuto"] = df["fecha_sorteo"].dt.minute

    # B. Variables Cíclicas (Seno / Coseno)
    df["sin_dia_semana"] = np.sin(2 * np.pi * df["dia_semana"] / 7.0)
    df["cos_dia_semana"] = np.cos(2 * np.pi * df["dia_semana"] / 7.0)
    df["sin_mes"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["cos_mes"] = np.cos(2 * np.pi * df["mes"] / 12.0)
    df["sin_hora"] = np.sin(2 * np.pi * df["hora"] / 24.0)
    df["cos_hora"] = np.cos(2 * np.pi * df["hora"] / 24.0)

    # C. Causalidad y Momento (0=Mañana, 1=Media Tarde, 2=Tarde)
    momento_map = {"manana": 0, "mediaTarde": 1, "tarde": 2}
    df["momento_code"] = df["momento"].map(momento_map).fillna(0).astype(int)

    # D. Retardos Secuenciales (Lags Generales)
    df["lag_1"] = df["numero_ganador"].shift(1)
    df["lag_2"] = df["numero_ganador"].shift(2)
    df["lag_3"] = df["numero_ganador"].shift(3)

    # E. Retardos por Día de la Semana Específico (ej. mismo día semana pasada)
    df["lag_mismo_dia_semana_1"] = df.groupby("dia_semana")[
        "numero_ganador"
    ].shift(1)

    # F. Retardos por Edición Específica (Mañana con Mañana anterior)
    df["lag_mismo_momento_1"] = df.groupby("momento_code")[
        "numero_ganador"
    ].shift(1)

    # G. Propiedades del Último Número (lag_1)
    df["lag_1_es_par"] = (df["lag_1"] % 2 == 0).astype(int)
    df["lag_1_suma_digitos"] = (df["lag_1"] // 10) + (df["lag_1"] % 10)

    df_clean = df.dropna().reset_index(drop=True)
    return df_clean


# ==========================================
# 2. MATRIZ DE CORRELACIÓN COMPLETA
# ==========================================
def cramers_v(x, y):
    """Calcula la correlación/asociación de Cramer's V entre variables categóricas."""
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    if min((kcorr - 1), (rcorr - 1)) == 0:
        return 0.0
    return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))


def calcular_matriz_correlaciones(df: pd.DataFrame, feature_cols: list):
    print("\n" + "=" * 65)
    print("📈 ANÁLISIS DE CORRELACIÓN DE VARIABLES VS NÚMERO GANADOR")
    print("=" * 65)

    correlaciones = []
    target = df["numero_ganador"]

    for col in feature_cols:
        # Si es numérica continua o discreta
        corr_val = df[col].corr(target)
        correlaciones.append({"Variable": col, "Correlación (Pearson)": corr_val})

    df_corr = pd.DataFrame(correlaciones).sort_values(
        by="Correlación (Pearson)", key=abs, ascending=False
    )
    print(df_corr.to_string(index=False))


# ==========================================
# 3. ENTRENAMIENTO Y PROYECCIÓN SECUENCIAL
# ==========================================
def entrenar_modelo_lgb(df: pd.DataFrame, feature_cols: list):
    X = df[feature_cols]
    y = df["numero_ganador"].astype(int)

    split_idx = int(len(df) * 0.85)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    params = {
        "objective": "multiclass",
        "num_class": 100,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "random_state": 42,
        "verbose": -1,
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=150)

    # Evaluación en Test
    probs_test = model.predict(X_test)
    top1_preds = np.argmax(probs_test, axis=1)
    acc_top1 = accuracy_score(y_test, top1_preds)

    top5_preds = np.argsort(probs_test, axis=1)[:, -5:]
    acc_top5 = np.mean(
        [y_real in top5 for y_real, top5 in zip(y_test, top5_preds)]
    )

    print("\n" + "=" * 65)
    print("📊 DESEMPEÑO DEL MODELO EN EL CONJUNTO DE TEST")
    print("=" * 65)
    print(f"• Top-1 Accuracy: {acc_top1:.2%} (Azar: 1.00%)")
    print(f"• Top-5 Accuracy: {acc_top5:.2%} (Azar: 5.00%)")

    return model


def proyectar_proximos_sorteos_dia(
    model, df_historico: pd.DataFrame, feature_cols: list, fecha_objetivo: str
):
    """Genera las predicciones actualizadas condicionalmente para las 3 ediciones

    (Mañana, Media Tarde, Tarde) de la fecha seleccionada.
    """
    dt_obj = pd.to_datetime(fecha_objetivo)
    nombre_dia = [
        "Lunes",
        "Martes",
        "Miércoles",
        "Jueves",
        "Viernes",
        "Sábado",
        "Domingo",
    ][dt_obj.dayofweek]

    print("\n" + "=" * 65)
    print(
        f"🔮 PROYECCIÓN CONDICIONAL EN CADENA PARA EL {nombre_dia.upper()}"
        f" {dt_obj.strftime('%Y-%m-%d')}"
    )
    print("=" * 65)

    ediciones = [
        ("Mañana", 0, 12, 55),
        ("Media Tarde", 1, 16, 30),
        ("Tarde", 2, 19, 30),
    ]

    ultimo_reg = df_historico.iloc[-1].to_dict()

    for ed_nombre, ed_code, hora, min_val in ediciones:
        # Construir vector de entrada con la información acumulada hasta el momento
        dia_semana = dt_obj.dayofweek
        fila_pred = {
            "anio": dt_obj.year,
            "mes": dt_obj.month,
            "dia_mes": dt_obj.day,
            "dia_semana": dia_semana,
            "dia_anio": dt_obj.dayofyear,
            "hora": hora,
            "minuto": min_val,
            "sin_dia_semana": np.sin(2 * np.pi * dia_semana / 7.0),
            "cos_dia_semana": np.cos(2 * np.pi * dia_semana / 7.0),
            "sin_mes": np.sin(2 * np.pi * dt_obj.month / 12.0),
            "cos_mes": np.cos(2 * np.pi * dt_obj.month / 12.0),
            "sin_hora": np.sin(2 * np.pi * hora / 24.0),
            "cos_hora": np.cos(2 * np.pi * hora / 24.0),
            "momento_code": ed_code,
            "lag_1": ultimo_reg["numero_ganador"],
            "lag_2": ultimo_reg["lag_1"],
            "lag_3": ultimo_reg["lag_2"],
            "lag_mismo_dia_semana_1": ultimo_reg["lag_mismo_dia_semana_1"],
            "lag_mismo_momento_1": ultimo_reg["lag_mismo_momento_1"],
            "lag_1_es_par": int(ultimo_reg["numero_ganador"] % 2 == 0),
            "lag_1_suma_digitos": (ultimo_reg["numero_ganador"] // 10)
            + (ultimo_reg["numero_ganador"] % 10),
        }

        X_input = pd.DataFrame([fila_pred])[feature_cols]
        probs = model.predict(X_input)[0]

        top5_idx = np.argsort(probs)[::-1][:5]

        print(f"\n📍 Edición de la {ed_nombre.upper()} ({hora}:{min_val:02d}):")
        for r, num in enumerate(top5_idx, start=1):
            print(
                f"   {r}. Número {num:02d}  --->  Probabilidad Estimada:"
                f" {probs[num]*100:.2f}%"
            )

        # Actualización condicional simulada para la siguiente edición del día
        num_mas_probable = top5_idx[0]
        ultimo_reg["lag_2"] = ultimo_reg["lag_1"]
        ultimo_reg["lag_1"] = ultimo_reg["numero_ganador"]
        ultimo_reg["numero_ganador"] = num_mas_probable


if __name__ == "__main__":
    df_feat = construir_features_avanzadas(PATH_PARQUET)

    feature_cols = [
        "anio",
        "mes",
        "dia_mes",
        "dia_semana",
        "dia_anio",
        "hora",
        "minuto",
        "sin_dia_semana",
        "cos_dia_semana",
        "sin_mes",
        "cos_mes",
        "sin_hora",
        "cos_hora",
        "momento_code",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_mismo_dia_semana_1",
        "lag_mismo_momento_1",
        "lag_1_es_par",
        "lag_1_suma_digitos",
    ]

    # 1. Calcular matriz de correlaciones
    calcular_matriz_correlaciones(df_feat, feature_cols)

    # 2. Entrenar modelo
    modelo_lgb = entrenar_modelo_lgb(df_feat, feature_cols)

    # 3. Proyectar para un día futuro específico (ejemplo: Próximo Domingo)
    proyectar_proximos_sorteos_dia(
        modelo_lgb,
        df_feat,
        feature_cols,
        fecha_objetivo="2026-07-26",
    )