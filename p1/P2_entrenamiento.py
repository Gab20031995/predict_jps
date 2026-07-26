import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score


def cargar_y_preparar_features(filepath: str) -> pd.DataFrame:
    """Carga el dataset guardado en Parquet y construye las variables categóricas,

    temporales y de retardo (lags) para el modelo.
    """
    df = pd.read_parquet(filepath)
    df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
    df = df.sort_values(by="fecha_sorteo").reset_index(drop=True)

    # 1. Features de Tiempo y Calendario
    df["day_of_week"] = df["fecha_sorteo"].dt.dayofweek  # 0=Lunes, 6=Domingo
    df["day_of_year"] = df["fecha_sorteo"].dt.dayofyear
    df["month"] = df["fecha_sorteo"].dt.month
    df["hour"] = df["fecha_sorteo"].dt.hour

    # Transformación Cíclica del día de la semana
    df["sin_day"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["cos_day"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    # Encodear el momento del día
    momento_map = {"manana": 0, "mediaTarde": 1, "tarde": 2}
    df["momento_code"] = df["momento"].map(momento_map).fillna(0).astype(int)

    # 2. Retardos (Lags)
    df["lag_1"] = df["numero_ganador"].shift(1)
    df["lag_2"] = df["numero_ganador"].shift(2)
    df["lag_3"] = df["numero_ganador"].shift(3)

    # Propriades del número anterior (lag_1)
    df["lag_1_es_par"] = df["lag_1"] % 2 == 0
    df["lag_1_suma_digitos"] = (df["lag_1"] // 10) + (df["lag_1"] % 10)

    # Retardo del mismo horario (Mañana con Mañana, Tarde con Tarde)
    df["lag_same_momento_1"] = df.groupby("momento_code")[
        "numero_ganador"
    ].shift(1)

    # Frecuencia móvil acumulada (últimos 10 y 30 sorteos)
    df["freq_10"] = (
        df["numero_ganador"]
        .rolling(window=10, closed="left")
        .apply(
            lambda x: (x == x.iloc[-1]).sum() if len(x) > 0 else 0, raw=False
        )
    )
    df["freq_30"] = (
        df["numero_ganador"]
        .rolling(window=30, closed="left")
        .apply(
            lambda x: (x == x.iloc[-1]).sum() if len(x) > 0 else 0, raw=False
        )
    )

    # Dropear filas iniciales con valores nulos debido a los shifts
    df_clean = df.dropna().reset_index(drop=True)
    return df_clean


def entrenar_evaluar_modelo(df: pd.DataFrame):
    """Entrena LightGBM Multiclase con división temporal estricta

    y evalúa el rendimiento del Top-1 y Top-5 contra el azar.
    """
    feature_cols = [
        "day_of_week",
        "day_of_year",
        "month",
        "hour",
        "sin_day",
        "cos_day",
        "momento_code",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_1_es_par",
        "lag_1_suma_digitos",
        "lag_same_momento_1",
        "freq_10",
        "freq_30",
    ]

    X = df[feature_cols]
    y = df["numero_ganador"].astype(int)

    # División Temporal Estricta: 85% Train, 15% Test
    split_idx = int(len(df) * 0.85)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print("\n" + "=" * 60)
    print("🤖 ENTRENANDO MODELO MULTICLASE (LightGBM)")
    print("=" * 60)
    print(f"• Dataset de Entrenamiento (Train): {len(X_train)} sorteos")
    print(f"• Dataset de Evaluación (Test):     {len(X_test)} sorteos")

    # Configuración del Modelo
    params = {
        "objective": "multiclass",
        "num_class": 100,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "verbose": -1,
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=150)

    # Predicción de probabilidades en el conjunto de prueba (Test)
    probs_test = model.predict(X_test)  # Matriz de [N, 100]

    # Top-1 Accuracy (Predicción más probable)
    preds_top1 = np.argmax(probs_test, axis=1)
    acc_top1 = accuracy_score(y_test, preds_top1)

    # Top-5 Accuracy (El ganador estuvo entre las 5 mayores probabilidades)
    top5_preds = np.argsort(probs_test, axis=1)[:, -5:]
    acc_top5 = np.mean([y_real in top5 for y_real, top5 in zip(y_test, top5_preds)])

    print("\n" + "=" * 60)
    print("📊 MÉTRICAS DE RENDIMIENTO (SOBRE EL CONJUNTO DE PRUEBA)")
    print("=" * 60)
    print(
        f"• Top-1 Accuracy Obtenida: {acc_top1:.2%}  |  (Azar teórico:"
        " 1.00%)"
    )
    print(
        f"• Top-5 Accuracy Obtenida: {acc_top5:.2%}  |  (Azar teórico:"
        " 5.00%)"
    )

    if acc_top5 > 0.06:
        print("\n⚡ El modelo muestra una ligera desviación sobre el azar.")
    else:
        print(
            "\nℹ️ El comportamiento del test valida que las probabilidades"
            " se mantienen cercanas al umbral del azar teóricamente esperado."
        )

    return model, feature_cols, df


def predecir_proximo_sorteo(model, feature_cols, df: pd.DataFrame):
    """Genera la proyección de probabilidades para el próximo sorteo."""
    ultimo_registro = df.iloc[-1]
    proxima_fecha = ultimo_registro["fecha_sorteo"] + pd.Timedelta(hours=4)

    # Determinar siguiente momento
    siguiente_momento_code = (int(ultimo_registro["momento_code"]) + 1) % 3

    # Construcción de la fila de entrada
    day_of_week = proxima_fecha.dayofweek
    nueva_fila = {
        "day_of_week": day_of_week,
        "day_of_year": proxima_fecha.dayofyear,
        "month": proxima_fecha.month,
        "hour": proxima_fecha.hour,
        "sin_day": np.sin(2 * np.pi * day_of_week / 7.0),
        "cos_day": np.cos(2 * np.pi * day_of_week / 7.0),
        "momento_code": siguiente_momento_code,
        "lag_1": ultimo_registro["numero_ganador"],
        "lag_2": ultimo_registro["lag_1"],
        "lag_3": ultimo_registro["lag_2"],
        "lag_1_es_par": ultimo_registro["numero_ganador"] % 2 == 0,
        "lag_1_suma_digitos": (ultimo_registro["numero_ganador"] // 10)
        + (ultimo_registro["numero_ganador"] % 10),
        "lag_same_momento_1": ultimo_registro["lag_1"],
        "freq_10": ultimo_registro["freq_10"],
        "freq_30": ultimo_registro["freq_30"],
    }

    df_pred = pd.DataFrame([nueva_fila])[feature_cols]
    probs_proximo = model.predict(df_pred)[0]  # Vector de 100 probabilidades

    # Obtener Top 5 con mayor probabilidad
    top5_indices = np.argsort(probs_proximo)[::-1][:5]

    momentos_nombre = ["Mañana", "Media Tarde", "Tarde"]
    print("\n" + "=" * 60)
    print("🔮 PROYECCIÓN PARA EL PRÓXIMO SORTEO")
    print("=" * 60)
    print(f"📅 Fecha estimada: {proxima_fecha.strftime('%Y-%m-%d')}")
    print(f"🕒 Edición estimable: {momentos_nombre[siguiente_momento_code]}")
    print("\n🎯 TOP 5 NÚMEROS CON MAYOR PROBABILIDAD ESTIMADA:")

    for rank, num_idx in enumerate(top5_indices, start=1):
        prob_pct = probs_proximo[num_idx] * 100
        print(f"   {rank}. Número {num_idx:02d}  --->  Probabilidad: {prob_pct:.2f}%")


if __name__ == "__main__":
    try:
        df_prepared = cargar_y_preparar_features(
            "nuevos_tiempos_historico.parquet"
        )
        modelo, features, df_limpio = entrenar_evaluar_modelo(df_prepared)
        predecir_proximo_sorteo(modelo, features, df_limpio)
    except Exception as e:
        print(f"❌ Error durante la ejecución del pipeline: {e}")