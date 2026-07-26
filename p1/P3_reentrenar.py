import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
PATH_PARQUET = "nuevos_tiempos_historico.parquet"


def construir_features_avanzadas(filepath: str) -> pd.DataFrame:
    df = pd.read_parquet(filepath)
    df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
    df = df.sort_values(by="fecha_sorteo").reset_index(drop=True)

    # 1. Calendario
    df["dia_semana"] = df["fecha_sorteo"].dt.dayofweek
    df["mes"] = df["fecha_sorteo"].dt.month
    df["hora"] = df["fecha_sorteo"].dt.hour

    momento_map = {"manana": 0, "mediaTarde": 1, "tarde": 2}
    df["momento_code"] = df["momento"].map(momento_map).fillna(0).astype(int)

    # 2. Retardos simples
    df["lag_1"] = df["numero_ganador"].shift(1)
    df["lag_2"] = df["numero_ganador"].shift(2)
    df["lag_3"] = df["numero_ganador"].shift(3)

    # 3. Propiedades del número anterior
    df["lag_1_decena"] = df["lag_1"] // 10
    df["lag_1_unidad"] = df["lag_1"] % 10
    df["lag_1_par"] = (df["lag_1"] % 2 == 0).astype(int)

    # 4. Frecuencias móviles (Últimos 15 y 50 sorteos)
    df["freq_15"] = (
        df["numero_ganador"]
        .rolling(window=15, closed="left")
        .apply(
            lambda x: (x == x.iloc[-1]).sum() if len(x) > 0 else 0, raw=False
        )
    )
    df["freq_50"] = (
        df["numero_ganador"]
        .rolling(window=50, closed="left")
        .apply(
            lambda x: (x == x.iloc[-1]).sum() if len(x) > 0 else 0, raw=False
        )
    )

    return df.dropna().reset_index(drop=True)


def ejecutar_reentrenamiento_y_backtest():
    df_full = construir_features_avanzadas(PATH_PARQUET)

    feature_cols = [
        "dia_semana",
        "mes",
        "hora",
        "momento_code",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_1_decena",
        "lag_1_unidad",
        "lag_1_par",
        "freq_15",
        "freq_50",
    ]

    fecha_target = "2026-07-25"
    df_sabado_real = df_full[
        df_full["fecha_sorteo"].dt.strftime("%Y-%m-%d") == fecha_target
    ].copy()
    df_train = df_full[
        df_full["fecha_sorteo"] < f"{fecha_target}T00:00:00"
    ].copy()

    X_train = df_train[feature_cols]
    y_train = df_train["numero_ganador"].astype(int)

    # Hiperparámetros altamente regularizados para evitar falsos picos
    params = {
        "objective": "multiclass",
        "num_class": 100,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.01,  # Aprendizaje más lento
        "num_leaves": 15,  # Árboles más simples (evita overfitting)
        "min_child_samples": 50,  # Requiere más datos por hoja
        "subsample": 0.8,  # Bagging
        "colsample_bytree": 0.8,  # Feature fraction
        "random_state": 42,
        "verbose": -1,
    }

    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=100)

    print("=" * 65)
    print("🔄 REENTRENAMIENTO CON REGULARIZACIÓN Y FRECUENCIAS MÓVILES")
    print("=" * 65)

    ediciones = [
        ("Mañana", 0, 12, 55),
        ("Media Tarde", 1, 16, 30),
        ("Tarde", 2, 19, 30),
    ]

    ultimo_reg = df_train.iloc[-1].to_dict()

    for ed_nombre, ed_code, hora, min_val in ediciones:
        dt_obj = pd.to_datetime(fecha_target)

        fila_pred = {
            "dia_semana": dt_obj.dayofweek,
            "mes": dt_obj.month,
            "hora": hora,
            "momento_code": ed_code,
            "lag_1": ultimo_reg["numero_ganador"],
            "lag_2": ultimo_reg["lag_1"],
            "lag_3": ultimo_reg["lag_2"],
            "lag_1_decena": ultimo_reg["numero_ganador"] // 10,
            "lag_1_unidad": ultimo_reg["numero_ganador"] % 10,
            "lag_1_par": int(ultimo_reg["numero_ganador"] % 2 == 0),
            "freq_15": ultimo_reg["freq_15"],
            "freq_50": ultimo_reg["freq_50"],
        }

        X_input = pd.DataFrame([fila_pred])[feature_cols]
        probs = model.predict(X_input)[0]

        top5_idx = np.argsort(probs)[::-1][:5]

        real_row = df_sabado_real[df_sabado_real["momento_code"] == ed_code]
        num_real = (
            int(real_row["numero_ganador"].values[0])
            if not real_row.empty
            else None
        )

        print(f"\n📍 Edición {ed_nombre.upper()} ({hora}:{min_val:02d}):")
        print(f"   🎯 REAL: [ Número {num_real:02d} ]")
        print("   🔮 Top 5 Re-calibrado:")

        acierto = False
        for r, num in enumerate(top5_idx, start=1):
            prob_pct = probs[num] * 100
            es_ganador = "  <--- ¡ACERTADO!" if num == num_real else ""
            if num == num_real:
                acierto = True
            print(
                f"      {r}. Número {num:02d} | Probabilidad:"
                f" {prob_pct:.2f}%{es_ganador}"
            )

        if num_real is not None:
            ultimo_reg["lag_2"] = ultimo_reg["lag_1"]
            ultimo_reg["lag_1"] = ultimo_reg["numero_ganador"]
            ultimo_reg["numero_ganador"] = num_real


if __name__ == "__main__":
    ejecutar_reentrenamiento_y_backtest()