import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
PATH_PARQUET = "nuevos_tiempos_historico.parquet"


def construir_features(filepath: str) -> pd.DataFrame:
    df = pd.read_parquet(filepath)
    df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
    df = df.sort_values(by="fecha_sorteo").reset_index(drop=True)

    df["anio"] = df["fecha_sorteo"].dt.year
    df["mes"] = df["fecha_sorteo"].dt.month
    df["dia_mes"] = df["fecha_sorteo"].dt.day
    df["dia_semana"] = df["fecha_sorteo"].dt.dayofweek
    df["dia_anio"] = df["fecha_sorteo"].dt.dayofyear
    df["hora"] = df["fecha_sorteo"].dt.hour
    df["minuto"] = df["fecha_sorteo"].dt.minute

    df["sin_dia_semana"] = np.sin(2 * np.pi * df["dia_semana"] / 7.0)
    df["cos_dia_semana"] = np.cos(2 * np.pi * df["dia_semana"] / 7.0)
    df["sin_mes"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["cos_mes"] = np.cos(2 * np.pi * df["mes"] / 12.0)

    momento_map = {"manana": 0, "mediaTarde": 1, "tarde": 2}
    df["momento_code"] = df["momento"].map(momento_map).fillna(0).astype(int)

    df["lag_1"] = df["numero_ganador"].shift(1)
    df["lag_2"] = df["numero_ganador"].shift(2)
    df["lag_3"] = df["numero_ganador"].shift(3)
    df["lag_mismo_dia_semana_1"] = df.groupby("dia_semana")[
        "numero_ganador"
    ].shift(1)
    df["lag_mismo_momento_1"] = df.groupby("momento_code")[
        "numero_ganador"
    ].shift(1)

    df["lag_1_es_par"] = (df["lag_1"] % 2 == 0).astype(int)
    df["lag_1_suma_digitos"] = (df["lag_1"] // 10) + (df["lag_1"] % 10)

    return df.dropna().reset_index(drop=True)


def ejecutar_backtest_sabado():
    df_full = construir_features(PATH_PARQUET)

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
        "momento_code",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_mismo_dia_semana_1",
        "lag_mismo_momento_1",
        "lag_1_es_par",
        "lag_1_suma_digitos",
    ]

    # 1. SEPARAR DATOS REALES DEL SÁBADO 25 DE JULIO 2026
    fecha_target = "2026-07-25"
    mask_sabado = df_full["fecha_sorteo"].dt.strftime("%Y-%m-%d") == fecha_target

    df_sabado_real = df_full[mask_sabado].copy()
    df_train_hasta_viernes = df_full[
        df_full["fecha_sorteo"] < f"{fecha_target}T00:00:00"
    ].copy()

    print("=" * 65)
    print("🧪 EJECUTANDO BACKTESTING A CIEGAS (SÁBADO 25 DE JULIO 2026)")
    print("=" * 65)
    print(
        f"• Sorteos de entrenamiento (Hasta Viernes 24):"
        f" {len(df_train_hasta_viernes)}"
    )
    print(
        f"• Sorteos reales a evaluar (Sábado 25):"
        f" {len(df_sabado_real)} ediciones\n"
    )

    # 2. ENTRENAR MODELO ÚNICAMENTE CON EL PASADO (HASTA VIERNES)
    X_train = df_train_hasta_viernes[feature_cols]
    y_train = df_train_hasta_viernes["numero_ganador"].astype(int)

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

    # 3. GENERAR PREDICCIÓN A CIEGAS Y COMPARAR CON LA REALIDAD
    ediciones = [
        ("Mañana", 0, 12, 55),
        ("Media Tarde", 1, 16, 30),
        ("Tarde", 2, 19, 30),
    ]

    ultimo_reg = df_train_hasta_viernes.iloc[-1].to_dict()

    print("=" * 65)
    print("📊 RESULTADOS DE COMPARACIÓN: PREDICCIÓN VS REALIDAD")
    print("=" * 65)

    for ed_nombre, ed_code, hora, min_val in ediciones:
        dt_obj = pd.to_datetime(fecha_target)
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

        # Extraer el resultado real si existe en el dataset del sábado
        real_row = df_sabado_real[df_sabado_real["momento_code"] == ed_code]
        if not real_row.empty:
            num_real = int(real_row["numero_ganador"].values[0])
            txt_real = f"Número {num_real:02d}"
        else:
            num_real = None
            txt_real = "No registrado"

        print(f"\n📍 Edición {ed_nombre.upper()} ({hora}:{min_val:02d}):")
        print(f"   🎯 RESULTADO REAL EN TÓMBOLA: [ {txt_real} ]")
        print("   🔮 Top 5 Proyectado por el Modelo:")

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

        if acierto:
            print("   ✅ ÉXITO: El número ganador estuvo dentro del Top 5.")
        else:
            print("   ❌ SIN ACIERTO: El número real no entró en el Top 5.")

        # Actualizar la cadena con el número REAL que salió
        if num_real is not None:
            ultimo_reg["lag_2"] = ultimo_reg["lag_1"]
            ultimo_reg["lag_1"] = ultimo_reg["numero_ganador"]
            ultimo_reg["numero_ganador"] = num_real


if __name__ == "__main__":
    ejecutar_backtest_sabado()