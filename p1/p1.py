from datetime import datetime, timedelta
import time
import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )
}
URL_HISTORICAL = "https://integration.jps.go.cr/api/App/nuevostiempos/historical"


def descargar_rango_semanal(f_inicio: datetime, f_fin: datetime) -> list[dict]:
    """Consulta el endpoint /historical para un rango corto de fechas (YYYY-MM-DD)."""
    params = {
        "fechaInicio": f"{f_inicio.strftime('%Y-%m-%d')}T00:00:00",
        "fechaFin": f"{f_fin.strftime('%Y-%m-%d')}T23:59:59",
    }

    try:
        response = requests.get(
            URL_HISTORICAL, params=params, headers=HEADERS, timeout=20
        )
        if response.status_code != 200:
            return []

        data = response.json()
        if not isinstance(data, list):
            return []

        registros = []
        for dia_item in data:
            for momento in ["manana", "mediaTarde", "tarde"]:
                sorteo = dia_item.get(momento)
                if (
                    sorteo
                    and isinstance(sorteo, dict)
                    and sorteo.get("numero") is not None
                ):
                    registros.append(
                        {
                            "fecha_sorteo": sorteo.get("fecha"),
                            "momento": momento,
                            "numero_sorteo": sorteo.get("numeroSorteo"),
                            "numero_ganador": sorteo.get("numero"),
                            "megan_numero": sorteo.get("meganNumero"),
                            "color_bolita": sorteo.get("colorBolita"),
                            "descripcion_bolita": sorteo.get(
                                "descripcionBolita"
                            ),
                        }
                    )
        return registros
    except Exception:
        return []


def descargar_historico_completo(anio_inicio: int = 2024) -> pd.DataFrame:
    """Recorre desde el 1 de enero de anio_inicio hasta hoy en bloques de 7 días."""
    fecha_actual = datetime.now()
    fecha_cursor = datetime(anio_inicio, 1, 1)

    todos_los_registros = []
    print(f" Descargando historial completo desde {anio_inicio} hasta hoy...")

    while fecha_cursor <= fecha_actual:
        fecha_fin_bloque = min(fecha_cursor + timedelta(days=6), fecha_actual)

        f_ini_str = fecha_cursor.strftime("%Y-%m-%d")
        f_fin_str = fecha_fin_bloque.strftime("%Y-%m-%d")

        print(
            f"   ⏳ Descargando semana: {f_ini_str} a {f_fin_str}...",
            end="\r",
        )

        registros_semana = descargar_rango_semanal(
            fecha_cursor, fecha_fin_bloque
        )
        todos_los_registros.extend(registros_semana)

        # Avanzar al siguiente bloque
        fecha_cursor = fecha_fin_bloque + timedelta(days=1)
        time.sleep(0.1)  # Pausa liviana para no saturar la red

    print("\n Completa la descarga de todo el periodo.")

    df = pd.DataFrame(todos_los_registros)
    if not df.empty:
        df["fecha_sorteo"] = pd.to_datetime(df["fecha_sorteo"])
        # Eliminar duplicados si coinciden números de sorteo y ordenar cronológicamente
        df = (
            df.drop_duplicates(subset=["numero_sorteo"])
            .sort_values(by="fecha_sorteo")
            .reset_index(drop=True)
        )

    return df


if __name__ == "__main__":
    try:
        # Descargamos todo el histórico disponible desde 2024
        df_historico = descargar_historico_completo(anio_inicio=2024)

        total_sorteos = len(df_historico)
        print("\n" + "=" * 60)
        print(f"📊 DATASET CONSOLIDADO: {total_sorteos} sorteos")
        if not df_historico.empty:
            print(
                f"📅 Desde: {df_historico['fecha_sorteo'].min().strftime('%Y-%m-%d %H:%M')}"
            )
            print(
                f"📅 Hasta: {df_historico['fecha_sorteo'].max().strftime('%Y-%m-%d %H:%M')}"
            )
        print("=" * 60)

        # Guardar en archivo Parquet optimizado
        df_historico.to_parquet(
            "nuevos_tiempos_historico.parquet", index=False
        )
        print(
            "💾 Dataset guardado exitosamente en"
            " 'nuevos_tiempos_historico.parquet'\n"
        )

    except Exception as e:
        print(f"\n❌ Ocurrió un error inesperado: {e}")