"""
report.py
---------
Genera un reporte HTML autocontenido (un solo archivo, gráficos embebidos en
base64) con:
  - Predicciones actuales por momento (Mañana / Media Tarde / Tarde)
  - Métricas reales del modelo vs. el azar teórico (honestidad ante todo)
  - Heatmap de correlación numérica
  - Heatmap de asociación categórica (Cramér's V)
  - Distribución del número ganador por día de la semana
  - Resultado del test estadístico (Kruskal-Wallis) por día de semana
"""
from __future__ import annotations

import base64
import io
import json
import logging
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

logger = logging.getLogger("nt.report")


def _fig_a_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _grafico_heatmap(df_corr: pd.DataFrame, titulo: str, cmap: str = "RdBu_r") -> str:
    fig, ax = plt.subplots(figsize=(max(6, len(df_corr.columns) * 0.6), max(5, len(df_corr.columns) * 0.5)))
    im = ax.imshow(df_corr.values.astype(float), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(df_corr.columns)))
    ax.set_xticklabels(df_corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(df_corr.index)))
    ax.set_yticklabels(df_corr.index, fontsize=8)
    for i in range(len(df_corr.index)):
        for j in range(len(df_corr.columns)):
            val = df_corr.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6, color="black")
    ax.set_title(titulo, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return _fig_a_base64(fig)


def _grafico_barras_prediccion(pred: dict) -> str:
    nums = [f"{d['numero']:02d}" for d in pred["top_numeros"]]
    probs = [d["probabilidad"] * 100 for d in pred["top_numeros"]]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(nums, probs, color="#2563eb")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Azar teórico (1%)")
    ax.set_ylabel("Probabilidad estimada (%)")
    ax.set_title(f"{pred['momento_label']} — {pred['fecha_estimada']} ~{pred['hora_aproximada']}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_a_base64(fig)


def _grafico_distribucion_dia_semana(resumen_por_dia: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(resumen_por_dia.index, resumen_por_dia["mean"], yerr=resumen_por_dia["std"], color="#16a34a", capsize=4)
    ax.axhline(49.5, color="gray", linestyle="--", linewidth=1, label="Promedio teórico uniforme (49.5)")
    ax.set_ylabel("Número ganador promedio")
    ax.set_title("Promedio del número ganador por día de la semana")
    ax.legend(fontsize=8)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    return _fig_a_base64(fig)


def _grafico_permutacion(resumen_permutacion: dict) -> str:
    momentos = [m for m in config.MOMENTOS if resumen_permutacion.get(m, {}).get("ok")]
    reales = [resumen_permutacion[m]["accuracy_real_top5"] * 100 for m in momentos]
    nulas = [resumen_permutacion[m]["accuracy_nula_media"] * 100 for m in momentos]
    nulas_std = [resumen_permutacion[m]["accuracy_nula_std"] * 100 for m in momentos]
    labels = [config.MOMENTO_LABEL[m] for m in momentos]

    x = range(len(momentos))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar([i - 0.18 for i in x], reales, width=0.36, label="Accuracy real (Top-5)", color="#2563eb")
    ax.bar([i + 0.18 for i in x], nulas, width=0.36, yerr=nulas_std, capsize=4,
           label="Accuracy con etiquetas al azar (media ± std)", color="#9ca3af")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Top-5 accuracy (%)")
    ax.set_title("Test de permutación: modelo real vs. etiquetas barajadas")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_a_base64(fig)


def _grafico_walk_forward(df_wf: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for momento, sub in df_wf.groupby("momento"):
        ax.plot(sub["fold"], sub["top5_modelo"] * 100, marker="o", label=f"{config.MOMENTO_LABEL[momento]} (modelo)")
        ax.plot(sub["fold"], sub["top5_baseline_frecuencia"] * 100, marker="x", linestyle="--",
                label=f"{config.MOMENTO_LABEL[momento]} (baseline)")
    ax.axhline(5.0, color="gray", linestyle=":", linewidth=1, label="Azar teórico (5%)")
    ax.set_xlabel("Ventana (fold)")
    ax.set_ylabel("Top-5 accuracy (%)")
    ax.set_title("Walk-forward: modelo vs. baseline de frecuencia por ventana temporal")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return _fig_a_base64(fig)



def _cargar_validacion_robusta() -> tuple:
    """Carga los resultados de validation.py si ya se corrieron (opcional)."""
    df_wf = None
    resumen_perm = None
    wf_path = config.DATA_DIR / "validacion_walk_forward.csv"
    perm_path = config.DATA_DIR / "validacion_permutacion.json"
    if wf_path.exists():
        df_wf = pd.read_csv(wf_path)
    if perm_path.exists():
        with open(perm_path, encoding="utf-8") as fh:
            resumen_perm = json.load(fh)
    return df_wf, resumen_perm


def _cargar_metricas_modelos() -> dict:
    metricas = {}
    for momento in config.MOMENTOS:
        path = config.MODELS_DIR / f"metricas_{momento}.json"
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                metricas[momento] = json.load(fh)
    return metricas


def _tabla_html(df: pd.DataFrame) -> str:
    return df.to_html(classes="tabla", border=0)


def generar_reporte(df_features: pd.DataFrame, predicciones: dict, resultados_correlacion: dict, n_sorteos_nuevos: int = 0) -> str:
    metricas_modelos = _cargar_metricas_modelos()

    graf_corr_num = _grafico_heatmap(resultados_correlacion["corr_num_pearson"], "Correlación numérica (Pearson)")
    graf_corr_cat = _grafico_heatmap(
        resultados_correlacion["corr_cat"].astype(float), "Asociación categórica (Cramér's V)", cmap="Blues"
    )
    graf_dow = _grafico_distribucion_dia_semana(resultados_correlacion["por_dia_semana"]["resumen_por_dia"])

    graficos_prediccion = {m: _grafico_barras_prediccion(p) for m, p in predicciones.items()}

    kw = resultados_correlacion["por_dia_semana"]
    kw_p = kw["kruskal_wallis_p_value"]
    kw_texto = (
        f"H={kw['kruskal_wallis_h']:.3f}, p-value={kw_p:.4f}. "
        + ("⚠️ p < 0.05: hay diferencia estadísticamente significativa entre días (revisar con cautela, puede ser ruido)."
           if kw_p is not None and kw_p < 0.05
           else "✅ p ≥ 0.05: NO hay evidencia de que el día de la semana influya en el número (comportamiento esperado de un sorteo aleatorio).")
    )

    filas_metricas = []
    for momento in config.MOMENTOS:
        m = metricas_modelos.get(momento)
        if not m:
            continue
        supera = m.get("supera_azar_top5")
        filas_metricas.append(
            f"<tr><td>{config.MOMENTO_LABEL[momento]}</td><td>{m['n_train']}</td><td>{m['n_test']}</td>"
            f"<td>{(m.get('top1_accuracy') or 0)*100:.2f}%</td><td>{(m.get('top5_accuracy') or 0)*100:.2f}%</td>"
            f"<td>{m['top5_azar_teorico']*100:.2f}%</td>"
            f"<td>{'Sí ⚠️' if supera else 'No (esperado)'}</td></tr>"
        )
    tabla_metricas = (
        "<table class='tabla'><tr><th>Momento</th><th>Train</th><th>Test</th>"
        "<th>Top-1 real</th><th>Top-5 real</th><th>Top-5 azar teórico</th><th>¿Supera azar?</th></tr>"
        + "".join(filas_metricas) + "</table>"
    )

    secciones_prediccion = ""
    for momento in config.MOMENTOS:
        if momento not in predicciones:
            continue
        p = predicciones[momento]
        tabla_top = "".join(
            f"<tr><td>{i+1}</td><td>{d['numero']:02d}</td><td>{d['probabilidad']*100:.2f}%</td></tr>"
            for i, d in enumerate(p["top_numeros"])
        )
        secciones_prediccion += f"""
        <div class="card">
          <h3>{p['momento_label']} — próximo sorteo estimado {p['fecha_estimada']} (~{p['hora_aproximada']})</h3>
          <img src="data:image/png;base64,{graficos_prediccion[momento]}" />
          <table class='tabla'><tr><th>#</th><th>Número</th><th>Probabilidad</th></tr>{tabla_top}</table>
        </div>
        """

    # --- Validación robusta (opcional: solo si ya se corrió `python validation.py`) ---
    df_wf, resumen_perm = _cargar_validacion_robusta()
    seccion_validacion = ""
    if df_wf is not None or resumen_perm is not None:
        partes = ["<h2>🧪 Validación robusta: ¿hay señal real o es azar?</h2>",
                   "<div class='disclaimer'>Estas dos pruebas son más estrictas que un solo split "
                   "train/test: comparan el modelo contra un baseline de frecuencia en varias "
                   "ventanas de tiempo, y contra un modelo entrenado con etiquetas completamente "
                   "barajadas (para saber si el accuracy real es distinguible del puro azar).</div>"]

        if df_wf is not None and not df_wf.empty:
            graf_wf = _grafico_walk_forward(df_wf)
            resumen_wf = (
                df_wf.groupby("momento")
                .agg(folds=("fold", "count"), veces_supera_baseline=("modelo_supera_baseline", "sum"),
                     diff_promedio=("diferencia_modelo_menos_baseline", "mean"))
            )
            partes.append(f"""
            <div class="card">
              <h3>Walk-forward validation (ventanas móviles)</h3>
              <img src="data:image/png;base64,{graf_wf}" />
              {_tabla_html(resumen_wf)}
              {_tabla_html(df_wf)}
            </div>
            """)

        if resumen_perm is not None:
            graf_perm = _grafico_permutacion(resumen_perm)
            filas_perm = "".join(
                f"<tr><td>{config.MOMENTO_LABEL.get(m, m)}</td>"
                f"<td>{r.get('accuracy_real_top5', 0)*100:.2f}%</td>"
                f"<td>{r.get('accuracy_nula_media', 0)*100:.2f}%</td>"
                f"<td>{r.get('p_value', 1):.4f}</td>"
                f"<td>{'Sí ⚠️' if r.get('hay_evidencia_de_senal_real') else 'No (esperado)'}</td></tr>"
                for m, r in resumen_perm.items() if r.get("ok")
            )
            tabla_perm = (
                "<table class='tabla'><tr><th>Momento</th><th>Accuracy real (Top-5)</th>"
                "<th>Accuracy con etiquetas al azar (media)</th><th>p-value</th>"
                "<th>¿Evidencia de señal real?</th></tr>" + filas_perm + "</table>"
            )
            partes.append(f"""
            <div class="card">
              <h3>Test de permutación</h3>
              <img src="data:image/png;base64,{graf_perm}" />
              {tabla_perm}
            </div>
            """)

        seccion_validacion = "".join(partes)
    else:
        seccion_validacion = (
            "<h2>🧪 Validación robusta</h2>"
            "<div class='disclaimer'>Todavía no se ha corrido <code>python validation.py</code>. "
            "Ejecútalo para ver el walk-forward validation y el test de permutación en este reporte.</div>"
        )


    html = f"""
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Reporte Nuevos Tiempos — MVP</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; background:#f7f8fa; color:#1f2430; margin:0; padding:24px; }}
  h1 {{ font-size: 1.6rem; }}
  h2 {{ margin-top: 40px; border-bottom: 2px solid #e2e5ea; padding-bottom: 6px; }}
  .disclaimer {{ background:#fff7ed; border:1px solid #fb923c; padding:14px 18px; border-radius:8px; margin:16px 0; font-size:0.92rem; }}
  .grid {{ display:flex; flex-wrap:wrap; gap:20px; }}
  .card {{ background:white; border-radius:10px; padding:16px; box-shadow:0 1px 4px rgba(0,0,0,0.08); flex:1; min-width:320px; }}
  img {{ max-width:100%; height:auto; }}
  table.tabla {{ border-collapse:collapse; width:100%; font-size:0.85rem; margin-top:8px; }}
  table.tabla th, table.tabla td {{ border:1px solid #e2e5ea; padding:6px 10px; text-align:left; }}
  table.tabla th {{ background:#f1f3f6; }}
  .meta {{ color:#6b7280; font-size:0.85rem; }}
</style>
</head>
<body>
  <h1>🎲 Reporte Nuevos Tiempos — MVP Predictivo</h1>
  <p class="meta">Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Sorteos en histórico: {len(df_features)} | Sorteos nuevos esta corrida: {n_sorteos_nuevos}</p>

  <div class="disclaimer">
    <strong>⚠️ Lectura honesta de resultados:</strong> Nuevos Tiempos es un sorteo aleatorio.
    Estadísticamente, el modelo NO debería predecir mejor que el azar (1% Top-1, 5% Top-5) de
    forma sostenida. Este reporte muestra las métricas reales para que puedan verificarlo ustedes
    mismos, en lugar de asumir que "el modelo funciona". Úsenlo como herramienta de análisis
    exploratorio de datos, no como garantía de predicción.
  </div>

  <h2>🔮 Predicciones actuales por sorteo</h2>
  <div class="grid">
    {secciones_prediccion}
  </div>

  <h2>📈 Desempeño real del modelo vs. azar teórico</h2>
  {tabla_metricas}

  <h2>🔗 Correlación de variables numéricas</h2>
  <div class="card"><img src="data:image/png;base64,{graf_corr_num}" /></div>

  <h2>🔗 Asociación de variables categóricas (Cramér's V)</h2>
  <div class="card"><img src="data:image/png;base64,{graf_corr_cat}" /></div>

  <h2>📅 Correlación por día de la semana</h2>
  <div class="card">
    <img src="data:image/png;base64,{graf_dow}" />
    <p><strong>Test Kruskal-Wallis:</strong> {kw_texto}</p>
    {_tabla_html(resultados_correlacion['por_dia_semana']['resumen_por_dia'])}
  </div>

  <h2>🕐 Correlación con componentes de fecha/hora</h2>
  <div class="card">{_tabla_html(resultados_correlacion['por_fecha'])}</div>

  {seccion_validacion}

</body>
</html>
"""
    config.REPORT_HTML.write_text(html, encoding="utf-8")
    logger.info("Reporte HTML generado en %s", config.REPORT_HTML)
    return str(config.REPORT_HTML)
