"""report.py
---------
Genera un reporte HTML autocontenido rediseñado con TailwindCSS y Chart.js con:
  - Predicciones actuales por momento (Mañana / Media Tarde / Tarde)
  - Métricas reales del modelo vs. el azar teórico
  - Heatmap de correlación numérica
  - Heatmap de asociación categórica (Cramér's V)
  - Distribución del número ganador por día de la semana
  - Resultado del test estadístico (Kruskal-Wallis) por día de semana
  - Sección de validación robusta (Walk-forward + Test de Permutación)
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


def _grafico_heatmap(
    df_corr: pd.DataFrame, titulo: str, cmap: str = "RdBu_r"
) -> str:
    fig, ax = plt.subplots(
        figsize=(
            max(6, len(df_corr.columns) * 0.6),
            max(5, len(df_corr.columns) * 0.5),
        )
    )
    im = ax.imshow(df_corr.values.astype(float), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(df_corr.columns)))
    ax.set_xticklabels(df_corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(df_corr.index)))
    ax.set_yticklabels(df_corr.index, fontsize=8)
    for i in range(len(df_corr.index)):
        for j in range(len(df_corr.columns)):
            val = df_corr.values[i, j]
            if pd.notna(val):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="black",
                )
    ax.set_title(titulo, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return _fig_a_base64(fig)


def _grafico_distribucion_dia_semana(resumen_por_dia: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(
        resumen_por_dia.index,
        resumen_por_dia["mean"],
        yerr=resumen_por_dia["std"],
        color="#16a34a",
        capsize=4,
    )
    ax.axhline(
        49.5,
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Promedio teórico uniforme (49.5)",
    )
    ax.set_ylabel("Número ganador promedio")
    ax.set_title("Promedio del número ganador por día de la semana")
    ax.legend(fontsize=8)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    return _fig_a_base64(fig)


def _grafico_permutacion(resumen_permutacion: dict) -> str:
    momentos = [
        m for m in config.MOMENTOS if resumen_permutacion.get(m, {}).get("ok")
    ]
    reales = [
        resumen_permutacion[m]["accuracy_real_top5"] * 100 for m in momentos
    ]
    nulas = [
        resumen_permutacion[m]["accuracy_nula_media"] * 100 for m in momentos
    ]
    nulas_std = [
        resumen_permutacion[m]["accuracy_nula_std"] * 100 for m in momentos
    ]
    labels = [config.MOMENTO_LABEL[m] for m in momentos]

    x = range(len(momentos))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(
        [i - 0.18 for i in x],
        reales,
        width=0.36,
        label="Accuracy real (Top-5)",
        color="#2563eb",
    )
    ax.bar(
        [i + 0.18 for i in x],
        nulas,
        width=0.36,
        yerr=nulas_std,
        capsize=4,
        label="Accuracy con etiquetas al azar (media ± std)",
        color="#9ca3af",
    )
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
        ax.plot(
            sub["fold"],
            sub["top5_modelo"] * 100,
            marker="o",
            label=f"{config.MOMENTO_LABEL[momento]} (modelo)",
        )
        ax.plot(
            sub["fold"],
            sub["top5_baseline_frecuencia"] * 100,
            marker="x",
            linestyle="--",
            label=f"{config.MOMENTO_LABEL[momento]} (baseline)",
        )
    ax.axhline(
        5.0,
        color="gray",
        linestyle=":",
        linewidth=1,
        label="Azar teórico (5%)",
    )
    ax.set_xlabel("Ventana (fold)")
    ax.set_ylabel("Top-5 accuracy (%)")
    ax.set_title(
        "Walk-forward: modelo vs. baseline de frecuencia por ventana temporal"
    )
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return _fig_a_base64(fig)


def _cargar_validacion_robusta() -> tuple:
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


def _tabla_html_tailiwind(df: pd.DataFrame) -> str:
    html = df.to_html(
        classes="w-full text-xs text-left border-collapse", border=0
    )
    html = html.replace(
        "<th>",
        '<th class="bg-slate-800/80 text-slate-300 font-semibold px-3 py-2 border border-slate-700">',
    )
    html = html.replace(
        "<td>", '<td class="px-3 py-2 border border-slate-800 text-slate-300">'
    )
    return f'<div class="overflow-x-auto my-2">{html}</div>'


def generar_reporte(
    df_features: pd.DataFrame,
    predicciones: dict,
    resultados_correlacion: dict,
    n_sorteos_nuevos: int = 0,
) -> str:
    metricas_modelos = _cargar_metricas_modelos()

    graf_corr_num = _grafico_heatmap(
        resultados_correlacion["corr_num_pearson"],
        "Correlación numérica (Pearson)",
    )
    graf_corr_cat = _grafico_heatmap(
        resultados_correlacion["corr_cat"].astype(float),
        "Asociación categórica (Cramér's V)",
        cmap="Blues",
    )
    graf_dow = _grafico_distribucion_dia_semana(
        resultados_correlacion["por_dia_semana"]["resumen_por_dia"]
    )

    kw = resultados_correlacion["por_dia_semana"]
    kw_p = kw["kruskal_wallis_p_value"]
    kw_texto = f"H={kw['kruskal_wallis_h']:.3f}, p-value={kw_p:.4f}. " + (
        "⚠️ p < 0.05: hay diferencia estadísticamente significativa entre días (revisar con cautela, puede ser ruido)."
        if kw_p is not None and kw_p < 0.05
        else "✅ p ≥ 0.05: NO hay evidencia de que el día de la semana influya en el número (comportamiento esperado de un sorteo aleatorio)."
    )

    # Filas de tabla métricas
    filas_metricas = []
    for momento in config.MOMENTOS:
        m = metricas_modelos.get(momento)
        if not m:
            continue
        supera = m.get("supera_azar_top5")
        filas_metricas.append(
            f'<tr class="border-b border-slate-800"><td class="px-3 py-2.5 font-medium text-white">{config.MOMENTO_LABEL[momento]}</td>'
            f'<td class="px-3 py-2.5">{m["n_train"]}</td><td class="px-3 py-2.5">{m["n_test"]}</td>'
            f'<td class="px-3 py-2.5 font-semibold text-indigo-400">{(m.get("top1_accuracy") or 0)*100:.2f}%</td>'
            f'<td class="px-3 py-2.5 font-semibold text-emerald-400">{(m.get("top5_accuracy") or 0)*100:.2f}%</td>'
            f'<td class="px-3 py-2.5 text-slate-400">{m["top5_azar_teorico"]*100:.2f}%</td>'
            f'<td class="px-3 py-2.5">{"<span class=\'px-2 py-0.5 rounded text-xs font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20\'>Sí ⚠️</span>" if supera else "<span class=\'px-2 py-0.5 rounded text-xs font-semibold bg-slate-800 text-slate-400\'>No (esperado)</span>"}</td></tr>'
        )

    tabla_metricas = f"""
    <div class="overflow-x-auto bg-slate-900 border border-slate-800 rounded-2xl p-4 shadow-xl">
        <table class="w-full text-xs text-left">
            <thead>
                <tr class="border-b border-slate-700 text-slate-400 uppercase tracking-wider">
                    <th class="px-3 py-2">Momento</th><th class="px-3 py-2">Train</th><th class="px-3 py-2">Test</th>
                    <th class="px-3 py-2">Top-1 real</th><th class="px-3 py-2">Top-5 real</th><th class="px-3 py-2">Top-5 azar teórico</th><th class="px-3 py-2">¿Supera azar?</th>
                </tr>
            </thead>
            <tbody class="divide-y divide-slate-800 text-slate-300">
                {"".join(filas_metricas)}
            </tbody>
        </table>
    </div>
    """

    # Construir tarjetas de predicción con Chart.js
    cards_prediccion_js = []
    for momento in config.MOMENTOS:
        if momento not in predicciones:
            continue
        p = predicciones[momento]
        top_10 = p["top_numeros"][:10]
        top1 = top_10[0] if top_10 else {"numero": 0, "probabilidad": 0}

        # Generar JSON de datos para Chart.js
        chart_labels = [f"#{d['numero']:02d}" for d in top_10]
        chart_values = [round(d["probabilidad"] * 100, 2) for d in top_10]

        cards_prediccion_js.append(
            f"""
        <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl flex flex-col justify-between space-y-4 hover:border-slate-700 transition">
            <div>
                <div class="flex items-center justify-between mb-3">
                    <span class="text-xs font-semibold uppercase tracking-wider text-indigo-400 bg-indigo-500/10 px-2.5 py-1 rounded-lg border border-indigo-500/20">
                        {p['momento_label']}
                    </span>
                    <span class="text-xs text-slate-400">{p['fecha_estimada']} ~{p['hora_aproximada']}</span>
                </div>

                <!-- Highlight Top 1 -->
                <div class="bg-slate-950/60 rounded-xl p-4 border border-slate-800/80 mb-4 flex items-center justify-between">
                    <div>
                        <div class="text-xs text-slate-400 font-medium">Número con Mayor Probabilidad</div>
                        <div class="text-3xl font-extrabold text-white mt-0.5">#{top1['numero']:02d}</div>
                    </div>
                    <div class="text-right">
                        <div class="text-xs text-slate-400">Estimación</div>
                        <div class="text-lg font-bold text-emerald-400">{top1['probabilidad']*100:.2f}%</div>
                    </div>
                </div>

                <!-- Canvas Chart.js -->
                <div class="relative h-44 w-full">
                    <canvas id="chart-{momento}"></canvas>
                </div>
            </div>
            
            <!-- Mini Tabla Top 5 -->
            <div class="pt-2 border-t border-slate-800/80">
                <div class="text-xs font-medium text-slate-400 mb-2">Top 5 Números Recomendados:</div>
                <div class="grid grid-cols-5 gap-1.5 text-center">
                    {"".join([f'<div class="bg-slate-950 p-1.5 rounded-lg border border-slate-800"><div class="text-xs font-bold text-white">#{d["numero"]:02d}</div><div class="text-[10px] text-indigo-400">{d["probabilidad"]*100:.1f}%</div></div>' for d in top_10[:5]])}
                </div>
            </div>
        </div>

        <script>
            document.addEventListener("DOMContentLoaded", function() {{
                const ctx = document.getElementById('chart-{momento}').getContext('2d');
                new Chart(ctx, {{
                    type: 'bar',
                    data: {{
                        labels: {json.dumps(chart_labels)},
                        datasets: [{{
                            label: 'Probabilidad (%)',
                            data: {json.dumps(chart_values)},
                            backgroundColor: 'rgba(99, 102, 241, 0.7)',
                            borderColor: 'rgba(129, 140, 248, 1)',
                            borderWidth: 1.5,
                            borderRadius: 4
                        }}]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {{
                            legend: {{ display: false }},
                            tooltip: {{
                                callbacks: {{
                                    label: function(context) {{ return ' Probabilidad: ' + context.raw + '%'; }}
                                }}
                            }}
                        }},
                        scales: {{
                            x: {{ grid: {{ display: false }}, ticks: {{ color: '#94a3b8', font: {{ size: 9 }} }} }},
                            y: {{ grid: {{ color: 'rgba(51, 65, 85, 0.4)' }}, ticks: {{ color: '#94a3b8', font: {{ size: 9 }} }}, beginAtZero: true }}
                        }}
                    }}
                }});
            }});
        </script>
        """
        )

    # --- Validación robusta ---
    df_wf, resumen_perm = _cargar_validacion_robusta()
    seccion_validacion = ""
    if df_wf is not None or resumen_perm is not None:
        partes = [
            '<h2 class="text-xl font-bold text-white mt-8 mb-2">🧪 Validación robusta: ¿hay señal real o es azar?</h2>',
            '<div class="p-4 rounded-xl bg-slate-900 border border-slate-800 text-slate-300 text-xs mb-4">Estas dos pruebas son más estrictas que un solo split train/test: comparan el modelo contra un baseline de frecuencia en varias ventanas de tiempo, y contra un modelo entrenado con etiquetas completamente barajadas.</div>',
        ]

        if df_wf is not None and not df_wf.empty:
            graf_wf = _grafico_walk_forward(df_wf)
            resumen_wf = df_wf.groupby("momento").agg(
                folds=("fold", "count"),
                veces_supera_baseline=("modelo_supera_baseline", "sum"),
                diff_promedio=("diferencia_modelo_menos_baseline", "mean"),
            )
            partes.append(f"""
            <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4 mb-6">
                <h3 class="text-sm font-semibold text-indigo-400">Walk-forward validation (ventanas móviles)</h3>
                <div class="bg-white p-2 rounded-xl"><img src="data:image/png;base64,{graf_wf}" class="w-full h-auto" /></div>
                {_tabla_html_tailiwind(resumen_wf)}
                {_tabla_html_tailiwind(df_wf)}
            </div>
            """)

        if resumen_perm is not None:
            graf_perm = _grafico_permutacion(resumen_perm)
            filas_perm = "".join(
                f'<tr class="border-b border-slate-800"><td class="px-3 py-2">{config.MOMENTO_LABEL.get(m, m)}</td>'
                f'<td class="px-3 py-2 font-semibold text-indigo-400">{r.get("accuracy_real_top5", 0)*100:.2f}%</td>'
                f'<td class="px-3 py-2">{r.get("accuracy_nula_media", 0)*100:.2f}%</td>'
                f'<td class="px-3 py-2">{r.get("p_value", 1):.4f}</td>'
                f'<td class="px-3 py-2">{"<span class=\'text-amber-400 font-semibold\'>Sí ⚠️</span>" if r.get("hay_evidencia_de_senal_real") else "<span class=\'text-slate-400\'>No (esperado)</span>"}</td></tr>'
                for m, r in resumen_perm.items()
                if r.get("ok")
            )
            tabla_perm = f"""
            <div class="overflow-x-auto my-2">
                <table class="w-full text-xs text-left border-collapse">
                    <thead>
                        <tr class="bg-slate-800/80 text-slate-300 font-semibold">
                            <th class="px-3 py-2 border border-slate-700">Momento</th>
                            <th class="px-3 py-2 border border-slate-700">Accuracy real (Top-5)</th>
                            <th class="px-3 py-2 border border-slate-700">Accuracy etiquetas al azar (media)</th>
                            <th class="px-3 py-2 border border-slate-700">p-value</th>
                            <th class="px-3 py-2 border border-slate-700">¿Evidencia de señal real?</th>
                        </tr>
                    </thead>
                    <tbody class="text-slate-300">{filas_perm}</tbody>
                </table>
            </div>
            """
            partes.append(f"""
            <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
                <h3 class="text-sm font-semibold text-indigo-400">Test de permutación</h3>
                <div class="bg-white p-2 rounded-xl"><img src="data:image/png;base64,{graf_perm}" class="w-full h-auto" /></div>
                {tabla_perm}
            </div>
            """)

        seccion_validacion = "".join(partes)
    else:
        seccion_validacion = """
        <div class="mt-8 bg-slate-900 border border-slate-800 rounded-2xl p-5">
            <h2 class="text-lg font-bold text-white mb-2">🧪 Validación robusta</h2>
            <p class="text-xs text-slate-400">Todavía no se ha corrido <code>python validation.py</code>. Ejecútalo cuando desees evaluar el walk-forward validation y el test de permutación en este reporte.</p>
        </div>
        """

    # Layout HTML principal con TailwindCSS
    html = f"""<!DOCTYPE html>
<html lang="es" class="h-full bg-slate-950 text-slate-100">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Reporte Nuevos Tiempos — MVP Predictivo</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style> body {{ font-family: 'Inter', sans-serif; }} </style>
</head>
<body class="min-h-full flex flex-col bg-slate-950 text-slate-100 antialiased">

    <!-- Header Navigation -->
    <header class="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-50">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex items-center justify-between">
            <div class="flex items-center gap-3">
                <div class="p-2 bg-indigo-600/20 text-indigo-400 rounded-xl border border-indigo-500/30 text-xl">
                    🎲
                </div>
                <div>
                    <h1 class="text-lg font-bold text-white tracking-tight">Nuevos Tiempos JPS</h1>
                    <p class="text-xs text-slate-400">Dashboard Predictivo & Analytics</p>
                </div>
            </div>
            <div class="flex items-center gap-2">
                <span class="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                    <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
                    API Online
                </span>
            </div>
        </div>
    </header>

    <!-- Main Content -->
    <main class="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">

        <!-- Header Metadata -->
        <div class="flex flex-col sm:flex-row sm:items-center justify-between text-xs text-slate-400 gap-2 border-b border-slate-800/80 pb-4">
            <div>Generado: <span class="text-slate-200 font-medium">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span></div>
            <div>Sorteos en histórico: <span class="text-slate-200 font-medium">{len(df_features)}</span> | Nuevos esta corrida: <span class="text-slate-200 font-medium">{n_sorteos_nuevos}</span></div>
        </div>

        <!-- Disclaimer Banner -->
        <div class="p-4 rounded-2xl bg-amber-500/10 border border-amber-500/20 text-amber-200/90 text-sm flex items-start gap-3">
            <span class="text-xl">⚠️</span>
            <div>
                <strong class="font-semibold text-amber-300">Lectura honesta de resultados:</strong>
                Nuevos Tiempos es un sorteo aleatorio. Estadísticamente, el modelo NO debería predecir mejor que el azar (1% Top-1, 5% Top-5) de forma sostenida. Este reporte muestra las métricas reales para que puedan verificarlo ustedes mismos. Úsenlo como herramienta de análisis exploratorio, no como garantía.
            </div>
        </div>

        <!-- Predicciones Actuales -->
        <section>
            <h2 class="text-xl font-bold text-white mb-4">🔮 Predicciones actuales por sorteo</h2>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
                {"".join(cards_prediccion_js)}
            </div>
        </section>

        <!-- Desempeño Real -->
        <section>
            <h2 class="text-xl font-bold text-white mb-4">📈 Desempeño real del modelo vs. azar teórico</h2>
            {tabla_metricas}
        </section>

        <!-- Correlaciones -->
        <section class="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-3">
                <h2 class="text-md font-bold text-white">🔗 Correlación de variables numéricas</h2>
                <div class="bg-white p-2 rounded-xl flex justify-center"><img src="data:image/png;base64,{graf_corr_num}" class="max-w-full h-auto" /></div>
            </div>
            <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-3">
                <h2 class="text-md font-bold text-white">🔗 Asociación categórica (Cramér's V)</h2>
                <div class="bg-white p-2 rounded-xl flex justify-center"><img src="data:image/png;base64,{graf_corr_cat}" class="max-w-full h-auto" /></div>
            </div>
        </section>

        <!-- Día de la Semana -->
        <section class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
            <h2 class="text-xl font-bold text-white">📅 Correlación por día de la semana</h2>
            <div class="bg-white p-2 rounded-xl flex justify-center"><img src="data:image/png;base64,{graf_dow}" class="max-w-full h-auto" /></div>
            <p class="text-xs text-slate-300 bg-slate-950 p-3 rounded-xl border border-slate-800"><strong>Test Kruskal-Wallis:</strong> {kw_texto}</p>
            {_tabla_html_tailiwind(resultados_correlacion['por_dia_semana']['resumen_por_dia'])}
        </section>

        <!-- Componentes de fecha/hora -->
        <section class="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
            <h2 class="text-xl font-bold text-white">🕐 Correlación con componentes de fecha/hora</h2>
            {_tabla_html_tailiwind(resultados_correlacion['por_fecha'])}
        </section>

        <!-- Validación Robusta -->
        {seccion_validacion}

    </main>

    <footer class="border-t border-slate-800 bg-slate-900/50 py-6 text-center text-xs text-slate-500">
        MVP Predictivo JPS — Desplegado en la nube con FastAPI & LightGBM
    </footer>

</body>
</html>
"""
    config.REPORT_HTML.write_text(html, encoding="utf-8")
    logger.info("Reporte HTML generado en %s", config.REPORT_HTML)
    return str(config.REPORT_HTML)