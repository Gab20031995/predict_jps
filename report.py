"""
report.py
---------
Genera un dashboard HTML para la arquitectura de ranking por candidatos.

Incluye:

- Predicciones Top-10 por momento.
- Métricas Top-1, Top-5, Top-10 y MRR.
- Comparación contra azar y baseline de frecuencia.
- Relaciones de las características con el target.
- Distribución por día de la semana.
- Prueba de uniformidad.
- Walk-forward validation.
- Test de permutación.

El archivo HTML se guarda en config.REPORT_HTML.
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
from datetime import datetime
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


logger = logging.getLogger("nt.report")


def _fig_a_base64(fig) -> str:
    """Convierte una figura Matplotlib en una imagen base64."""

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=120,
        bbox_inches="tight",
    )

    plt.close(fig)
    buffer.seek(0)

    return base64.b64encode(
        buffer.read()
    ).decode("utf-8")


def _valor_porcentaje(
    valor: float | None,
    decimales: int = 2,
) -> str:
    """Formatea una proporción como porcentaje."""

    if valor is None or pd.isna(valor):
        return "N/D"

    return f"{float(valor) * 100:.{decimales}f}%"


def _valor_decimal(
    valor: float | None,
    decimales: int = 4,
) -> str:
    """Formatea un valor decimal y controla nulos."""

    if valor is None or pd.isna(valor):
        return "N/D"

    return f"{float(valor):.{decimales}f}"


def _formatear_numero(
    valor: Any,
    decimales: int = 4,
) -> str:
    """Formatea valores para las tablas HTML."""

    if valor is None:
        return "N/D"

    try:
        if pd.isna(valor):
            return "N/D"
    except (TypeError, ValueError):
        pass

    if isinstance(valor, (bool, np.bool_)):
        return "Sí" if valor else "No"

    if isinstance(valor, (float, np.floating)):
        return f"{float(valor):.{decimales}f}"

    return str(valor)


def _tabla_top_numeros(
    datos_por_grupo: dict[str, dict[str, int]],
    columna_grupo: str,
) -> str:
    """
    Construye una tabla HTML con los números más frecuentes por grupo
    (día de la semana o jugada/momento).

    datos_por_grupo tiene la forma:
        {"Lunes": {"07": 12, "23": 10, ...}, "Martes": {...}, ...}
    """

    if not datos_por_grupo:
        return _tabla_html(pd.DataFrame())

    max_columnas = max(
        (len(valores) for valores in datos_por_grupo.values()),
        default=0,
    )

    if max_columnas == 0:
        return _tabla_html(pd.DataFrame())

    filas = []

    for grupo, valores in datos_por_grupo.items():
        fila = {columna_grupo: grupo}

        for posicion, (numero, veces) in enumerate(
            valores.items(),
            start=1,
        ):
            fila[f"{posicion}°"] = f"{numero} ({veces}×)"

        for posicion in range(len(valores) + 1, max_columnas + 1):
            fila[f"{posicion}°"] = "—"

        filas.append(fila)

    return _tabla_html(pd.DataFrame(filas))


def _tabla_html(
    df: pd.DataFrame,
    max_filas: int | None = None,
) -> str:
    """Construye una tabla HTML con estilos Tailwind."""

    if df is None or df.empty:
        return """
        <div class="rounded-xl border border-slate-800 bg-slate-950 p-4
                    text-sm text-slate-500">
            No hay información disponible.
        </div>
        """

    tabla = df.copy()

    if max_filas is not None:
        tabla = tabla.head(max_filas)

    encabezados = "".join(
        (
            '<th class="px-3 py-2 text-left text-xs font-semibold '
            'uppercase tracking-wide text-slate-400">'
            f"{html.escape(str(columna))}</th>"
        )
        for columna in tabla.columns
    )

    filas = []

    for _, fila in tabla.iterrows():
        celdas = "".join(
            (
                '<td class="whitespace-nowrap border-t border-slate-800 '
                'px-3 py-2 text-xs text-slate-300">'
                f"{html.escape(_formatear_numero(valor))}</td>"
            )
            for valor in fila
        )

        filas.append(f"<tr>{celdas}</tr>")

    return f"""
    <div class="overflow-x-auto rounded-xl border border-slate-800">
        <table class="w-full border-collapse bg-slate-900">
            <thead class="bg-slate-800/80">
                <tr>{encabezados}</tr>
            </thead>
            <tbody>
                {"".join(filas)}
            </tbody>
        </table>
    </div>
    """


def _grafico_heatmap(
    df_corr: pd.DataFrame,
    titulo: str,
    cmap: str = "RdBu_r",
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> str | None:
    """Genera un heatmap y lo devuelve en base64."""

    if df_corr is None or df_corr.empty:
        return None

    datos = df_corr.apply(
        pd.to_numeric,
        errors="coerce",
    )

    if datos.empty:
        return None

    cantidad_columnas = len(datos.columns)
    cantidad_filas = len(datos.index)

    fig, ax = plt.subplots(
        figsize=(
            max(7, min(18, cantidad_columnas * 0.45)),
            max(5, min(16, cantidad_filas * 0.40)),
        )
    )

    matriz = datos.to_numpy(dtype=float)

    im = ax.imshow(
        matriz,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
    )

    ax.set_xticks(
        range(cantidad_columnas)
    )

    ax.set_xticklabels(
        datos.columns,
        rotation=60,
        ha="right",
        fontsize=7,
    )

    ax.set_yticks(
        range(cantidad_filas)
    )

    ax.set_yticklabels(
        datos.index,
        fontsize=7,
    )

    # Solo mostrar valores dentro de heatmaps pequeños.
    if cantidad_columnas <= 16 and cantidad_filas <= 16:
        for fila in range(cantidad_filas):
            for columna in range(cantidad_columnas):
                valor = matriz[fila, columna]

                if np.isfinite(valor):
                    ax.text(
                        columna,
                        fila,
                        f"{valor:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="black",
                    )

    ax.set_title(titulo, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()

    return _fig_a_base64(fig)


def _grafico_distribucion_dia_semana(
    resumen: pd.DataFrame,
) -> str | None:
    """Grafica el promedio del número ganador por día."""

    if (
        resumen is None
        or resumen.empty
        or "mean" not in resumen.columns
    ):
        return None

    datos = resumen.copy()

    medias = pd.to_numeric(
        datos["mean"],
        errors="coerce",
    )

    desviaciones = pd.to_numeric(
        datos.get(
            "std",
            pd.Series(0, index=datos.index),
        ),
        errors="coerce",
    ).fillna(0)

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    ax.bar(
        datos.index.astype(str),
        medias,
        yerr=desviaciones,
        color="#4f46e5",
        capsize=4,
    )

    ax.axhline(
        49.5,
        color="#64748b",
        linestyle="--",
        linewidth=1,
        label="Promedio uniforme teórico: 49.5",
    )

    ax.set_ylabel(
        "Número ganador promedio"
    )

    ax.set_title(
        "Promedio del número ganador por día"
    )

    ax.legend(fontsize=8)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()

    return _fig_a_base64(fig)


def _grafico_frecuencias(
    frecuencias: pd.DataFrame,
) -> str | None:
    """Grafica la frecuencia histórica de los números 00-99."""

    if (
        frecuencias is None
        or frecuencias.empty
        or "numero" not in frecuencias.columns
        or "frecuencia" not in frecuencias.columns
    ):
        return None

    fig, ax = plt.subplots(
        figsize=(13, 4)
    )

    ax.bar(
        frecuencias["numero"],
        frecuencias["frecuencia"],
        color="#6366f1",
        width=0.85,
    )

    ax.set_xlabel("Número")
    ax.set_ylabel("Frecuencia")
    ax.set_title(
        "Frecuencia histórica de los números 00-99"
    )

    ax.set_xticks(range(0, 100, 5))
    ax.grid(
        axis="y",
        alpha=0.2,
    )

    fig.tight_layout()

    return _fig_a_base64(fig)


def _grafico_features_target(
    features_target: pd.DataFrame,
) -> str | None:
    """Grafica las relaciones absolutas más altas contra target."""

    if (
        features_target is None
        or features_target.empty
        or "variable" not in features_target.columns
        or "pearson_vs_target" not in features_target.columns
    ):
        return None

    datos = features_target.copy()

    datos["pearson_vs_target"] = pd.to_numeric(
        datos["pearson_vs_target"],
        errors="coerce",
    )

    datos = (
        datos
        .dropna(subset=["pearson_vs_target"])
        .assign(
            valor_absoluto=lambda frame: (
                frame["pearson_vs_target"].abs()
            )
        )
        .nlargest(15, "valor_absoluto")
        .sort_values("pearson_vs_target")
    )

    if datos.empty:
        return None

    colores = [
        "#ef4444" if valor < 0 else "#22c55e"
        for valor in datos["pearson_vs_target"]
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.barh(
        datos["variable"],
        datos["pearson_vs_target"],
        color=colores,
    )

    ax.axvline(
        0,
        color="#64748b",
        linewidth=0.8,
    )

    ax.set_xlabel(
        "Correlación con target"
    )

    ax.set_title(
        "Características con mayor relación lineal al target"
    )

    fig.tight_layout()

    return _fig_a_base64(fig)


def _grafico_walk_forward(
    df_wf: pd.DataFrame,
) -> str | None:
    """Grafica Top-5 modelo frente al baseline por fold."""

    columnas_necesarias = {
        "momento",
        "fold",
        "top5_modelo",
        "top5_baseline_frecuencia",
    }

    if (
        df_wf is None
        or df_wf.empty
        or not columnas_necesarias.issubset(
            df_wf.columns
        )
    ):
        return None

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    for momento, subset in df_wf.groupby(
        "momento"
    ):
        subset = subset.sort_values("fold")

        etiqueta = config.MOMENTO_LABEL.get(
            momento,
            momento,
        )

        ax.plot(
            subset["fold"],
            subset["top5_modelo"] * 100,
            marker="o",
            label=f"{etiqueta}, modelo",
        )

        ax.plot(
            subset["fold"],
            subset[
                "top5_baseline_frecuencia"
            ] * 100,
            marker="x",
            linestyle="--",
            label=f"{etiqueta}, baseline",
        )

    ax.axhline(
        5.0,
        color="#64748b",
        linestyle=":",
        linewidth=1,
        label="Azar teórico, 5%",
    )

    ax.set_xlabel("Fold")
    ax.set_ylabel("Top-5 accuracy (%)")

    ax.set_title(
        "Walk-forward: modelo frente a frecuencia histórica"
    )

    ax.legend(
        fontsize=7,
        ncol=2,
    )

    fig.tight_layout()

    return _fig_a_base64(fig)


def _grafico_permutacion(
    resumen: dict,
) -> str | None:
    """Grafica Top-5 real frente a la distribución nula."""

    momentos = [
        momento
        for momento in config.MOMENTOS
        if resumen.get(
            momento,
            {},
        ).get("ok")
    ]

    if not momentos:
        return None

    reales = [
        resumen[momento].get(
            "accuracy_real_top5",
            0,
        ) * 100
        for momento in momentos
    ]

    nulas = [
        resumen[momento].get(
            "accuracy_nula_media",
            0,
        ) * 100
        for momento in momentos
    ]

    desviaciones = [
        resumen[momento].get(
            "accuracy_nula_std",
            0,
        ) * 100
        for momento in momentos
    ]

    etiquetas = [
        config.MOMENTO_LABEL.get(
            momento,
            momento,
        )
        for momento in momentos
    ]

    posiciones = np.arange(
        len(momentos)
    )

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    ax.bar(
        posiciones - 0.19,
        reales,
        width=0.38,
        label="Top-5 real",
        color="#4f46e5",
    )

    ax.bar(
        posiciones + 0.19,
        nulas,
        width=0.38,
        yerr=desviaciones,
        capsize=4,
        label="Distribución nula",
        color="#94a3b8",
    )

    ax.set_xticks(posiciones)
    ax.set_xticklabels(etiquetas)
    ax.set_ylabel("Top-5 accuracy (%)")

    ax.set_title(
        "Test de permutación"
    )

    ax.legend(fontsize=8)
    fig.tight_layout()

    return _fig_a_base64(fig)


def _cargar_metricas_modelos() -> dict:
    """Carga las métricas JSON de todos los modelos."""

    metricas = {}

    for momento in config.MOMENTOS:
        ruta = (
            config.MODELS_DIR
            / f"metricas_{momento}.json"
        )

        if not ruta.exists():
            continue

        try:
            with open(
                ruta,
                encoding="utf-8",
            ) as archivo:
                metricas[momento] = json.load(
                    archivo
                )
        except (OSError, json.JSONDecodeError):
            logger.exception(
                "No se pudieron cargar las métricas de '%s'.",
                momento,
            )

    return metricas


def _cargar_validacion_robusta() -> tuple:
    """Carga los archivos de walk-forward y permutación."""

    ruta_wf = (
        config.DATA_DIR
        / "validacion_walk_forward.csv"
    )

    ruta_permutacion = (
        config.DATA_DIR
        / "validacion_permutacion.json"
    )

    df_wf = None
    resumen_permutacion = None

    if ruta_wf.exists():
        try:
            df_wf = pd.read_csv(ruta_wf)
        except Exception:
            logger.exception(
                "No se pudo cargar %s.",
                ruta_wf,
            )

    if ruta_permutacion.exists():
        try:
            with open(
                ruta_permutacion,
                encoding="utf-8",
            ) as archivo:
                resumen_permutacion = json.load(
                    archivo
                )
        except (OSError, json.JSONDecodeError):
            logger.exception(
                "No se pudo cargar %s.",
                ruta_permutacion,
            )

    return df_wf, resumen_permutacion


def _imagen_html(
    imagen_base64: str | None,
    texto_alternativo: str,
) -> str:
    """Construye la etiqueta de una imagen o un mensaje alternativo."""

    if not imagen_base64:
        return """
        <div class="rounded-xl bg-slate-950 p-6 text-center
                    text-sm text-slate-500">
            No hay datos suficientes para generar este gráfico.
        </div>
        """

    return (
        '<div class="rounded-xl bg-white p-2">'
        f'<img src="data:image/png;base64,{imagen_base64}" '
        'class="h-auto w-full">'
        "</div>"
    )


def _construir_tabla_metricas(
    metricas_modelos: dict,
) -> str:
    """Construye la tabla de desempeño de los modelos."""

    filas = []

    for momento in config.MOMENTOS:
        metricas = metricas_modelos.get(
            momento
        )

        if not metricas:
            continue

        supera = metricas.get(
            "supera_baseline_frecuencia_top5"
        )

        if supera is True:
            estado = """
            <span class="rounded-full border border-emerald-500/20
                         bg-emerald-500/10 px-2 py-1 text-emerald-400">
                Sí
            </span>
            """
        elif supera is False:
            estado = """
            <span class="rounded-full border border-slate-700
                         bg-slate-800 px-2 py-1 text-slate-400">
                No
            </span>
            """
        else:
            estado = "N/D"

        filas.append(
            f"""
            <tr class="border-t border-slate-800">
                <td class="px-3 py-3 font-medium text-white">
                    {html.escape(config.MOMENTO_LABEL.get(momento, momento))}
                </td>
                <td class="px-3 py-3">
                    {metricas.get("n_sorteos_train", "N/D")}
                </td>
                <td class="px-3 py-3">
                    {metricas.get("n_sorteos_test", "N/D")}
                </td>
                <td class="px-3 py-3 text-indigo-400">
                    {_valor_porcentaje(metricas.get("top1_accuracy"))}
                </td>
                <td class="px-3 py-3 text-emerald-400">
                    {_valor_porcentaje(metricas.get("top5_accuracy"))}
                </td>
                <td class="px-3 py-3 text-cyan-400">
                    {_valor_porcentaje(metricas.get("top10_accuracy"))}
                </td>
                <td class="px-3 py-3">
                    {_valor_decimal(metricas.get("mean_reciprocal_rank"))}
                </td>
                <td class="px-3 py-3 text-slate-400">
                    {_valor_porcentaje(
                        metricas.get("baseline_frecuencia_top5")
                    )}
                </td>
                <td class="px-3 py-3">
                    {estado}
                </td>
            </tr>
            """
        )

    if not filas:
        return """
        <div class="rounded-xl border border-slate-800 bg-slate-900 p-5
                    text-sm text-slate-500">
            Todavía no existen métricas de modelos entrenados.
        </div>
        """

    return f"""
    <div class="overflow-x-auto rounded-2xl border border-slate-800
                bg-slate-900 p-4 shadow-xl">
        <table class="w-full text-left text-xs text-slate-300">
            <thead class="text-slate-400">
                <tr>
                    <th class="px-3 py-2">Momento</th>
                    <th class="px-3 py-2">Sorteos train</th>
                    <th class="px-3 py-2">Sorteos test</th>
                    <th class="px-3 py-2">Top-1</th>
                    <th class="px-3 py-2">Top-5</th>
                    <th class="px-3 py-2">Top-10</th>
                    <th class="px-3 py-2">MRR</th>
                    <th class="px-3 py-2">Baseline Top-5</th>
                    <th class="px-3 py-2">¿Supera baseline?</th>
                </tr>
            </thead>
            <tbody>
                {"".join(filas)}
            </tbody>
        </table>
    </div>
    """


def _construir_tarjetas_prediccion(
    predicciones: dict,
) -> str:
    """Construye las tarjetas y gráficos Chart.js de predicciones."""

    tarjetas = []

    for momento in config.MOMENTOS:
        prediccion = predicciones.get(
            momento
        )

        if not prediccion:
            continue

        top_numeros = prediccion.get(
            "top_numeros",
            [],
        )[:10]

        if not top_numeros:
            continue

        top_1 = top_numeros[0]

        etiquetas = [
            f"#{int(elemento['numero']):02d}"
            for elemento in top_numeros
        ]

        valores = [
            round(
                float(elemento["probabilidad"])
                * 100,
                4,
            )
            for elemento in top_numeros
        ]

        top_5_html = "".join(
            f"""
            <div class="rounded-lg border border-slate-800 bg-slate-950 p-2
                        text-center">
                <div class="font-bold text-white">
                    #{int(elemento["numero"]):02d}
                </div>
                <div class="text-[10px] text-indigo-400">
                    {float(elemento["probabilidad"]) * 100:.3f}%
                </div>
            </div>
            """
            for elemento in top_numeros[:5]
        )

        tarjetas.append(
            f"""
            <article class="rounded-2xl border border-slate-800 bg-slate-900
                            p-5 shadow-xl">
                <div class="mb-4 flex items-center justify-between gap-3">
                    <span class="rounded-lg border border-indigo-500/20
                                 bg-indigo-500/10 px-3 py-1 text-xs
                                 font-semibold uppercase text-indigo-400">
                        {html.escape(prediccion.get("momento_label", momento))}
                    </span>
                    <span class="text-xs text-slate-400">
                        {html.escape(str(prediccion.get("fecha_estimada", "N/D")))}
                        ·
                        {html.escape(str(prediccion.get("hora_aproximada", "N/D")))}
                    </span>
                </div>

                <div class="mb-4 flex items-center justify-between rounded-xl
                            border border-slate-800 bg-slate-950/70 p-4">
                    <div>
                        <p class="text-xs text-slate-400">
                            Mayor score normalizado
                        </p>
                        <p class="text-3xl font-extrabold text-white">
                            #{int(top_1["numero"]):02d}
                        </p>
                    </div>
                    <div class="text-right">
                        <p class="text-xs text-slate-400">
                            Probabilidad estimada
                        </p>
                        <p class="text-xl font-bold text-emerald-400">
                            {float(top_1["probabilidad"]) * 100:.4f}%
                        </p>
                    </div>
                </div>

                <div class="relative h-48">
                    <canvas id="chart-{momento}"></canvas>
                </div>

                <div class="mt-4 border-t border-slate-800 pt-4">
                    <p class="mb-2 text-xs text-slate-400">
                        Top-5 del ranking
                    </p>
                    <div class="grid grid-cols-5 gap-2">
                        {top_5_html}
                    </div>
                </div>
            </article>

            <script>
                document.addEventListener("DOMContentLoaded", function () {{
                    const canvas = document.getElementById("chart-{momento}");

                    if (!canvas || typeof Chart === "undefined") {{
                        return;
                    }}

                    new Chart(canvas.getContext("2d"), {{
                        type: "bar",
                        data: {{
                            labels: {json.dumps(etiquetas)},
                            datasets: [{{
                                data: {json.dumps(valores)},
                                backgroundColor: "rgba(99, 102, 241, 0.72)",
                                borderColor: "rgba(129, 140, 248, 1)",
                                borderWidth: 1,
                                borderRadius: 4
                            }}]
                        }},
                        options: {{
                            responsive: true,
                            maintainAspectRatio: false,
                            plugins: {{
                                legend: {{
                                    display: false
                                }}
                            }},
                            scales: {{
                                x: {{
                                    grid: {{
                                        display: false
                                    }},
                                    ticks: {{
                                        color: "#94a3b8"
                                    }}
                                }},
                                y: {{
                                    beginAtZero: true,
                                    grid: {{
                                        color: "rgba(51, 65, 85, 0.4)"
                                    }},
                                    ticks: {{
                                        color: "#94a3b8"
                                    }}
                                }}
                            }}
                        }}
                    }});
                }});
            </script>
            """
        )

    if not tarjetas:
        return """
        <div class="col-span-full rounded-2xl border border-slate-800
                    bg-slate-900 p-6 text-center text-slate-500">
            No hay predicciones disponibles.
        </div>
        """

    return "".join(tarjetas)


def _construir_validacion() -> str:
    """Construye la sección de validación robusta."""

    df_wf, resumen_permutacion = (
        _cargar_validacion_robusta()
    )

    if (
        (df_wf is None or df_wf.empty)
        and not resumen_permutacion
    ):
        return """
        <section class="rounded-2xl border border-slate-800 bg-slate-900 p-5">
            <h2 class="text-xl font-bold text-white">
                Validación robusta
            </h2>
            <p class="mt-2 text-sm text-slate-400">
                Todavía no existen resultados de walk-forward ni del test
                de permutación. Ejecuta:
                <code class="text-indigo-400">
                    python pipeline.py --validar
                </code>
            </p>
        </section>
        """

    bloques = [
        """
        <section>
            <h2 class="mb-2 text-xl font-bold text-white">
                Validación robusta
            </h2>
            <p class="mb-4 text-sm text-slate-400">
                Estas pruebas comparan el ranking contra un baseline
                histórico y contra modelos entrenados con ganadores
                permutados entre sorteos.
            </p>
        """
    ]

    if df_wf is not None and not df_wf.empty:
        grafico_wf = _grafico_walk_forward(
            df_wf
        )

        resumen_wf = (
            df_wf
            .groupby("momento")
            .agg(
                folds=("fold", "count"),
                veces_supera_baseline=(
                    "modelo_supera_baseline",
                    "sum",
                ),
                diferencia_top5_promedio=(
                    "diferencia_modelo_menos_baseline",
                    "mean",
                ),
            )
            .reset_index()
        )

        bloques.append(
            f"""
            <div class="mb-6 rounded-2xl border border-slate-800
                        bg-slate-900 p-5 shadow-xl">
                <h3 class="mb-4 font-semibold text-indigo-400">
                    Walk-forward validation
                </h3>
                {_imagen_html(grafico_wf, "Walk-forward validation")}
                <div class="mt-4">
                    {_tabla_html(resumen_wf)}
                </div>
                <div class="mt-4">
                    {_tabla_html(df_wf)}
                </div>
            </div>
            """
        )

    if resumen_permutacion:
        grafico_permutacion = _grafico_permutacion(
            resumen_permutacion
        )

        filas = []

        for momento, resultado in resumen_permutacion.items():
            if not resultado.get("ok"):
                continue

            filas.append(
                {
                    "momento": config.MOMENTO_LABEL.get(
                        momento,
                        momento,
                    ),
                    "top5_real": _valor_porcentaje(
                        resultado.get(
                            "accuracy_real_top5"
                        )
                    ),
                    "media_nula": _valor_porcentaje(
                        resultado.get(
                            "accuracy_nula_media"
                        )
                    ),
                    "p_value": _valor_decimal(
                        resultado.get("p_value")
                    ),
                    "evidencia_senal": (
                        "Sí"
                        if resultado.get(
                            "hay_evidencia_de_senal_real"
                        )
                        else "No"
                    ),
                }
            )

        bloques.append(
            f"""
            <div class="rounded-2xl border border-slate-800 bg-slate-900
                        p-5 shadow-xl">
                <h3 class="mb-4 font-semibold text-indigo-400">
                    Test de permutación
                </h3>
                {_imagen_html(
                    grafico_permutacion,
                    "Test de permutación",
                )}
                <div class="mt-4">
                    {_tabla_html(pd.DataFrame(filas))}
                </div>
            </div>
            """
        )

    bloques.append("</section>")

    return "".join(bloques)


def generar_reporte(
    df_features: pd.DataFrame,
    predicciones: dict,
    resultados_correlacion: dict,
    n_sorteos_nuevos: int = 0,
) -> str:
    """Genera y guarda el reporte HTML."""

    config.REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cantidad_sorteos = (
        int(df_features["id_sorteo"].nunique())
        if "id_sorteo" in df_features.columns
        else 0
    )

    cantidad_filas = int(
        len(df_features)
    )

    metricas_modelos = (
        _cargar_metricas_modelos()
    )

    corr_numerica = resultados_correlacion.get(
        "corr_num_pearson",
        pd.DataFrame(),
    )

    corr_categorica = resultados_correlacion.get(
        "corr_cat",
        pd.DataFrame(),
    )

    por_dia = resultados_correlacion.get(
        "por_dia_semana",
        {},
    )

    resumen_dia = por_dia.get(
        "resumen_por_dia",
        pd.DataFrame(),
    )

    top5_por_dia = por_dia.get(
        "top5_numeros_por_dia",
        {},
    )

    top_por_momento = resultados_correlacion.get(
        "top_por_momento",
        {},
    )

    features_target = resultados_correlacion.get(
        "features_vs_target",
        pd.DataFrame(),
    )

    frecuencias = resultados_correlacion.get(
        "frecuencias_numeros",
        pd.DataFrame(),
    )

    por_fecha = resultados_correlacion.get(
        "por_fecha",
        pd.DataFrame(),
    )

    uniformidad = resultados_correlacion.get(
        "uniformidad",
        {},
    )

    graf_corr_numerica = _grafico_heatmap(
        corr_numerica,
        "Correlación numérica de características",
    )

    graf_corr_categorica = _grafico_heatmap(
        corr_categorica,
        "Asociación categórica, Cramér's V",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
    )

    graf_dia = _grafico_distribucion_dia_semana(
        resumen_dia
    )

    graf_frecuencias = _grafico_frecuencias(
        frecuencias
    )

    graf_features_target = _grafico_features_target(
        features_target
    )

    h_stat = por_dia.get(
        "kruskal_wallis_h"
    )

    kw_p = por_dia.get(
        "kruskal_wallis_p_value"
    )

    if h_stat is None or kw_p is None:
        texto_kruskal = (
            "No fue posible calcular el test de Kruskal-Wallis."
        )
    else:
        texto_kruskal = (
            f"H={h_stat:.4f}, p-value={kw_p:.4f}. "
            + por_dia.get("interpretacion", "")
        )

    texto_uniformidad = uniformidad.get(
        "interpretacion",
        "No se calculó la prueba de uniformidad.",
    )

    tarjetas_prediccion = (
        _construir_tarjetas_prediccion(
            predicciones
        )
    )

    tabla_metricas = _construir_tabla_metricas(
        metricas_modelos
    )

    seccion_validacion = (
        _construir_validacion()
    )

    html_final = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="utf-8">
    <meta name="viewport"
          content="width=device-width, initial-scale=1.0">
    <title>Reporte Nuevos Tiempos</title>

    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>
        body {{
            font-family: Arial, Helvetica, sans-serif;
        }}
    </style>
</head>

<body class="min-h-screen bg-slate-950 text-slate-100">

    <header class="sticky top-0 z-50 border-b border-slate-800
                   bg-slate-900/95 backdrop-blur">
        <div class="mx-auto flex max-w-7xl items-center justify-between
                    px-4 py-4 sm:px-6">
            <div>
                <h1 class="text-xl font-bold text-white">
                    Nuevos Tiempos JPS
                </h1>
                <p class="text-xs text-slate-400">
                    Dashboard de ranking, validación y análisis estadístico
                </p>
            </div>
            <span class="rounded-full border border-emerald-500/20
                         bg-emerald-500/10 px-3 py-1 text-xs
                         text-emerald-400">
                Reporte generado
            </span>
        </div>
    </header>

    <main class="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">

        <section class="grid gap-4 sm:grid-cols-3">
            <div class="rounded-2xl border border-slate-800
                        bg-slate-900 p-5">
                <p class="text-xs uppercase text-slate-500">
                    Sorteos analizados
                </p>
                <p class="mt-1 text-3xl font-bold text-white">
                    {cantidad_sorteos:,}
                </p>
            </div>

            <div class="rounded-2xl border border-slate-800
                        bg-slate-900 p-5">
                <p class="text-xs uppercase text-slate-500">
                    Filas candidatas
                </p>
                <p class="mt-1 text-3xl font-bold text-white">
                    {cantidad_filas:,}
                </p>
            </div>

            <div class="rounded-2xl border border-slate-800
                        bg-slate-900 p-5">
                <p class="text-xs uppercase text-slate-500">
                    Sorteos nuevos
                </p>
                <p class="mt-1 text-3xl font-bold text-white">
                    {int(n_sorteos_nuevos)}
                </p>
            </div>
        </section>

        <section class="rounded-2xl border border-amber-500/20
                        bg-amber-500/10 p-4 text-sm text-amber-100">
            <strong>Interpretación responsable:</strong>
            cada número conserva una probabilidad teórica uniforme de 1%.
            Los scores del modelo constituyen un ranking experimental y no
            una garantía de premio. La evidencia debe evaluarse con test
            temporal, baseline y permutación.
        </section>

        <section>
            <div class="mb-4 flex items-end justify-between">
                <div>
                    <h2 class="text-xl font-bold text-white">
                        Predicciones actuales
                    </h2>
                    <p class="text-sm text-slate-400">
                        Ranking de candidatos por momento del sorteo
                    </p>
                </div>
            </div>

            <div class="grid gap-6 md:grid-cols-3">
                {tarjetas_prediccion}
            </div>
        </section>

        <section>
            <h2 class="mb-4 text-xl font-bold text-white">
                Desempeño real del modelo
            </h2>
            {tabla_metricas}
        </section>

        <section class="grid gap-6 lg:grid-cols-2">
            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-4 font-bold text-white">
                    Características frente al target
                </h2>
                {_imagen_html(
                    graf_features_target,
                    "Características frente al target",
                )}
                <div class="mt-4">
                    {_tabla_html(features_target, max_filas=15)}
                </div>
            </article>

            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-4 font-bold text-white">
                    Frecuencias históricas 00-99
                </h2>
                {_imagen_html(
                    graf_frecuencias,
                    "Frecuencias históricas",
                )}
            </article>
        </section>

        <section class="grid gap-6 lg:grid-cols-2">
            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-4 font-bold text-white">
                    Correlación numérica
                </h2>
                {_imagen_html(
                    graf_corr_numerica,
                    "Correlación numérica",
                )}
            </article>

            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-4 font-bold text-white">
                    Asociación categórica
                </h2>
                {_imagen_html(
                    graf_corr_categorica,
                    "Asociación categórica",
                )}
            </article>
        </section>

        <section class="rounded-2xl border border-slate-800
                        bg-slate-900 p-5 shadow-xl">
            <h2 class="mb-4 text-xl font-bold text-white">
                Distribución por día de la semana
            </h2>

            {_imagen_html(
                graf_dia,
                "Distribución por día de la semana",
            )}

            <div class="mt-4 rounded-xl border border-slate-800
                        bg-slate-950 p-4 text-sm text-slate-300">
                <strong>Kruskal-Wallis:</strong>
                {html.escape(texto_kruskal)}
            </div>

            <div class="mt-4">
                {_tabla_html(
                    resumen_dia.reset_index()
                    if not resumen_dia.empty
                    else resumen_dia
                )}
            </div>
        </section>

        <section class="grid gap-6 lg:grid-cols-2">
            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-1 text-xl font-bold text-white">
                    Números más frecuentes por día de la semana
                </h2>
                <p class="mb-4 text-xs text-slate-500">
                    Histórico completo, número ganador único por sorteo.
                </p>
                {_tabla_top_numeros(
                    top5_por_dia,
                    "Día",
                )}
            </article>

            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-1 text-xl font-bold text-white">
                    Números más frecuentes por jugada
                </h2>
                <p class="mb-4 text-xs text-slate-500">
                    Histórico completo, desglosado por Mañana,
                    Media Tarde y Tarde.
                </p>
                {_tabla_top_numeros(
                    top_por_momento,
                    "Jugada",
                )}
            </article>
        </section>

        <section class="grid gap-6 lg:grid-cols-2">
            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-3 text-xl font-bold text-white">
                    Prueba de uniformidad
                </h2>

                <p class="text-sm leading-6 text-slate-300">
                    {html.escape(texto_uniformidad)}
                </p>

                <dl class="mt-4 grid grid-cols-2 gap-3 text-sm">
                    <div class="rounded-xl bg-slate-950 p-3">
                        <dt class="text-slate-500">Chi-cuadrado</dt>
                        <dd class="font-semibold text-white">
                            {_valor_decimal(uniformidad.get("chi2"))}
                        </dd>
                    </div>

                    <div class="rounded-xl bg-slate-950 p-3">
                        <dt class="text-slate-500">p-value</dt>
                        <dd class="font-semibold text-white">
                            {_valor_decimal(uniformidad.get("p_value"))}
                        </dd>
                    </div>
                </dl>
            </article>

            <article class="rounded-2xl border border-slate-800
                            bg-slate-900 p-5 shadow-xl">
                <h2 class="mb-4 text-xl font-bold text-white">
                    Componentes de fecha
                </h2>
                {_tabla_html(por_fecha)}
            </article>
        </section>

        {seccion_validacion}

        <section class="border-t border-slate-800 pt-5 text-xs
                        text-slate-500">
            Generado:
            {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        </section>

    </main>

    <footer class="border-t border-slate-800 bg-slate-900/50
                   px-4 py-6 text-center text-xs text-slate-500">
        Proyecto experimental de análisis estadístico y machine learning
    </footer>

</body>
</html>
"""

    config.REPORT_HTML.write_text(
        html_final,
        encoding="utf-8",
    )

    logger.info(
        "Reporte HTML generado en %s.",
        config.REPORT_HTML,
    )

    return str(config.REPORT_HTML)