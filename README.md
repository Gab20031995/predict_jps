# MVP Predictivo — Nuevos Tiempos (JPS Costa Rica)

Sistema que descarga el histórico de sorteos, analiza correlaciones, entrena
un modelo por cada momento del día (Mañana / Media Tarde / Tarde) y mantiene
las predicciones actualizadas automáticamente después de cada sorteo nuevo.

## ⚠️ Antes de usarlo — lectura honesta

Nuevos Tiempos es un sorteo aleatorio (número 00-99). Con los datos actuales
(~2,750 sorteos desde 2024), **el modelo obtiene un Top-5 accuracy muy cercano
al 5% teórico del azar** (ver tabla de métricas en el reporte). Esto es lo
esperado en un proceso justo/aleatorio, no un error del sistema.

Este proyecto sirve para:
- Explorar de forma rigurosa si existe **algún** sesgo o patrón detectable
  (día de la semana, fecha, hora, momento del sorteo, etc.) usando pruebas
  estadísticas reales (Kruskal-Wallis, correlación de Pearson/Spearman,
  Cramér's V), en vez de "creer" que hay un patrón.
- Tener un pipeline reproducible, versionado y actualizable automáticamente.

**No debe interpretarse como garantía de ganar**, y las probabilidades
reportadas deben leerse en el contexto del recordatorio del propio reporte.

## Estructura del proyecto

```
config.py         Configuración central (rutas, horarios, hiperparámetros)
data_fetcher.py    Descarga inicial (bootstrap) e incremental de la API
features.py        Ingeniería de variables (calendario, lags, frecuencias)
correlations.py     Análisis de correlación numérica/categórica/día-semana/fecha
models.py           Entrenamiento y persistencia de 1 modelo LightGBM por momento
predictor.py        Cálculo de probabilidades del próximo sorteo por momento
report.py            Generación del reporte HTML con gráficos
pipeline.py          Orquesta un ciclo completo (fetch→features→train→predict→report)
run_loop.py          Loop continuo: revisa cada N minutos si hay sorteo nuevo
data/                Parquet histórico + CSV/JSON de predicciones y correlaciones
models_store/        Modelos entrenados (.joblib) + métricas (.json) por momento
reports/reporte.html  Reporte visual (se sobrescribe en cada ciclo)
logs/pipeline.log     Log de todas las corridas
```

## Instalación

```bash
pip install pandas requests lightgbm scikit-learn scipy matplotlib joblib pyarrow
```

## Uso

### 1. Correr un solo ciclo (manual)
```bash
python pipeline.py
```
Actualiza datos, reentrena lo que corresponda, genera predicciones y el
reporte HTML en `reports/reporte.html`.

### 2. Dejarlo corriendo continuamente (recomendado)
```bash
python run_loop.py
```
Revisa cada `POLL_INTERVAL_SECONDS` (5 minutos por defecto, configurable en
`config.py`) si hay sorteos nuevos. Cuando detecta uno:
- Reentrena **solo** el modelo del momento correspondiente (ej. si salió un
  sorteo de "Tarde", solo se reentrena y actualiza el modelo de "Tarde"; los
  otros dos momentos conservan su modelo y predicción hasta que les toque a
  ellos).
- Recalcula el análisis de correlaciones sobre el histórico completo.
- Regenera `reports/reporte.html` con las probabilidades actualizadas.

Para dejarlo en segundo plano:
```bash
# Linux / macOS
nohup python run_loop.py > loop.out 2>&1 &

# Windows (PowerShell)
Start-Process python -ArgumentList "run_loop.py" -WindowStyle Hidden
```

Detener con `Ctrl+C` (o cerrando el proceso en Windows).

### 3. Correr solo una parte (para depurar)
```bash
python data_fetcher.py      # solo actualizar datos
python correlations.py      # solo correlaciones (usa datos ya descargados)
python models.py            # solo reentrenar todos los modelos
python predictor.py         # solo generar predicciones (requiere modelos ya entrenados)
python validation.py        # walk-forward + test de permutación (ver sección siguiente)
```

### 4. Validación robusta: ¿el modelo realmente le gana al azar?

```bash
python validation.py
# o, para correrla y de una vez regenerar el reporte con esa sección:
python pipeline.py --validar
```

Esto corre dos pruebas mucho más estrictas que un solo split train/test
(recomendado correrlas de vez en cuando, ej. 1 vez por semana — son
relativamente lentas, ~5-10 minutos con la configuración por defecto):

- **Walk-forward validation**: evalúa el modelo en 5 ventanas de tiempo
  sucesivas y lo compara contra el baseline de "los 5 números más
  frecuentes históricamente" en cada una. Si el modelo no le gana al
  baseline en la mayoría de las ventanas, la complejidad del modelo no se
  está traduciendo en mejor predicción real.
- **Test de permutación**: reentrena el modelo cientos de veces con las
  etiquetas de entrenamiento completamente barajadas al azar, para construir
  la distribución de accuracy que se puede lograr sin ninguna relación real
  entre features y resultado. Si el accuracy del modelo real cae dentro de
  esa distribución (p-value ≥ 0.05), el accuracy "alto" que se ve no es
  distinguible del azar.

Los resultados se guardan en `data/validacion_walk_forward.csv` y
`data/validacion_permutacion.json`, y aparecen automáticamente como una
nueva sección en `reports/reporte.html` la próxima vez que se genere.

`config.N_PERMUTATIONS` controla cuántas repeticiones usa el test de
permutación (200 por defecto). Más repeticiones = resultado más confiable,
pero más tiempo de ejecución.

## Qué contempla el análisis de correlación (`correlations.py`)

1. **Numéricas**: matriz de correlación Pearson y Spearman entre número
   ganador, mega número, fecha (año/mes/día/hora/minuto), día de la semana,
   momento del sorteo, lags y frecuencias móviles.
2. **No numéricas (categóricas)**: asociación vía **Cramér's V** entre
   momento, día de la semana (texto), color de bolita y descripción de
   bolita — y de cada una contra el número ganador (agrupado en decenas).
3. **Por día de la semana**: promedio/mediana/desviación del número ganador
   para Lunes, Martes, Miércoles... y el **top 5 de números más frecuentes
   por día**, más un test de **Kruskal-Wallis** que dice si la diferencia
   entre días es estadísticamente significativa o es ruido esperado.
4. **Componentes de fecha/hora**: correlación de día del mes, mes, año, hora
   y minuto contra el número ganador.

Todo se guarda en `data/correlaciones/` (CSV + JSON) además de visualizarse
en el reporte HTML.

## Predicción "hacia adelante" (día siguiente conocido)

Como los sorteos ocurren en horarios fijos (~12:55, 16:30 y 19:30), la fecha
y el día de la semana del **próximo** sorteo de cada momento ya se conocen
de antemano — no es necesario "adivinarlos". `predictor.py` calcula esa
fecha automáticamente y construye todas las variables de calendario
(incluyendo si es domingo, fin de semana, quincena, etc.) para ese sorteo
futuro específico antes de pedirle la probabilidad al modelo.

## Nota sobre `color_bolita` / `descripcion_bolita`

Se verificó que **no son función determinística** del número ganador (el
mismo número puede salir con distinto color/paga en distintos sorteos), por
lo que son resultados del sorteo y **no se usan como input del modelo**
(evita fuga de información). Sí se incluyen en el análisis de correlación
exploratorio.

## Próximos pasos sugeridos (fuera del alcance de este MVP)

- Comparar `data/historial_predicciones.csv` contra los resultados reales
  una vez pasen varios sorteos, para medir el acierto real acumulado del
  modelo en producción (no solo en el test histórico).
- Si se agregan más años de histórico, se puede aumentar
  `MIN_SORTEOS_PARA_ENTRENAR` y la complejidad del modelo con más confianza.
