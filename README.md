# MVP Predictivo de Nuevos Tiempos

Pipeline de datos y machine learning para descargar, preparar, analizar y modelar los resultados históricos de Nuevos Tiempos de la JPS Costa Rica.

El sistema procesa los sorteos de:

- Mañana
- Media Tarde
- Tarde

Para cada próximo sorteo, el modelo evalúa los 100 números candidatos, desde el `00` hasta el `99`, y genera un ranking estadístico con los números que obtienen los scores más altos.

---

## Advertencia estadística

Los sorteos de lotería deben tratarse como eventos aleatorios e independientes. En condiciones uniformes, cada número del `00` al `99` tiene una probabilidad teórica de:

```text
1 / 100 = 1%
```

Las frecuencias históricas, rachas, números calientes, números fríos y rankings generados por el modelo no garantizan que exista capacidad predictiva real.

Este proyecto debe interpretarse como un ejercicio de:

- Ingeniería de datos.
- Ingeniería de características.
- Machine learning con datos temporales.
- Validación de modelos.
- Automatización.
- Monitoreo.
- Generación de reportes.
- Despliegue de modelos.

Los resultados del modelo deben compararse siempre contra:

- El azar uniforme.
- La frecuencia histórica.
- Un baseline simple.
- La validación temporal fuera de muestra.
- Las predicciones reales acumuladas en producción.

**Este sistema no garantiza premios ni debe utilizarse como garantía de ganancias.**

---

# Arquitectura del proyecto

El pipeline ejecuta el siguiente flujo:

```text
API histórica de la JPS
        ↓
Descarga inicial o incremental
        ↓
Normalización y validación
        ↓
Ordenamiento cronológico
        ↓
Expansión a 100 candidatos por sorteo
        ↓
Cálculo de frecuencias, tasas, rachas y temperaturas
        ↓
Partición temporal por sorteos completos
        ↓
Entrenamiento de LightGBM binario
        ↓
Evaluación y comparación contra baselines
        ↓
Serialización del modelo
        ↓
Predicción de los números 00-99
        ↓
Normalización de scores
        ↓
Ranking Top 10
        ↓
CSV, JSON, API y reporte HTML
```

---

# Cambio principal de la arquitectura

La unidad de análisis ya no es una fila por sorteo.

## Arquitectura anterior

```text
1 fila = 1 sorteo
target = número ganador entre 00 y 99
modelo = clasificación multiclase
```

## Arquitectura actual

```text
1 fila = 1 número candidato dentro de un sorteo
target = 1 si el candidato ganó
target = 0 si el candidato no ganó
modelo = clasificación binaria de ranking
```

Cada sorteo se expande a 100 filas:

| Sorteo | Candidato | Target |
|---|---:|---:|
| Sorteo 1 | 00 | 0 |
| Sorteo 1 | 01 | 0 |
| Sorteo 1 | 02 | 0 |
| Sorteo 1 | ... | ... |
| Sorteo 1 | número ganador | 1 |
| Sorteo 1 | ... | ... |
| Sorteo 1 | 99 | 0 |

Por cada sorteo existen:

- 100 candidatos.
- 99 observaciones negativas.
- 1 observación positiva.

El modelo intenta estimar:

```text
P(candidato gana | calendario, momento, frecuencia, racha, temperatura)
```

---

# Estructura del proyecto

```text
predict_jps/
│
├── config.py
├── data_fetcher.py
├── features.py
├── models.py
├── predictor.py
├── validation.py
├── correlations.py
├── report.py
├── pipeline.py
├── run_loop.py
├── api.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── nuevos_tiempos_historico.parquet
│   ├── predicciones_actuales.json
│   ├── predicciones_actuales.csv
│   ├── historial_predicciones.csv
│   │
│   ├── features/
│   │   └── candidate_features.parquet
│   │
│   ├── validation/
│   │   ├── training_metrics.json
│   │   ├── validation_results.csv
│   │   └── feature_importance.csv
│   │
│   └── correlaciones/
│
├── models_store/
│   └── modelos serializados con joblib
│
├── reports/
│   └── reporte.html
│
└── logs/
    └── pipeline.log
```

## Responsabilidad de cada módulo

### `config.py`

Centraliza:

- Rutas del proyecto.
- Configuración de la API.
- Momentos del sorteo.
- Ventanas temporales.
- Columnas predictivas.
- División temporal.
- Parámetros de LightGBM.
- Validación.
- Configuración del loop.

### `data_fetcher.py`

Realiza:

- Descarga histórica inicial.
- Actualización incremental.
- Validación del número ganador.
- Normalización de fechas.
- Codificación del momento.
- Eliminación de duplicados.
- Generación de `id_sorteo`.
- Orden cronológico estable.
- Persistencia en Parquet.

### `features.py`

Realiza:

- Expansión a 100 candidatos por sorteo.
- Variables temporales.
- Variables del número candidato.
- Frecuencias acumuladas.
- Tasas históricas.
- Ventanas de 7, 15, 30, 60 y 90 días.
- Rachas por días y sorteos.
- Temperaturas relativas.
- Construcción de los 100 candidatos para una predicción futura.
- Prevención de fuga de información.

### `models.py`

Debe realizar:

- División temporal por `id_sorteo`.
- Separación 85% desarrollo y 15% test.
- Validación interna para early stopping.
- Entrenamiento de un modelo binario por momento.
- Evaluación por sorteo.
- Comparación contra baselines.
- Serialización mediante `joblib`.

### `predictor.py`

Realiza:

- Carga del modelo de cada momento.
- Determinación de la próxima fecha objetivo.
- Construcción de los 100 candidatos.
- Generación de un score por candidato.
- Normalización de los scores.
- Ranking del `00` al `99`.
- Selección del Top 10.
- Guardado en JSON y CSV.
- Actualización del historial sin duplicados.

### `validation.py`

Debe realizar:

- Validación walk-forward.
- Evaluación temporal por sorteos completos.
- Comparación contra azar uniforme.
- Comparación contra frecuencia histórica.
- Test de permutación.
- Métricas Top-K.
- Mean Reciprocal Rank.
- Log loss por sorteo.

### `correlations.py`

Realiza el análisis exploratorio de:

- Variables numéricas.
- Variables categóricas.
- Día de la semana.
- Momento del sorteo.
- Componentes de fecha.
- Número ganador.
- Color y descripción de la bolita.

Las variables conocidas únicamente después del sorteo no deben utilizarse como entradas del modelo.

### `report.py`

Genera el reporte HTML con:

- Resumen del histórico.
- Frecuencias.
- Números calientes y fríos.
- Ranking predictivo.
- Métricas del modelo.
- Comparación contra baselines.
- Importancia de características.
- Resultados de validación.

### `pipeline.py`

Orquesta un ciclo completo:

```text
fetch
→ features
→ training
→ prediction
→ validation
→ correlations
→ report
```

### `run_loop.py`

Ejecuta periódicamente el pipeline para detectar sorteos nuevos y actualizar los resultados.

### `api.py`

Expone las predicciones y resultados mediante una API.

---

# Variables utilizadas

## Variables temporales

Para cada sorteo se calculan:

```text
day_of_week
dia_mes
mes
anio
dia_anio
es_inicio_mes
es_quincena
es_fin_mes
sin_day_of_week
cos_day_of_week
sin_month
cos_month
sin_day_of_year
cos_day_of_year
```

La clasificación del periodo del mes es:

- Inicio: días 1 al 5.
- Quincena: días 13 al 17.
- Fin: desde el día 26.
- Regular: los días restantes.

Las variables seno y coseno permiten representar correctamente la naturaleza cíclica de:

- Día de la semana.
- Mes.
- Día del año.

## Variables del sorteo

```text
momento_code
```

Codificación:

```text
manana      = 0
mediaTarde  = 1
tarde       = 2
```

## Variables del número candidato

```text
numero_candidato
decena_candidato
unidad_candidato
es_par_candidato
suma_digitos_candidato
```

## Frecuencias acumuladas

```text
frecuencia_global
frecuencia_dia_semana
frecuencia_momento
frecuencia_dia_momento
```

Estas variables indican cuántas veces salió el candidato antes del sorteo evaluado.

## Tasas históricas

```text
tasa_global
tasa_dia_semana
tasa_momento
tasa_dia_momento
```

Las tasas permiten comparar frecuencias aunque existan cantidades diferentes de sorteos en cada grupo.

Ejemplo:

```text
frecuencia_global = 12
sorteos_previos = 1,200
tasa_global = 12 / 1,200
```

## Ventanas temporales

```text
apariciones_7d
apariciones_15d
apariciones_30d
apariciones_60d
apariciones_90d
```

Las ventanas se calculan utilizando días calendario reales, no cantidades de filas.

## Rachas

```text
dias_desde_ultima_aparicion
sorteos_desde_ultima_aparicion
dias_desde_ultima_aparicion_momento
```

Cuando un número nunca ha aparecido en el histórico disponible, se utiliza un valor centinela configurable.

## Temperatura

```text
temperatura_7d
temperatura_15d
temperatura_30d
```

La temperatura compara la tasa reciente del candidato contra su tasa global:

```text
temperatura = tasa_reciente / tasa_global
```

Interpretación:

- Mayor que 1: frecuencia reciente superior a su histórico.
- Cercana a 1: comportamiento similar a su histórico.
- Entre 0 y 1: frecuencia reciente inferior a su histórico.
- Igual a 0: sin apariciones en la ventana o sin información suficiente.

La temperatura es una variable descriptiva. No implica que un número deba aparecer próximamente.

---

# Prevención de fuga de información

La regla principal del proyecto es:

> Las características de un sorteo solamente pueden utilizar resultados anteriores a ese sorteo.

El orden correcto es:

```python
for sorteo in sorteos_ordenados:

    # 1. Construir los 100 candidatos con el historial anterior
    filas_candidatas = construir_candidatos(
        sorteo=sorteo,
        historial=historial_previo,
    )

    # 2. Asignar el target
    filas_candidatas["target"] = (
        filas_candidatas["numero_candidato"]
        == sorteo["numero_ganador"]
    ).astype(int)

    # 3. Incorporar el resultado actual al historial
    historial_previo.actualizar(sorteo)
```

El resultado actual nunca se incluye en:

- Su propia frecuencia.
- Su propia ventana temporal.
- Su propia racha.
- Su propia temperatura.

---

# Partición temporal

Los datos no se dividen aleatoriamente.

La separación principal es:

```text
85% de los sorteos más antiguos → desarrollo
15% de los sorteos más recientes → test final
```

Dentro del bloque de desarrollo se reserva una sección temporal para:

- Validación.
- Early stopping.
- Selección del número de árboles.

## División por sorteo completo

La separación se realiza usando:

```text
id_sorteo
```

Nunca debe dividirse directamente el dataset expandido, porque las 100 filas de un mismo sorteo tienen que permanecer juntas.

Ejemplo:

```python
sorteos = (
    df_candidatos[
        ["id_sorteo", "fecha_sorteo"]
    ]
    .drop_duplicates()
    .sort_values("fecha_sorteo")
)

split_idx = int(len(sorteos) * 0.85)

ids_train = sorteos.iloc[:split_idx]["id_sorteo"]
ids_test = sorteos.iloc[split_idx:]["id_sorteo"]
```

---

# Modelo

El pipeline utiliza un modelo LightGBM binario por momento del sorteo.

Los modelos se entrenan para:

```text
manana
mediaTarde
tarde
```

La variable objetivo es:

```text
target = 1 si numero_candidato == numero_ganador
target = 0 en caso contrario
```

Por cada sorteo existe aproximadamente una relación de:

```text
1 positivo por 99 negativos
```

Por esta razón, la configuración incluye:

```python
"scale_pos_weight": 99.0
```

La métrica operativa principal no debe ser la accuracy binaria, porque un modelo que prediga siempre cero tendría una accuracy cercana al 99%.

La evaluación debe realizarse por sorteo y ranking.

---

# Métricas

## Top-1 accuracy

Indica en cuántos sorteos el ganador real ocupó la primera posición.

Baseline uniforme esperado:

```text
1 / 100 = 1%
```

## Top-5 accuracy

Indica en cuántos sorteos el ganador apareció entre los cinco candidatos con mayor score.

Baseline uniforme esperado:

```text
5 / 100 = 5%
```

## Top-10 accuracy

Indica en cuántos sorteos el ganador apareció en el Top 10.

Baseline uniforme esperado:

```text
10 / 100 = 10%
```

## Mean Reciprocal Rank

Mide la posición promedio del ganador dando mayor peso a los primeros lugares.

```text
MRR = promedio de 1 / posición_del_ganador
```

## Log loss

Evalúa la calidad de la distribución completa de probabilidades.

Penaliza especialmente los casos donde el modelo asigna una probabilidad muy baja al ganador real.

## Baselines

El modelo debe compararse al menos contra:

1. Distribución uniforme.
2. Números más frecuentes históricamente.
3. Números más frecuentes por momento.
4. Números más frecuentes por día de la semana.

---

# Normalización de probabilidades

El modelo binario produce un score independiente para cada candidato.

Los 100 scores se normalizan:

```python
scores = modelo.predict(X_candidatos)
scores = np.clip(scores, 0.0, None)

probabilidades = scores / scores.sum()
```

Después de la normalización:

```text
suma de probabilidades = 1
```

Si todos los scores fueran cero, el sistema utiliza una distribución uniforme:

```text
0.01 para cada candidato
```

Estas probabilidades deben interpretarse como una distribución relativa del ranking, no como evidencia de que el sorteo dejó de ser aleatorio.

---

# Instalación

## 1. Clonar el repositorio

```powershell
git clone https://github.com/Gab20031995/predict_jps.git
cd predict_jps
```

## 2. Crear el entorno virtual

En Windows PowerShell:

```powershell
py -m venv .venv
```

## 3. Activar el entorno

```powershell
.\.venv\Scripts\Activate.ps1
```

## 4. Actualizar pip

```powershell
python -m pip install --upgrade pip
```

## 5. Instalar dependencias

```powershell
python -m pip install -r requirements.txt
```

También pueden instalarse manualmente:

```powershell
python -m pip install pandas requests lightgbm scikit-learn scipy matplotlib joblib pyarrow fastapi uvicorn
```

---

# Uso

## 1. Descargar o actualizar el histórico

```powershell
python data_fetcher.py
```

Este comando:

- Descarga el histórico en la primera ejecución.
- Actualiza solamente el periodo reciente en ejecuciones posteriores.
- Elimina duplicados.
- Genera `id_sorteo`.
- Guarda el resultado en Parquet.

Archivo generado:

```text
data/nuevos_tiempos_historico.parquet
```

## 2. Construir el dataset de candidatos

```powershell
python -c "import config; import pandas as pd; from features import construir_features; df=pd.read_parquet(config.PARQUET_PATH); ft=construir_features(df, guardar=True); print(ft.shape)"
```

Archivo generado:

```text
data/features/candidate_features.parquet
```

Con `N` sorteos, la cantidad esperada de filas es:

```text
N × 100
```

## 3. Entrenar los modelos

```powershell
python models.py
```

Este paso debe entrenar un modelo binario para cada momento.

Los modelos se guardan en:

```text
models_store/
```

## 4. Generar predicciones

```powershell
python predictor.py
```

Archivos generados:

```text
data/predicciones_actuales.json
data/predicciones_actuales.csv
data/historial_predicciones.csv
```

## 5. Ejecutar el análisis de correlaciones

```powershell
python correlations.py
```

Resultados:

```text
data/correlaciones/
```

## 6. Ejecutar la validación robusta

```powershell
python validation.py
```

## 7. Ejecutar el pipeline completo

```powershell
python pipeline.py
```

## 8. Ejecutar el loop continuo

```powershell
python run_loop.py
```

El intervalo se configura mediante:

```python
POLL_INTERVAL_SECONDS = 5 * 60
```

## 9. Levantar la API

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

---

# Validaciones rápidas

## Validar sintaxis

```powershell
python -m py_compile config.py
python -m py_compile data_fetcher.py
python -m py_compile features.py
python -m py_compile models.py
python -m py_compile predictor.py
```

## Verificar el histórico

```powershell
python -c "import pandas as pd, config; df=pd.read_parquet(config.PARQUET_PATH); print(df.shape); print(df.tail().to_string(index=False))"
```

## Verificar IDs duplicados

```powershell
python -c "import pandas as pd, config; df=pd.read_parquet(config.PARQUET_PATH); print('Duplicados:', df['id_sorteo'].duplicated().sum())"
```

Resultado esperado:

```text
Duplicados: 0
```

## Verificar 100 candidatos por sorteo

```powershell
python -c "import pandas as pd, config; df=pd.read_parquet(config.CANDIDATE_FEATURES_PATH); c=df.groupby('id_sorteo').size(); print(c.value_counts()); print('Inválidos:', int((c != 100).sum()))"
```

Resultado esperado:

```text
Inválidos: 0
```

## Verificar un target positivo por sorteo

```powershell
python -c "import pandas as pd, config; df=pd.read_parquet(config.CANDIDATE_FEATURES_PATH); t=df.groupby('id_sorteo')['target'].sum(); print(t.value_counts()); print('Inválidos:', int((t != 1).sum()))"
```

Resultado esperado:

```text
Inválidos: 0
```

## Verificar probabilidades

```powershell
python -c "import json, config; p=json.load(open(config.PREDICTIONS_JSON, encoding='utf-8')); [print(m, sum(x['probabilidades_completas'].values()), x['cantidad_candidatos']) for m,x in p.items()]"
```

Para cada momento se espera:

```text
suma cercana a 1.0
100 candidatos
```

## Verificar historial sin duplicados

```powershell
python -c "import pandas as pd, config; df=pd.read_csv(config.HISTORIAL_PREDICCIONES_CSV); cols=['momento_codigo','fecha_estimada','rank','numero']; print('Duplicados:', df.duplicated(cols).sum())"
```

Resultado esperado:

```text
Duplicados: 0
```

---

# Validación walk-forward

La validación walk-forward divide cronológicamente el histórico en varias ventanas.

Ejemplo conceptual:

```text
Fold 1:
Train → periodo inicial
Test  → ventana posterior

Fold 2:
Train → periodo inicial + ventana anterior
Test  → siguiente ventana

Fold 3:
Train → histórico ampliado
Test  → siguiente ventana
```

Cada fold debe:

1. Entrenar únicamente con el pasado.
2. Evaluar en un periodo posterior.
3. Mantener juntas las 100 filas de cada sorteo.
4. Calcular las métricas por sorteo.
5. Comparar el resultado contra los baselines.

El número de folds se configura mediante:

```python
N_WALKFORWARD_FOLDS = 5
```

---

# Test de permutación

El test de permutación permite evaluar si el rendimiento podría obtenerse por azar.

El procedimiento es:

1. Entrenar el modelo con los targets reales.
2. Calcular la métrica real.
3. Barajar los targets de entrenamiento.
4. Reentrenar el modelo.
5. Calcular nuevamente la métrica.
6. Repetir el proceso.
7. Comparar la métrica real con la distribución permutada.

La configuración predeterminada es:

```python
N_PERMUTATIONS = 200
PERMUTATION_BOOST_ROUND = 60
```

Un resultado favorable del modelo real debe mantenerse fuera del rango de rendimiento obtenido con targets aleatorios.

---

# Predicción futura

Para cada momento, el sistema:

1. Identifica el último sorteo registrado.
2. Construye la siguiente fecha calendario.
3. Asigna la hora configurada del momento.
4. Reconstruye el estado histórico.
5. Genera los candidatos del `00` al `99`.
6. Calcula sus características.
7. Ejecuta el modelo.
8. Normaliza los scores.
9. Ordena el ranking.
10. Guarda el Top 10.

Horarios configurados:

```text
Mañana      → 12:55
Media Tarde → 16:30
Tarde       → 19:30
```

## Limitación del calendario

El sistema calcula inicialmente el día posterior al último sorteo registrado.

Esta lógica no confirma automáticamente:

- Feriados.
- Suspensiones extraordinarias.
- Cambios oficiales de horario.
- Días sin sorteo.

Para manejar esas situaciones debe incorporarse un calendario oficial o una regla de disponibilidad de sorteos.

---

# Resultados no utilizados como features

Las siguientes variables se conocen después del sorteo:

```text
numero_ganador
megan_numero
color_bolita
descripcion_bolita
```

No deben utilizarse directamente como variables predictivas del mismo sorteo.

Pueden conservarse para:

- Análisis exploratorio.
- Correlaciones.
- Validación.
- Reportes.
- Auditoría del resultado.

El uso de estas variables como entrada del mismo sorteo produciría fuga de información.

---

# Automatización

El pipeline puede ejecutarse periódicamente mediante:

- `run_loop.py`
- Programador de tareas de Windows
- Cron en Linux
- Docker
- N8N
- Azure Container Apps
- Otro orquestador compatible

## Windows PowerShell

Ejecutar en otra ventana:

```powershell
Start-Process python -ArgumentList "run_loop.py"
```

## Linux

```bash
nohup python run_loop.py > loop.out 2>&1 &
```

## Detener ejecución manual

En una terminal activa:

```text
Ctrl + C
```

---

# Archivos generados

| Archivo | Descripción |
|---|---|
| `data/nuevos_tiempos_historico.parquet` | Histórico normalizado |
| `data/features/candidate_features.parquet` | Dataset expandido |
| `data/predicciones_actuales.json` | Predicción completa |
| `data/predicciones_actuales.csv` | Top N actual |
| `data/historial_predicciones.csv` | Historial de rankings |
| `data/validation/training_metrics.json` | Métricas de entrenamiento |
| `data/validation/validation_results.csv` | Resultados de validación |
| `data/validation/feature_importance.csv` | Importancia de variables |
| `reports/reporte.html` | Dashboard HTML |
| `logs/pipeline.log` | Registro de ejecución |

---

# Interpretación responsable

Un número con una temperatura alta no está obligado a aparecer.

Un número con una larga racha sin salir tampoco está obligado a aparecer.

Los conceptos de número caliente o frío describen el histórico, pero no modifican automáticamente la probabilidad matemática de un sorteo independiente.

El objetivo del proyecto es determinar, mediante una validación reproducible, si las variables construidas aportan información fuera de muestra o si el rendimiento observado es compatible con el azar.

---

# Próximos pasos

1. Adaptar completamente `models.py` al target binario.
2. Adaptar `validation.py` al ranking de 100 candidatos.
3. Actualizar `pipeline.py` para utilizar el histórico y el dataset expandido correctamente.
4. Adaptar `report.py` a las nuevas métricas.
5. Revisar `correlations.py` para separar análisis predictivo y exploratorio.
6. Incorporar un calendario oficial de sorteos.
7. Evaluar calibración de probabilidades.
8. Registrar los resultados reales posteriores a cada predicción.
9. Comparar rendimiento acumulado contra el azar.
10. Contenerizar el pipeline con Docker.