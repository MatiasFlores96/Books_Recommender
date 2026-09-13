# Planificación de tesis — Sistemas de recomendación sobre quelibroleo.com

*Documento de trabajo. Última actualización: julio 2026.*

---

## 0. Contexto y decisión de pivot

Tesis anterior (VG_Recommender, predicción de éxito de videojuegos) pivotada por resultados
no satisfactorios para Matías ni su director. Nuevo foco: **sistemas de recomendación de
libros**, usando datos propios scrapeados de quelibroleo.com. Se reutiliza parte del stack
técnico (Two-Tower en JAX/Keras) y la lógica de split temporal ya validada en el proyecto anterior.

---

## 1. Dataset

**Origen:** scraping propio de quelibroleo.com (scripts `00`–`04` en `codigo.zip`).

**Tablas (`data.db`):**

| Tabla | Filas | Notas |
|---|---|---|
| `libros` | 128.743 | Solo 50.523 (39.2%) tienen metadata completa; el resto son libros indexados vía editoriales pero nunca scrapeados en detalle |
| `lectores` | 11.285 | 10.673 tienen al menos una interacción |
| `interacciones` | 461.408 | Rating explícito, escala 1–10, fechas 2008–2024 |

**Holdout (`data_test.db`):** `interacciones_test`, 18.419 filas. No es 100% del
año 2025 como se creía originalmente — son 12.977 filas de 2025 y 5.442 de 2026
(hasta 2026-06-17), un holdout congelado con "toda la actividad reciente al
momento de armarlo" (ver resultados.md, 2026-09-06), no un corte estricto por
año calendario. No invalida el split: sigue siendo estrictamente posterior a
train. Split **temporal** ya armado (no aleatorio) — train ≤2024, test = holdout
congelado (ene 2025–jun 2026).

**Estadísticas clave:**

- **Sparsity de la matriz usuario-item: 99.91%** (densidad 0.09%)
- Long-tail marcado: mediana de 2 interacciones por libro, 9 por usuario (máximos de 2231 y 2260 respectivamente)
- Rating sesgado hacia positivo (predominan 6–10, sobre todo 8)
- **Cold-start en test:** de 9.517 libros en test, 2.650 son nuevos (no vistos en train). De 884 usuarios, solo 16 son nuevos.
- Universo de libros con metadata + interacciones: **48.067**
- `resumen` disponible en 50.480 libros (media ~723 caracteres) → usable para embeddings de contenido
- `genero`: 15 categorías limpias, sin nulos
- 1 registro con fecha corrupta (`"muy poco creíbles"`) — trivial de descartar

**Extensión pendiente — críticas de texto (H4):**

Confirmado por scraping manual de `quelibroleo.com/{id_libro}#comentarios` (ej. página de
"Patria", 340 críticas sobre 1.700 votos ≈ 20% de cobertura texto/rating): existe una
sección de reseñas de texto libre por libro, con usuario, texto, fecha relativa y contadores
de utilidad (votos a favor/en contra). **No está en la base actual** — es un endpoint
distinto al que usa `03_update_interacciones.py` (que scrapea por lector, no por libro), así
que requiere un scraper nuevo (`05_criticas_libros.py`) iterando sobre los `id_libro`
existentes con interacciones. Pendiente de scrapear y validar (ver sección 9).

---

## 2. Título tentativo

*"Comparación de arquitecturas de recomendación sobre datos de lectura social: filtrado
colaborativo, contenido y modelos neuronales en un escenario de alta sparsity"*

## 3. Objetivos

**General:** comparar el desempeño de un modelo Two-Tower neuronal contra enfoques clásicos
de recomendación (colaborativo y basado en contenido) en un dataset real de libros con alta sparsity.

**Específicos:**
1. Caracterizar el dataset (EDA formal).
2. Implementar y ajustar baselines: popularidad, CF (SVD/ALS), content-based, Neural CF.
3. Adaptar el Two-Tower de VG_Recommender al dominio de libros.
4. Evaluar todos los modelos bajo el mismo protocolo (split temporal).
5. Analizar el comportamiento en cold-start de ítems.

## 4. Preguntas de investigación / hipótesis

- **H1:** el Two-Tower supera al CF puro en ranking metrics globales, dado el nivel de sparsity del dataset.
- **H2:** el CF puro colapsa en el segmento cold-start; el Two-Tower degrada menos al incorporar contenido.
- **H3:** el content-based puro es competitivo en cold-start pero pierde precisión en usuarios con historial rico.
- **H4:** los embeddings agregados de críticas de lectores reales aportan una caracterización
  semántica del libro más rica que el `resumen` editorial (contenido de marketing, no de
  lectura real), mejorando el desempeño del Two-Tower — especialmente en libros donde el
  resumen oficial es genérico pero ya acumularon críticas tempranas.

> **Origen de H4:** sugerencia del director de tesis. Se integra como una fuente de contenido
> adicional dentro del ablation ya planificado para el Two-Tower (sección 6.3), no como un
> pilar o pipeline separado — mantiene la jerarquía núcleo/contexto (sección 6.2).

---

## 5. Estructura de capítulos

1. **Introducción** — motivación, problema, objetivos, hipótesis
2. **Estado de la cuestión**
   - CF clásico: memory-based (KNN) vs model-based (SVD, ALS)
   - Content-based: TF-IDF, embeddings semánticos
   - Modelos neuronales: Neural CF, Two-Tower / dual encoder
   - Cold-start: item vs user, estrategias de mitigación
   - Evaluación en recsys: rating prediction (RMSE/MAE) vs top-N ranking (NDCG/Recall/MRR) — por qué ambos importan
3. **Dataset y EDA** — lo detallado en la sección 1, incluyendo subsección de
   **validación de consistencia de las críticas de texto** (¿el sentimiento del texto
   correlaciona con el rating numérico del mismo lector? correlación fuerte → texto aporta
   matiz semántico sobre el rating; correlación floja → texto trae señal genuinamente
   distinta. Cualquiera de las dos es un resultado válido para la tesis, no un callejón
   sin salida)
4. **Metodología** — modelos, diseño experimental, ablations, protocolo de evaluación
5. **Resultados** — comparación entre modelos, ablations, análisis por segmento/caso
6. **Discusión** — conexión con H1/H2/H3, trade-offs, limitaciones
7. **Conclusiones y trabajo futuro**

---

## 6. Diseño experimental

### 6.1 Matriz modelo × objetivo de entrenamiento

| Modelo | Variante regresión (RMSE/MAE) | Variante ranking (NDCG/Recall) |
|---|---|---|
| Popularidad | promedio por libro | orden por popularidad/Bayesian average |
| CF (SVD/ALS) | predicción directa de rating | orden por score predicho |
| Neural CF | salida con MSE loss | salida con BPR / sampled softmax |
| Content-based | rating estimado por similaridad ponderada | orden por similaridad |
| Two-Tower | entrenado con MSE | entrenado con loss de ranking (BPR) |

Esto habilita una pregunta extra: **¿el objetivo de entrenamiento importa más que la
arquitectura?** — ablation natural que suma robustez.

### 6.2 Jerarquía núcleo / contexto (decisión de scope)

Para evitar diluir la profundidad por cubrir amplitud:

- **Two-Tower (núcleo, aporte central):** rigor completo — ablations internos, multi-seed,
  ambos objetivos de entrenamiento, análisis cualitativo.
- **Baselines (CF, Content-based, Neural CF, Popularidad):** tuneados con seriedad estadística
  para dar contexto comparativo, sin ablations internos propios.
- **Múltiples splits temporales:** se aplican como validación de robustez al final, no en
  paralelo desde el día 1.

### 6.3 Elementos de rigurosidad

1. **Tuning real** por modelo (grid/random search, validation set dentro del train, nunca tocar 2025)
2. **Significancia estadística:** mínimo 5 seeds por corrida, reportar media ± desvío,
   test de Wilcoxon signed-rank sobre métricas por usuario
3. **Ablations del Two-Tower:**
   - sin torre de contenido (solo IDs) vs completo
   - fuentes de contenido (ver tabla extendida abajo)
   - sensibilidad al tamaño de embedding (32 / 64 / 128)

   **Tabla de ablation de fuentes de contenido (extendida con H4):**

   | Fuente de contenido | Descripción |
   |---|---|
   | Solo `genero` | baseline mínimo |
   | Solo `resumen` | contenido editorial (sinopsis de marketing) |
   | Solo `criticas_texto` (agregado por libro) | contenido generado por lectores reales |
   | `resumen` + `criticas_texto` | combinación completa |

   Arquitectónicamente no cambia el diseño de `src/models/two_tower.py`: `content_features`
   ya estaba pensado como lista configurable (`[resumen, genero]`); `criticas_texto` es
   simplemente otra opción en esa lista.
4. **Robustez del split:** repetir con 2–3 ventanas temporales distintas
   (ej. train≤2022/test 2023-24, train≤2023/test 2024, train≤2024/test 2025)
5. **Análisis cualitativo:** 3–4 casos de usuario representativos (muy activo, cold-start,
   gustos nicho) — mostrar recomendaciones concretas de cada modelo
6. **Reproducibilidad:** todo seedeado, pipeline versionado (Git), decisiones de
   preprocesamiento documentadas y justificadas (sensitivity analysis cuando aplique)

---

## 7. Librerías recomendadas por modelo

| Modelo | Librería(s) | Motivo |
|---|---|---|
| Popularidad | `pandas` / `numpy` | No requiere nada especializado |
| CF — rating prediction | `scikit-surprise` | SVD, SVD++, KNN baselines, RMSE/MAE integrado |
| CF — ranking | `implicit` (Ben Frederickson) | ALS/BPR optimizado para sparse + top-N, estándar de industria |
| Content-based | `sentence-transformers` (modelo multilingüe, ej. `paraphrase-multilingual-mpnet-base-v2`) + `scikit-learn` (TF-IDF como ablation) + `faiss` si hace falta acelerar similaridad | Texto en español, comparar embeddings semánticos vs TF-IDF clásico |
| Neural CF | Keras 3 (backend torch) — implementación propia | Consistencia con el stack del Two-Tower, reutiliza infraestructura, control total sobre las dos variantes de loss. Decisión 2026-09-06: se descartó JAX (sin razón técnica en esta máquina, sin GPU/TPU) — Keras 3 con backend torch, ya instalado, mismo código sea cual sea el backend |
| Two-Tower | Keras 3 (backend torch) — adaptado del Two-Tower de VG_Recommender | El código real de referencia (`25_two_tower_search.py`) está en PyTorch puro, no JAX/Keras como se pensaba originalmente — corregido tras revisar el repo |
| Validación cruzada de baselines (opcional) | `RecBole` | Librería de investigación con implementaciones benchmarkeadas; usar como chequeo de que los números caseros no estén desviados |
| Análisis de sentimiento de críticas (validación H4) | `sentence-transformers` (mismo modelo multilingüe del content-based) o un modelo de sentimiento en español pre-entrenado (ej. `pysentimiento`) | Chequear consistencia texto↔rating antes de comprometerse a usar el texto como feature |

---

## 8. Arquitectura de código

### 8.1 Estructura de carpetas

```
BookRec_Thesis/
├── data/
│   ├── raw/                  # data.db, data_test.db tal cual
│   └── processed/            # parquet limpios, con split aplicado — fuente única para todos los modelos
├── src/
│   ├── data/
│   │   ├── loader.py         # lee sqlite, devuelve DataFrames
│   │   ├── preprocessing.py  # limpieza, filtros
│   │   └── splitting.py      # genera los distintos splits temporales
│   ├── models/
│   │   ├── base.py           # interfaz común: fit(), predict_rating(), rank_topk()
│   │   ├── popularity.py
│   │   ├── cf_classic.py     # surprise + implicit
│   │   ├── content_based.py
│   │   ├── neural_cf.py
│   │   └── two_tower.py
│   ├── evaluation/
│   │   ├── metrics.py        # RMSE, MAE, NDCG@k, Recall@k, MRR — una sola implementación
│   │   └── evaluator.py      # corre un modelo entrenado contra un split, devuelve métricas
│   └── experiment.py         # orquesta: config -> data -> modelo -> eval -> log MLflow
├── configs/
│   ├── base.yaml
│   └── runs/                 # un yaml por corrida, hereda de base
├── mlruns/                   # tracking local de MLflow
├── notebooks/                # solo exploración/gráficos sobre resultados ya generados
└── models_saved/             # checkpoints, nombrados por run_id
```

### 8.2 Principios de diseño

- **Cada experimento es una config (yaml), no un notebook distinto.** Ablations = generar
  N yamls con un loop, correr el mismo `experiment.py`.
- **Interfaz común (`base.py`)** para todos los modelos → `evaluator.py` calcula las métricas
  una sola vez, igual para Popularidad que para Two-Tower. Evita bugs de leakage por
  reimplementar evaluación por modelo.
- **`data/processed/` se genera una vez**, todos los modelos consumen exactamente eso —
  evita inconsistencias entre pipelines de distintos modelos.
- **Tracking con MLflow:** un `experiment_group` por tipo de comparación (ej.
  `two_tower_ablations`, `baseline_comparison`), no uno por modelo individual. Params
  logueados = config yaml aplanado (única fuente de verdad). Corre local (`mlflow ui`
  sobre `mlruns/`), sin servidor ni cuenta necesaria.

### 8.3 Esqueleto de `experiment.py`

```python
import mlflow

def run_experiment(config_path):
    config = load_config(config_path)
    mlflow.set_experiment(config.experiment_group)

    with mlflow.start_run(run_name=config.run_id):
        mlflow.log_params(config.to_dict())
        mlflow.set_tag("model_family", config.model)

        data = load_split(config.split)
        model = build_model(config)
        model.fit(data.train, config)

        metrics = evaluate(model, data.test, config)
        mlflow.log_metrics(metrics)

        if config.save_model:
            mlflow.log_artifact(model.checkpoint_path)
```

---

## 9. Próximos pasos (pendientes)

Orden de trabajo acordado: **de a poco, validando cada pieza antes de invertir en la
siguiente.**

- [ ] **Paso 1 — Piloto de scraping de críticas (chico, acotado):** scrapear las críticas
      de una muestra reducida de libros (ej. 50–100, priorizando los de mayor cantidad de
      interacciones) para tener datos reales con los que validar, sin comprometerse todavía
      a scrapear los 48.067 libros completos.
- [ ] **Paso 2 — Validación de consistencia:** con esa muestra, chequear correlación
      sentimiento↔rating y calidad/limpieza del texto obtenido. Decidir en base a esto si
      se justifica el scraping completo.
- [ ] **Paso 3 — Scraping completo de críticas** (`05_criticas_libros.py`), solo si el
      Paso 2 da resultados que lo justifiquen.
- [ ] Armar notebook de EDA formal (Capítulo 3) a partir de las estadísticas ya calculadas
      (incluye la subsección de validación de críticas una vez scrapeadas)
- [ ] Definir pipeline de preprocesamiento/split (`src/data/`)
- [ ] Scaffold del repo (carpetas, `base.py`, `experiment.py`, `environment.yml` con
      surprise, implicit, sentence-transformers, mlflow, jax/keras)
- [ ] Llevar este documento al director para validación antes de empezar a programar en serio
