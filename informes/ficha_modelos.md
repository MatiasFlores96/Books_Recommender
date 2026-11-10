# Ficha de los modelos (referencia para Matt, no va en la tesis)

Armada desde el código (`src/config_final.py` y `src/models/`) el 2026-11-08.
Refleja lo que realmente se corrió. Las mejoras del Two-Tower y del híbrido de
los experimentos 40 a 43 quedaron **adoptadas** el 2026-11-08 (la re-corrida de
todas las tablas terminó el 2026-11-09, ver `resultados.md`; la configuración
anterior es `CONFIG_VARIANTE=v9_tt_sin_ponderar`).

## 1. Las dos tareas

| Tarea | Qué se le pide al modelo | Cómo se mide | Dónde está |
|---|---|---|---|
| Predecir la puntuación | La nota (1 a 10) que el lector le daría a un libro | RMSE y MAE | Tabla 4.2 |
| Ordenar candidatos (*top-N*) | Poner arriba los libros que el lector va a leer | NDCG@10, Recall@10, MAP@10, MRR, *hit*@10 | Tablas 4.1, 4.3, 4.12 |

Todos los modelos ordenan. Los que se entrenan para predecir la puntuación
ordenan según la nota predicha, y por eso ordenan mal (sección 5.3).

## 2. Mapa rápido

| Modelo en la tesis | Nombre en el código | Familia | Se entrena para | Información que usa | ¿Recomienda libros nuevos? |
|---|---|---|---|---|---|
| Aleatorio | `aleatorio` | Sin personalización | — | Ninguna | Al azar |
| Popularidad | `popularity` | Sin personalización | — (cuenta) | Puntuaciones de todos | No |
| Item-kNN | `item_knn` | Vecindad | — (similitudes) | Interacciones y notas | No |
| User-kNN | `user_knn` | Vecindad | — (similitudes) | Interacciones y notas | No |
| BaselineOnly | `baseline_only` | Factorización | Puntuación | Interacciones y notas | No |
| PMF | `pmf` | Factorización | Puntuación | Interacciones y notas | No |
| NMF | `nmf` | Factorización | Puntuación | Interacciones y notas | No |
| SVD | `svd` | Factorización | Puntuación | Interacciones y notas | No |
| ALS | `cf_classic` | *Ranking* implícito | Ordenar | Interacciones (la nota como confianza) | No |
| BPR-MF | `bpr_mf` | *Ranking* implícito | Ordenar | Interacciones (sin la nota) | No |
| EASE | `ease` | *Ranking* implícito | Ordenar | Interacciones (sin la nota) | No |
| Neural CF (regresión) | `neural_cf_regression` | Neuronal con identificadores | Puntuación | Interacciones y notas | No |
| Neural CF (*ranking*) | `neural_cf_ranking` | Neuronal con identificadores | Ordenar | Interacciones (sin la nota) | No |
| *Content-based* | `content_based` | Contenido | — (similitud) | Resumen, autor, editorial, género + historial propio con notas | **Sí** |
| Two-Tower (regresión) | `two_tower_regression` | Modelo propuesto | Puntuación | Interacciones y notas + resumen, género, autor, editorial | **Sí** |
| Two-Tower (*ranking*) | `two_tower` | Modelo propuesto | Ordenar | Interacciones (cada una pesa su nota²) + resumen, género, autor, editorial | **Sí** |
| Híbrido conmutado | `router` | Modelo propuesto | — (combina) | ALS + Two-Tower (*ranking*) | **Sí** (vía el Two-Tower) |

"Libros nuevos" = sin interacciones en el entrenamiento. Los modelos basados
solo en identificadores no tienen vector para esos libros y los dejan al final.

## 3. Cómo funciona cada uno

### Sin personalización

- **Aleatorio.** Baraja los candidatos (al azar pero reproducible, por semilla
  y lector). Predice siempre la media global. Es el piso.
- **Popularidad.** Ordena por el promedio bayesiano de cada libro: su nota media
  "tirada" hacia la media global según cuántas puntuaciones tiene (peso del
  prior m = 2.000). Misma lista para todos. Predice la nota media del libro.

### Vecindad (no entrenan: calculan similitudes)

- **Item-kNN.** "Este libro se parece a los que leíste": similitud coseno entre
  libros según quién los leyó (con contracción 1.000; 2.000 vecinos por libro).
  Puntaje = suma de similitudes con los libros del lector, ponderadas por su
  nota.
- **User-kNN.** "Lectores parecidos a vos leyeron este libro": similitud coseno
  entre lectores (contracción 1.000; 300 vecinos). Puntaje = suma de
  similitudes de los vecinos que leyeron el libro, por la nota que le pusieron.

### Factorización (se entrenan para predecir la puntuación; *surprise*)

Representan a cada lector y libro con vectores; nota predicha ≈ producto
interno (más sesgos, según el modelo). Solo ven los pares puntuados.

- **BaselineOnly.** Sin vectores: nota = media global + sesgo del lector +
  sesgo del libro, estimados por mínimos cuadrados alternados (valores por
  defecto). Mide cuánto se explica sin modelar la interacción. Mejor RMSE.
- **PMF.** Solo vectores, sin sesgos (20 factores; 100 épocas; regularización
  0,3).
- **NMF.** Vectores no negativos, sin sesgos (30 factores; 100 épocas;
  regularización 0,4).
- **SVD.** Vectores más sesgos del lector y del libro (20 factores;
  regularización 0,1; 20 épocas; tasa 0,005), entrenado por descenso por
  gradiente. Revisado en el experimento 39: código correcto, ajuste en un
  óptimo interior.

### *Ranking* implícito (se entrenan para ordenar; solo identificadores)

Ven todas las combinaciones lector–libro: lo leído es positivo y lo no leído,
negativo. Aprenden "qué lee y qué no".

- **ALS.** Factorización de la matriz completa con confianza = α · nota
  (10 factores; regularización 0,05; 15 iteraciones; α = 1), por mínimos
  cuadrados alternados (*implicit*). El mejor modelo de referencia con
  negativos muestreados.
- **BPR-MF.** Factorización con pérdida por pares BPR: cada libro leído debe
  quedar arriba de uno no leído (64 factores; tasa 0,005; regularización 0,01;
  100 iteraciones). Es el control del Two-Tower: misma pérdida, sin contenido.
- **EASE.** Modelo lineal libro–libro con solución cerrada sobre la matriz
  binaria (λ = 2.500). Muy fuerte para *top-N*; el más pesado en memoria.

### Neuronales con identificadores (Neural CF)

Una red reemplaza al producto interno (vectores de 16 y 32 dimensiones; capas
de 64, 32 y 16). Solo identificadores.

- **Neural CF (regresión).** Error cuadrático contra la nota (20 épocas;
  regularización 0,01).
- **Neural CF (*ranking*).** Entropía cruzada con 4 negativos por positivo
  (5 épocas; sin regularización).

### Contenido

- **Content-based.** Cada libro es un vector con el resumen (Sentence
  Transformers) más el *one-hot* de autor, editorial y género, con pesos 100, 1
  y 1 respecto del resumen (elegidos en validación). El perfil del lector es la
  suma de los vectores de sus libros, ponderada por la nota. Ordena por
  similitud con el perfil: en la práctica, primero los libros de autores que el
  lector ya leyó. No aprende de otros lectores. Para predecir la nota usa solo
  la similitud de resúmenes. *(Desde el 2026-11-06; antes usaba solo el
  resumen.)*

### Modelo propuesto

- **Two-Tower (*ranking*).**
  - Torre del libro: identificador (64) + resumen y género por una red densa
    (128, 64, 64) + autor (32) + editorial (32), proyectados a 128 dimensiones.
  - Torre del lector: solo su identificador (128).
  - Afinidad = producto interno de las dos torres.
  - Entrenamiento: pérdida BPR con 8 negativos por positivo; toda lectura es
    positiva y pesa en la pérdida según su nota al cuadrado (normalizado a
    media 1: un 10 pesa 100 veces lo que un 1); 10 épocas; tasa 0,001; lotes
    de 8.192; regularización L2 10⁻⁵.
  - *Dropout* de *cold-start* 0,3: apaga el identificador del libro para que
    aprenda a usar el contenido.
  - Libros nuevos: identificador en cero, se puntúan con el contenido, el
    autor y la editorial.
  - Ponderación por la nota: adoptada el 2026-11-08 (+0.0047 de NDCG@10 en
    validación, 3/3). Antes, un 1 contaba igual que un 10.
- **Two-Tower (regresión).** La misma arquitectura, entrenada para predecir la
  nota (error cuadrático, sin negativos, sin regularización). Ordena mal, como
  todos los que predicen la nota.
- **Híbrido conmutado.**
  - Libros sin interacciones en el entrenamiento: los ordena el Two-Tower
    (*ranking*) solo.
  - El resto: promedio, con igual peso, de los percentiles de ALS y del
    Two-Tower.
  - Usa percentiles porque los puntajes de los dos modelos no son
    comparables.
  - No predice la nota.
  - Adoptado el 2026-11-08. Antes: Two-Tower hasta 10 interacciones y ALS
    solo en el resto (validación 0.4286 → 0.4358; ahora también supera al
    Two-Tower solo).

## 4. Las combinaciones (para no confundirlas)

| Combinación | Junta | Cómo | En la tesis | Pierde los libros nuevos |
|---|---|---|---|---|
| Híbrido conmutado | ALS + Two-Tower | Two-Tower solo en los libros sin interacciones; promedio de percentiles en el resto | Modelo propuesto (3.7, 4.7) | No |
| Híbrido ponderado | ALS + *content-based* | α · ALS + (1 − α) · *content-based*, puntajes normalizados | Alternativa descartada (3.7, Tabla 3.6) | Sí |
| Fusión de percentiles | ALS + Two-Tower | Promedio de percentiles en todos los libros | Control (4.7, Tabla 4.11) | Sí |
| Conmutación pura | ALS + Two-Tower | Two-Tower en los libros sin interacciones; ALS solo en el resto | Control (4.7, Tabla 4.11) | No |
| ALS + *content-based* con atributos | ALS + *content-based* | Conmutación, umbral 0 | Fuera de la tesis (exp. 36; empata con el híbrido anterior) | No |

## 5. Probado y fuera de la tesis

- **Regla por autor** (exp. 36): ordena por cuántos libros del autor leyó el
  lector y después por popularidad. No alcanza al Two-Tower.
- **Híbrido ALS + *content-based* con atributos** (exp. 36): empata con el
  híbrido conmutado. Respuesta preparada para la defensa.
- **Perfil de autores en la torre del lector** (exp. 40): no mejora.
- **Ponderación por la nota con otras formas** (exp. 40 y 42): lineal, umbral
  7 y potencias 3 y 4. Ninguna supera a la cuadrática por más del margen.
- **Otros umbrales y pesos del híbrido** (exp. 41 y 42): la grilla es plana;
  se eligió la combinación más simple.
- **Variantes del Two-Tower del Anexo B**: perfiles de contenido del lector,
  críticas, sentimiento, otras dimensiones, etc. Sí están en la tesis, como
  pruebas descartadas.

## 6. Términos que se confunden

- **ALS y SVD.** Los dos son factorización, pero SVD predice la nota sobre los
  pares puntuados y ALS separa lo leído de lo no leído sobre todos los pares.
  En el código, `cf_classic` tiene adentro los dos; en la tesis son modelos
  distintos.
- **"CF clásico".** Nombre viejo del código y de los CSV (fila "CF clasico").
  En la tesis es **ALS**.
- **"ROUTER".** Nombre del código y de los CSV. En la tesis es **híbrido
  conmutado**.
- **Híbrido conmutado, conmutación pura y fusión.** El híbrido de la tesis
  conmuta solo en los libros sin interacciones (Two-Tower) y en el resto
  promedia ALS y el Two-Tower. Los dos controles de la Tabla 4.11 son sus
  partes por separado: la conmutación pura (ALS solo en los libros con
  historial; era el híbrido hasta el 2026-11-08) y la fusión (promedio en todos
  los libros, sin conmutar). En el código el híbrido es `modo="mixto"`, pero
  en la tesis no se usa "mixto": choca con el *mixed hybrid* de Burke.
- **Two-Tower (*ranking*) y Two-Tower (regresión).** Misma arquitectura, otro
  objetivo. Cuando la tesis dice "el Two-Tower" a secas, es el de *ranking*.
- ***Content-based* y Two-Tower.** Ven el mismo contenido. El *content-based*
  no aprende de otros lectores; el Two-Tower sí (identificadores y BPR).
- **"Atributos categóricos".** En la tesis, solo el autor y la editorial. El
  género también es categórico, pero entra junto con el resumen.
- **"Libros sin historial" y "lectores sin historial".** Sin interacciones en
  el entrenamiento. Son cosas distintas: el Two-Tower resuelve lo primero; lo
  segundo no lo resuelve ningún modelo personalizado.
- **Negativos muestreados y catálogo completo.** Los dos protocolos de
  evaluación: 100 libros al azar más los leídos, o todo el universo. El orden
  de los modelos cambia entre uno y otro (4.8).
