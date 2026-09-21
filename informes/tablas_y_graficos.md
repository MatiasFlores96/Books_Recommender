
# Tablas y gráficos


## Datos y particiones

Dataset propio, construido con scraping de quelibroleo.com.

| Tabla | Filas | Detalle |
|---|---|---|
| Libros | 136.404 | título, autor, editorial, género, año, resumen |
| Lectores | 11.345 | seudonimizados |
| Interacciones | 500.725 | puntuaciones de 1 a 10, 2008 – 2026 |
| Críticas | 105.401 | reseñas de texto libre |
| Universo de evaluación | 48.868 | libros con resumen y al menos una interacción |

*Sparsity del 99,91%: de todas las combinaciones lector × libro posibles, solo una de cada mil está observada.*

### Dos cortes temporales

La partición es por fecha, no aleatoria: el modelo entrena con el pasado y se evalúa prediciendo el futuro. Un corte aleatorio le dejaría ver interacciones posteriores a las que debe predecir.

| Partición | Rango | Filas | Lectores | Libros |
|---|---|---|---|---|
| train — entrenamiento final | 2008 – 2024 | 461.512 | 10.670 | 46.049 |
| test — evaluación final | 2025 – 2026 | 18.419 | 878 | 9.246 |
| train_tune — ajuste | 2008 – 2022 | 430.072 | 10.036 | 42.412 |
| validation — selección | 2023 – 2024 | 31.440 |  1.738 | 12.301 |

*El ajuste de hiperparámetros ocurre enteramente dentro del período de entrenamiento, sin tocar test.*


## Resultados sobre test

Evaluación final: entrenamiento hasta 2024, medición sobre 2025-26. Protocolo de 100 negativos muestreados, promedio de 5 semillas.

| Modelo | RMSE | MAE | NDCG@10 | Recall@10 | MAP@10 |  Hit frío | Hit cálido |
|---|---|---|---|---|---|---|---|
| Popularidad | 2.2363 | 1.5828 | 0.4581 | 0.3298 | 0.3814 |  0.0000 | 0.2310 |
| Content-based | 2.2388 | 1.5697 | 0.2017 | 0.1583 | 0.1367 |  0.0720 | 0.1038 |
| Item-kNN | 2.2870 | 1.6044 | 0.5533 | 0.4316 | 0.5025 |  0.0017 | 0.2896 |
| CF clásico | **2.1950** | **1.5206** | 0.5756 | 0.4496 | 0.5310 |  0.0017 | **0.3005** |
| Neural CF (regresión) | 2.2407 | 1.5681 | 0.4100 | 0.3001 | 0.3256 |  0.0017 | 0.2103 |
| Neural CF (ranking) | (6.5364) | (5.5634) | 0.5203 | 0.4147 | 0.4599 |  0.0017 | 0.2760 |
| Two-Tower (regresión) | 2.2333 | 1.5494 | 0.2903 | 0.2143 | 0.2033 |  0.1131 | 0.1183 |
| Two-Tower (ranking) | (5.2470) | (4.5631) | 0.6149 | **0.5081** | 0.5732 |  **0.1800** | 0.2678 |
| Router | **2.1950** | **1.5206** | **0.6179** | 0.5067 | **0.5733** | 0.1382 | 0.2792 |


## Resultados sobre validación

Partición donde se eligieron todas las configuraciones: entrenamiento hasta 2022, medición sobre 2023-24.

| Modelo | RMSE | NDCG@10 | Recall@10 | Hit frío | Hit cálido | Puesto | en test |
|---|---|---|---|---|---|---|---|
| **Popularidad** | 1.9412 | **0.4385** | 0.3240 | 0.0000 | **0.2451** | **1.º** | 6.º |
| Router | **1.8099** | 0.4285 | **0.3522** | 0.1228 | 0.2237 | 2.º | **1.º** |
| Two-Tower (ranking) | (4.9674) | 0.4239 | 0.3515 | **0.1564** | 0.2123 | 3.º | 2.º |
| CF clásico | **1.8099** | 0.4041 | 0.3146 | 0.0114 | 0.2437 | 4.º | 3.º |
| Item-kNN | 1.9120 | 0.3829 | 0.2940 | 0.0114 | 0.2337 | 5.º | 4.º |
| Neural CF (ranking) | (6.0383) | 0.3656 | 0.2867 | 0.0114 | 0.2232 | 6.º | 5.º |
| Neural CF (regresión) | 1.8520 | 0.3009 | 0.2156 | 0.0114 | 0.1808 | 7.º | 7.º |
| Two-Tower (regresión) | 1.8333 | 0.2241 | 0.1618 | 0.1120 | 0.1079 | 8.º | 8.º |
| Content-based | 1.8727 | 0.1725 | 0.1392 | 0.0814 | 0.0951 | 9.º | 9.º |



## Costo

La inferencia se mide ordenando el catálogo completo para un lector, que es lo que hace un sistema desplegado. Medirla con los 109 candidatos del protocolo muestreado subestimaría el costo de los modelos que escalan mal.

| Modelo | Entrenamiento | Inferencia | vs CF | Parámetros | Externos |
|---|---|---|---|---|---|
| Popularidad | 0,1 s | 27,8 ms | 0,4× | 92.098 | — |
| Content-based | 7,1 s | 106,5 ms | 1,5× | 914.580 | 37,6 M |
| Item-kNN | 24,1 s | 99,2 ms | 1,4× | 42.810.665 | — |
| CF clásico | 2,6 s | 73,1 ms | 1,0× | 1.758.289 | — |
| Neural CF (regresión) | 20,8 s | 97,0 ms | 1,3× | 2.729.313 | — |
| Neural CF (ranking) | 25,2 s | 95,8 ms | 1,3× | 2.729.313 | — |
| Two-Tower (regresión) | 42,6 s | 33,2 ms | 0,5× | 12.802.304 | 38,5 M |
| Two-Tower (ranking) | 287,4 s | 34,3 ms | 0,5× | 12.802.304 | 38,5 M |
| Router | 292,2 s | 167,9 ms | 2,3× | 14.560.593 | 38,5 M |



