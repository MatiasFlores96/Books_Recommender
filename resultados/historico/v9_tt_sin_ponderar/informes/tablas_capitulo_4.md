# Tablas del Capítulo 4 (secciones 4.4 a 4.11)

Generado por experimentos/32_tablas_capitulo_4.py. No editar a mano.

::tabla Tabla 4.5. Acierto (*hit*@10) de ALS, el Two-Tower y el híbrido conmutado según la cantidad de interacciones del libro en el entrenamiento, en test (negativos muestreados, promedio de tres semillas), junto con la proporción de las interacciones de test y el año de edición mediano de cada segmento. En negrita, el mejor valor de cada fila. Elaboración propia.
| Interacciones del libro en entrenamiento | Proporción de las interacciones de test | Año de edición (mediana) | ALS | Two-Tower | Híbrido conmutado |
|---|---|---|---|---|---|
| 0 | 23,8% | 2025 | 0.0015 | **0.1793** | 0.1378 |
| 1 | 6,8% | 2018 | 0.0039 | **0.0149** | 0.0088 |
| 2 | 4,7% | 2017 | 0.0080 | **0.0373** | 0.0269 |
| 3 a 5 | 9,3% | 2018 | 0.0241 | **0.0524** | 0.0399 |
| 6 a 20 | 18,0% | 2017 | 0.1403 | **0.1537** | 0.1129 |
| 21 a 100 | 21,4% | 2017 | **0.4308** | 0.3398 | 0.3802 |
| Más de 100 | 16,1% | 2011 | **0.6767** | 0.5925 | 0.6582 |

::tabla Tabla 4.6. NDCG@10 según la cantidad de interacciones del lector en el entrenamiento, en test (negativos muestreados, semilla 42). En negrita, el mejor valor de cada fila. Elaboración propia.
| Interacciones del lector en entrenamiento | Lectores | Popularidad | ALS | Two-Tower | Híbrido conmutado |
|---|---|---|---|---|---|
| 0 | 14 | **0.6899** | 0.1602 | 0.1602 | 0.1602 |
| 1 a 5 | 60 | 0.3778 | 0.4698 | **0.5290** | 0.5107 |
| 6 a 20 | 103 | 0.4241 | 0.5578 | 0.6035 | **0.6096** |
| 21 a 100 | 304 | 0.4424 | 0.5844 | 0.6030 | **0.6174** |
| Más de 100 | 397 | 0.4755 | 0.6088 | 0.6446 | **0.6506** |

::tabla Tabla 4.7. Variantes del Two-Tower que incorporan las críticas como contenido del libro (validación, promedio de tres semillas). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración propia.
| Prueba | Variante | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| Fuente de contenido | Resumen (configuración vigente) | 0.4149 | 0.1650 | 0.2058 |
|  | Críticas separadas por polaridad, en lugar del resumen | 0.3932 | 0.0114 | 0.2404 |
|  | Resumen + críticas separadas por polaridad | 0.4052 | 0.0708 | 0.2287 |
| Sentimiento de las críticas | Resumen (configuración vigente) | 0.4190 | 0.1689 | 0.2063 |
|  | Resumen + sentimiento de las críticas | 0.4135 | 0.0964 | 0.2247 |

::tabla Tabla 4.8. Disponibilidad de críticas utilizables según la cantidad de interacciones del libro en el entrenamiento: proporción de las interacciones de test sobre libros con al menos una crítica y mediana de críticas de esos libros. Elaboración propia.
| Interacciones del libro en entrenamiento | Interacciones de test sobre libros con críticas | Críticas por libro (mediana) |
|---|---|---|
| 0 | 0,0% | — |
| 1 | 31,0% | 1 |
| 2 | 45,5% | 1 |
| 3 a 5 | 70,6% | 1 |
| 6 a 20 | 91,9% | 2 |
| 21 a 100 | 99,0% | 8 |
| Más de 100 | 99,3% | 36 |

::tabla Tabla 4.9. Ablación del Two-Tower sobre su configuración final (validación, promedio de tres semillas). Δ: variación de NDCG@10 respecto de la configuración final. La penúltima columna indica en cuántas semillas el test de Wilcoxon por lector arroja un p-valor menor a 0,05. Elaboración propia.
| Grupo | Variante | NDCG@10 | Δ NDCG@10 | Semillas con p < 0,05 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|---|---|
| Referencia | Configuración final | 0.4239 | — | — | 0.1564 | 0.2123 |
| Composición de la torre | Solo identificador (sin contenido ni atributos) | 0.3750 | −0.0488 | 3 de 3 | 0.0114 | 0.2289 |
|  | Solo resumen y género (sin identificador, autor ni editorial) | 0.3094 | −0.1145 | 3 de 3 | 0.1161 | 0.1665 |
| Contenido y atributos | Sin resumen | 0.4212 | −0.0027 | 1 de 3 | 0.1574 | 0.2113 |
|  | Sin género | 0.4228 | −0.0011 | 0 de 3 | 0.1527 | 0.2128 |
|  | Sin autor | 0.4152 | −0.0086 | 3 de 3 | 0.1141 | 0.2208 |
|  | Sin editorial | 0.4208 | −0.0031 | 1 de 3 | 0.1498 | 0.2129 |
|  | Sin autor ni editorial | 0.4039 | −0.0199 | 3 de 3 | 0.0952 | 0.2211 |
| Entrenamiento | Sin *dropout* de *cold-start* | 0.4192 | −0.0047 | 3 de 3 | 0.1365 | 0.2162 |

::tabla Tabla 4.10. Acierto (*hit*@10) del Two-Tower con y sin el atributo de autor, según el historial del libro y el autor aparezca o no en el entrenamiento (validación, promedio de tres semillas). Elaboración propia.
| Libros | Proporción de las interacciones de validación | Configuración final | Sin autor | Diferencia |
|---|---|---|---|---|
| Sin historial, autor conocido | 15,1% | 0.2151 | 0.1256 | −0.0896 |
| Sin historial, autor desconocido | 8,6% | 0.0527 | 0.1028 | +0.0501 |
| Con historial | 76,3% | 0.2123 | 0.2199 | +0.0077 |

::tabla Tabla 4.11. ALS, el Two-Tower y sus dos combinaciones en test (negativos muestreados, promedio de cinco semillas). La fusión de percentiles promedia los percentiles de ambos modelos en todos los libros, mientras que el híbrido conmutado asigna cada libro a uno de ellos según su historial. Ambas combinaciones se construyen con los mismos modelos de las dos primeras filas. En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| ALS | 0.5756 | 0.4496 | 0.0017 | 0.3005 |
| Two-Tower | 0.6149 | **0.5081** | **0.1800** | 0.2678 |
| Fusión de percentiles | 0.5864 | 0.4648 | 0.0017 | **0.3069** |
| Híbrido conmutado | **0.6177** | 0.5043 | 0.1389 | 0.2795 |

::tabla Tabla 4.12. NDCG@10 y Recall@10 en catálogo completo (semilla 42), junto con el NDCG@10 con negativos muestreados (Tabla 4.1). Entre paréntesis, el puesto del modelo en la columna. En negrita, el mejor valor de cada columna. Elaboración propia.
| Familia | Modelo | NDCG@10, catálogo completo | Recall@10, catálogo completo | NDCG@10, negativos muestreados |
|---|---|---|---|---|
| Sin personalización | Aleatorio | 0.0002 (15) | 0.0000 (15) | 0.1184 (16) |
|  | Popularidad | 0.0197 (8) | 0.0162 (8) | 0.4581 (9) |
| Vecindad | Item-kNN | 0.0260 (4) | 0.0196 (5) | 0.5533 (5) |
|  | User-kNN | 0.0244 (7) | 0.0181 (7) | 0.5504 (6) |
| Factorización | BaselineOnly | 0.0090 (12) | 0.0072 (11) | 0.3958 (11) |
|  | PMF | 0.0001 (16) | 0.0000 (16) | 0.1285 (15) |
|  | NMF | 0.0000 (17) | 0.0000 (17) | 0.0975 (17) |
|  | SVD | 0.0062 (13) | 0.0046 (13) | 0.3695 (12) |
| *Ranking* implícito | ALS | 0.0260 (5) | 0.0203 (4) | 0.5756 (3) |
|  | BPR-MF | **0.0306** (1) | **0.0252** (1) | 0.4978 (8) |
|  | EASE | 0.0290 (3) | 0.0218 (3) | 0.5752 (4) |
| Neuronales con identificadores | Neural CF (regresión) | 0.0093 (11) | 0.0071 (12) | 0.4100 (10) |
|  | Neural CF (*ranking*) | 0.0187 (9) | 0.0123 (9) | 0.5203 (7) |
| Contenido | *Content-based* | 0.0015 (14) | 0.0013 (14) | 0.2017 (14) |
| Modelo propuesto | Two-Tower (regresión) | 0.0121 (10) | 0.0079 (10) | 0.2903 (13) |
|  | Two-Tower (*ranking*) | 0.0251 (6) | 0.0184 (6) | 0.6149 (2) |
|  | Híbrido conmutado | 0.0295 (2) | 0.0230 (2) | **0.6179** (1) |

::tabla Tabla 4.13. Los cinco modelos con mayor NDCG@10 en catálogo completo (semilla 42): métricas de *ranking*, acierto en libros sin y con historial y proporción de libros sin historial en las listas recomendadas. Los modelos se entrenan nuevamente para esta comparación, por lo que sus valores pueden diferir de los de la Tabla 4.12, en particular en los modelos neuronales (sección 3.10). En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido | Libros sin historial en las listas |
|---|---|---|---|---|---|
| ALS | 0.0260 | 0.0203 | 0.0000 | 0.0145 | 0,0% |
| BPR-MF | **0.0304** | **0.0250** | 0.0000 | **0.0175** | 0,0% |
| EASE | 0.0290 | 0.0218 | 0.0000 | 0.0153 | 0,0% |
| Two-Tower | 0.0251 | 0.0159 | **0.0120** | 0.0117 | 4,1% |
| Híbrido conmutado | 0.0297 | 0.0228 | 0.0092 | 0.0140 | 3,4% |

::tabla Tabla 4.14. Métricas de composición de las listas en catálogo completo (semilla 42). Elaboración propia.
| Familia | Modelo | Cobertura | Gini | Novedad | Diversidad intra-lista | Serendipia |
|---|---|---|---|---|---|---|
| Sin personalización | Aleatorio | 0.1643 | 0.8486 | 17.47 | 0.7036 | 0.0005 |
|  | Popularidad | 0.0012 | 0.9997 | 8.79 | 0.6694 | 0.0000 |
| Vecindad | Item-kNN | 0.0142 | 0.9975 | 9.48 | 0.6306 | 0.0182 |
|  | User-kNN | 0.0048 | 0.9990 | 8.83 | 0.6422 | 0.0124 |
| Factorización | BaselineOnly | 0.0008 | 0.9998 | 11.84 | 0.6364 | 0.0058 |
|  | PMF | 0.0038 | 0.9996 | 18.33 | 0.7511 | 0.0001 |
|  | NMF | 0.0019 | 0.9997 | 18.75 | 0.7026 | 0.0000 |
|  | SVD | 0.0035 | 0.9995 | 13.00 | 0.6682 | 0.0057 |
| *Ranking* implícito | ALS | 0.0104 | 0.9971 | 9.59 | 0.6269 | 0.0170 |
|  | BPR-MF | 0.0327 | 0.9867 | 11.56 | 0.6260 | 0.0241 |
|  | EASE | 0.0117 | 0.9976 | 9.38 | 0.6434 | 0.0172 |
| Neuronales con identificadores | Neural CF (regresión) | 0.0008 | 0.9998 | 11.08 | 0.6351 | 0.0056 |
|  | Neural CF (*ranking*) | 0.0085 | 0.9985 | 9.01 | 0.6568 | 0.0109 |
| Contenido | *Content-based* | 0.0256 | 0.9939 | 17.33 | 0.3310 | 0.0017 |
| Modelo propuesto | Two-Tower (regresión) | 0.0519 | 0.9805 | 14.65 | 0.6312 | 0.0077 |
|  | Two-Tower (*ranking*) | 0.0444 | 0.9819 | 11.77 | 0.6266 | 0.0226 |
|  | Híbrido conmutado | 0.0147 | 0.9965 | 9.97 | 0.6289 | 0.0210 |

::tabla Tabla 4.15. ALS, el Two-Tower y el híbrido conmutado en la ventana temporal independiente, con entrenamiento hasta 2023 y evaluación sobre 2024 (negativos muestreados, promedio de tres semillas). En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| ALS | 0.4647 | 0.4091 | 0.0060 | **0.3531** |
| Two-Tower | 0.4904 | 0.4528 | **0.2427** | 0.3181 |
| Híbrido conmutado | **0.4952** | **0.4536** | 0.1980 | 0.3291 |

::tabla Tabla 4.16. Costo computacional de cada modelo: tiempo de entrenamiento sobre el conjunto de entrenamiento completo, tiempo de inferencia por lector sobre el catálogo completo y cantidad de parámetros. Parámetros externos: *embeddings* precalculados de los resúmenes y codificación del género, que el modelo no aprende. Elaboración propia.
| Familia | Modelo | Entrenamiento (s) | Inferencia por lector (ms) | Parámetros aprendidos | Parámetros externos |
|---|---|---|---|---|---|
| Sin personalización | Aleatorio | 0,0 | 2,6 | 0 | — |
|  | Popularidad | 0,1 | 27,2 | 92.098 | — |
| Vecindad | Item-kNN | 24,3 | 97,6 | 42.810.665 | — |
|  | User-kNN | 2,4 | 10,7 | 3.072.014 | — |
| Factorización | BaselineOnly | 1,2 | 24,4 | 56.719 | — |
|  | PMF | 7,6 | 26,3 | 1.191.099 | — |
|  | NMF | 24,7 | 26,8 | 1.758.289 | — |
|  | SVD | 2,3 | 25,9 | 1.191.099 | — |
| *Ranking* implícito | ALS | 0,6 | 73,5 | 567.190 | — |
|  | BPR-MF | 1,6 | 15,0 | 3.686.735 | — |
|  | EASE | 206,6 | 150,8 | 2.120.510.401 | — |
| Neuronales con identificadores | Neural CF (regresión) | 21,8 | 97,7 | 2.729.313 | — |
|  | Neural CF (*ranking*) | 25,7 | 96,0 | 2.729.313 | — |
| Contenido | *Content-based* | 1,3 | 49,3 | 914.580 | 37.588.224 |
| Modelo propuesto | Two-Tower (regresión) | 43,2 | 30,0 | 12.802.304 | 38.518.141 |
|  | Two-Tower (*ranking*) | 288,5 | 33,2 | 12.802.304 | 38.518.141 |
|  | Híbrido conmutado | 286,9 | 156,1 | 14.560.593 | 38.518.141 |
