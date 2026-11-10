# Tablas del Capítulo 4 (secciones 4.4 a 4.11)

Generado por experimentos/32_tablas_capitulo_4.py. No editar a mano.

::tabla Tabla 4.5. Acierto (*hit*@10) de ALS, el Two-Tower y el híbrido conmutado según la cantidad de interacciones del libro en el entrenamiento, en test (negativos muestreados, promedio de tres semillas), junto con la proporción de las interacciones de test y el año de edición mediano de cada segmento. En negrita, el mejor valor de cada fila. Elaboración propia.
| Interacciones del libro en entrenamiento | Proporción de las interacciones de test | Año de edición (mediana) | ALS | Two-Tower | Híbrido conmutado |
|---|---|---|---|---|---|
| 0 | 23,8% | 2025 | 0.0015 | 0.1756 | **0.1765** |
| 1 | 6,8% | 2018 | 0.0039 | **0.0135** | 0.0052 |
| 2 | 4,7% | 2017 | 0.0080 | **0.0333** | 0.0124 |
| 3 a 5 | 9,3% | 2018 | 0.0241 | **0.0536** | 0.0299 |
| 6 a 20 | 18,0% | 2017 | 0.1403 | **0.1501** | 0.1317 |
| 21 a 100 | 21,4% | 2017 | **0.4308** | 0.3477 | 0.3733 |
| Más de 100 | 16,1% | 2011 | **0.6767** | 0.6031 | 0.6378 |

::tabla Tabla 4.6. NDCG@10 según la cantidad de interacciones del lector en el entrenamiento, en test (negativos muestreados, semilla 42). En negrita, el mejor valor de cada fila. Elaboración propia.
| Interacciones del lector en entrenamiento | Lectores | Popularidad | ALS | Two-Tower | Híbrido conmutado |
|---|---|---|---|---|---|
| 0 | 14 | **0.6899** | 0.1602 | 0.1602 | 0.1602 |
| 1 a 5 | 60 | 0.3778 | 0.4698 | 0.5413 | **0.5706** |
| 6 a 20 | 103 | 0.4241 | 0.5578 | 0.6077 | **0.6172** |
| 21 a 100 | 304 | 0.4424 | 0.5844 | 0.6121 | **0.6321** |
| Más de 100 | 397 | 0.4755 | 0.6088 | 0.6566 | **0.6731** |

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
| Referencia | Configuración final | 0.4290 | — | — | 0.1538 | 0.2144 |
| Composición de la torre | Solo identificador (sin contenido ni atributos) | 0.3772 | −0.0518 | 3 de 3 | 0.0114 | 0.2296 |
|  | Solo resumen y género (sin identificador, autor ni editorial) | 0.3138 | −0.1152 | 3 de 3 | 0.1142 | 0.1687 |
| Contenido y atributos | Sin resumen | 0.4267 | −0.0023 | 0 de 3 | 0.1564 | 0.2130 |
|  | Sin género | 0.4287 | −0.0003 | 0 de 3 | 0.1509 | 0.2151 |
|  | Sin autor | 0.4190 | −0.0100 | 3 de 3 | 0.1179 | 0.2202 |
|  | Sin editorial | 0.4245 | −0.0045 | 2 de 3 | 0.1503 | 0.2139 |
|  | Sin autor ni editorial | 0.4077 | −0.0213 | 3 de 3 | 0.0974 | 0.2219 |
| Entrenamiento | Sin *dropout* de *cold-start* | 0.4239 | −0.0051 | 3 de 3 | 0.1336 | 0.2185 |

::tabla Tabla 4.10. Acierto (*hit*@10) del Two-Tower con y sin el atributo de autor, según el historial del libro y el autor aparezca o no en el entrenamiento (validación, promedio de tres semillas). Elaboración propia.
| Libros | Proporción de las interacciones de validación | Configuración final | Sin autor | Diferencia |
|---|---|---|---|---|
| Sin historial, autor conocido | 15,1% | 0.2117 | 0.1273 | −0.0844 |
| Sin historial, autor desconocido | 8,6% | 0.0516 | 0.1013 | +0.0497 |
| Con historial | 76,3% | 0.2144 | 0.2202 | +0.0058 |

::tabla Tabla 4.11. ALS, el Two-Tower y sus dos combinaciones en test (negativos muestreados, promedio de cinco semillas). La fusión de percentiles promedia los percentiles de ambos modelos en todos los libros, mientras que el híbrido conmutado asigna cada libro a uno de ellos según su historial. Ambas combinaciones se construyen con los mismos modelos de las dos primeras filas. En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| ALS | 0.5756 | 0.4496 | 0.0017 | 0.3005 |
| Two-Tower | 0.6249 | 0.5121 | 0.1764 | 0.2710 |
| Fusión de percentiles | 0.5908 | 0.4661 | 0.0017 | **0.3076** |
| Conmutación pura | 0.6149 | 0.4973 | 0.1374 | 0.2779 |
| Híbrido conmutado | **0.6389** | **0.5204** | **0.1785** | 0.2757 |

::tabla Tabla 4.12. NDCG@10 y Recall@10 en catálogo completo (semilla 42), junto con el NDCG@10 con negativos muestreados (Tabla 4.1). Entre paréntesis, el puesto del modelo en la columna. En negrita, el mejor valor de cada columna. Elaboración propia.
| Familia | Modelo | NDCG@10, catálogo completo | Recall@10, catálogo completo | NDCG@10, negativos muestreados |
|---|---|---|---|---|
| Sin personalización | Aleatorio | 0.0002 (15) | 0.0000 (15) | 0.1184 (16) |
|  | Popularidad | 0.0197 (9) | 0.0162 (9) | 0.4581 (10) |
| Vecindad | Item-kNN | 0.0260 (6) | 0.0196 (6) | 0.5533 (5) |
|  | User-kNN | 0.0244 (8) | 0.0181 (7) | 0.5504 (6) |
| Factorización | BaselineOnly | 0.0090 (13) | 0.0072 (12) | 0.3958 (12) |
|  | PMF | 0.0001 (16) | 0.0000 (16) | 0.1285 (15) |
|  | NMF | 0.0000 (17) | 0.0000 (17) | 0.0975 (17) |
|  | SVD | 0.0062 (14) | 0.0046 (14) | 0.3695 (13) |
| *Ranking* implícito | ALS | 0.0260 (7) | 0.0203 (5) | 0.5756 (3) |
|  | BPR-MF | 0.0306 (3) | 0.0252 (2) | 0.4978 (8) |
|  | EASE | 0.0290 (4) | 0.0218 (4) | 0.5752 (4) |
| Neuronales con identificadores | Neural CF (regresión) | 0.0093 (12) | 0.0071 (13) | 0.4100 (11) |
|  | Neural CF (*ranking*) | 0.0187 (10) | 0.0123 (10) | 0.5203 (7) |
| Contenido | *Content-based* | 0.0314 (2) | 0.0221 (3) | 0.4841 (9) |
| Modelo propuesto | Two-Tower (regresión) | 0.0121 (11) | 0.0081 (11) | 0.2930 (14) |
|  | Two-Tower (*ranking*) | 0.0265 (5) | 0.0172 (8) | 0.6249 (2) |
|  | Híbrido conmutado | **0.0393** (1) | **0.0269** (1) | **0.6389** (1) |

::tabla Tabla 4.13. El híbrido conmutado, el *content-based*, BPR-MF y EASE, los cuatro modelos con mayor NDCG@10 en catálogo completo, junto con ALS y el Two-Tower (semilla 42): métricas de *ranking*, acierto en libros sin y con historial y proporción de libros sin historial en las listas recomendadas. Los modelos se entrenan nuevamente para esta comparación, por lo que sus valores pueden diferir de los de la Tabla 4.12, en particular en BPR-MF (sección 3.10). En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido | Libros sin historial en las listas |
|---|---|---|---|---|---|
| ALS | 0.0260 | 0.0203 | 0.0000 | 0.0145 | 0,0% |
| BPR-MF | 0.0304 | 0.0250 | 0.0000 | **0.0175** | 0,0% |
| EASE | 0.0290 | 0.0218 | 0.0000 | 0.0153 | 0,0% |
| Content-based | 0.0314 | 0.0221 | 0.0162 | 0.0117 | 5,5% |
| Two-Tower | 0.0265 | 0.0172 | 0.0144 | 0.0119 | 4,2% |
| Híbrido conmutado | **0.0393** | **0.0269** | **0.0287** | 0.0142 | 10,9% |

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
| Contenido | *Content-based* | 0.0659 | 0.9684 | 14.92 | 0.5413 | 0.0259 |
| Modelo propuesto | Two-Tower (regresión) | 0.0483 | 0.9830 | 14.45 | 0.6336 | 0.0085 |
|  | Two-Tower (*ranking*) | 0.0415 | 0.9838 | 11.67 | 0.6234 | 0.0243 |
|  | Híbrido conmutado | 0.0217 | 0.9933 | 11.10 | 0.6254 | 0.0328 |

::tabla Tabla 4.15. ALS, el Two-Tower y el híbrido conmutado en la ventana temporal independiente, con entrenamiento hasta 2023 y evaluación sobre 2024 (negativos muestreados, promedio de tres semillas). En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| ALS | 0.4647 | 0.4091 | 0.0060 | **0.3531** |
| Two-Tower | 0.4964 | 0.4543 | 0.2427 | 0.3207 |
| Híbrido conmutado | **0.5080** | **0.4614** | **0.2454** | 0.3252 |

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
| Contenido | *Content-based* | 9,5 | 76,9 | 1.396.102 | 37.588.224 |
| Modelo propuesto | Two-Tower (regresión) | 40,1 | 29,0 | 12.802.304 | 38.518.141 |
|  | Two-Tower (*ranking*) | 291,0 | 33,5 | 12.802.304 | 38.518.141 |
|  | Híbrido conmutado | 288,6 | 156,8 | 13.369.494 | 38.518.141 |
