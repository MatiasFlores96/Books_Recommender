# Tablas de los Anexos A y B

Generado por experimentos/34_tablas_anexos.py. No editar a mano.

::tabla Tabla A.1. Configuración final de cada modelo. Elaboración propia.
| Modelo | Configuración final |
|---|---|
| Aleatorio | Sin hiperparámetros |
| Popularidad | Peso del prior m = 2.000 |
| Item-kNN | Similitud coseno con contracción (*shrink*) de 1.000; 2.000 vecinos |
| User-kNN | Similitud coseno con contracción (*shrink*) de 1.000; 300 vecinos |
| BaselineOnly | Sesgos estimados por mínimos cuadrados alternados, con los valores por defecto de surprise: diez iteraciones y regularización de 15 para el lector y de 10 para el libro |
| PMF | 20 factores; regularización 0,3; 100 épocas; tasa de aprendizaje 0,005; sin sesgos |
| NMF | 30 factores; regularización de 0,4 para el lector y para el libro; 100 épocas; sin sesgos |
| SVD | 20 factores; regularización 0,1; 20 épocas; tasa de aprendizaje 0,005 |
| ALS | 10 factores; regularización 0,05; 15 iteraciones; peso de la confianza α = 1 |
| BPR-MF | 64 factores; tasa de aprendizaje 0,005; regularización 0,01; 100 iteraciones |
| EASE | λ = 2.500; matriz binaria de interacciones |
| Neural CF (regresión) | *Embeddings* de 16 dimensiones para la factorización y de 32 para la red, con capas ocultas de 64, 32 y 16 unidades; error cuadrático medio; Adam con tasa de aprendizaje 0,001; lotes de 8.192; 20 épocas; regularización L2 0,01 |
| Neural CF (*ranking*) | Misma arquitectura; entropía cruzada binaria con 4 negativos por positivo; 5 épocas; sin regularización |
| *Content-based* | Resumen codificado con paraphrase-multilingual-mpnet-base-v2, junto con la codificación *one-hot* del autor, la editorial y el género, con pesos de 100, 1 y 1 respecto del resumen; perfil del lector como suma de los vectores de sus libros, ponderados por la puntuación; orden por similitud con el perfil |
| Two-Tower (regresión) | Misma arquitectura que el Two-Tower (*ranking*); error cuadrático medio, sin negativos; 10 épocas; sin regularización |
| Two-Tower (*ranking*) | Espacio común de 128 dimensiones; resumen y género procesados por una red densa de 128, 64 y 64 unidades; autor y editorial de 32 dimensiones; identificador de 64 dimensiones; *dropout* de *cold-start* 0,3; pérdida BPR con 8 negativos por positivo, con cada lectura ponderada por el cuadrado de su puntuación; Adam con tasa de aprendizaje 0,001; lotes de 8.192; 10 épocas; regularización L2 10⁻⁵ |
| Híbrido conmutado | Two-Tower en los libros sin interacciones y, en el resto, promedio de los percentiles de ALS y del Two-Tower con igual peso, ambos con sus configuraciones finales |

::tabla Tabla A.2. Ajuste de los modelos de referencia que se seleccionan por NDCG@10 (validación, semilla 42). Δ: variación de NDCG@10 respecto del punto de partida de la ronda. En negrita, los valores que forman parte de la configuración final. Elaboración propia.
| Modelo | Hiperparámetro | Valor | NDCG@10 | Δ NDCG@10 |
|---|---|---|---|---|
| Popularidad | Punto de partida | m = 20 | 0.3806 | — |
|  | Peso del prior m | 500 | 0.4371 | +0.0565 |
|  | Peso del prior m | 1.000 | 0.4381 | +0.0575 |
|  | Peso del prior m | **2.000** | 0.4392 | +0.0585 |
|  | Peso del prior m | 5.000 | 0.4393 | +0.0587 |
|  | Peso del prior m | 10.000 | 0.4392 | +0.0585 |
| Item-kNN | Punto de partida | k = 2.000; *shrink* = 1.000 | 0.3825 | — |
|  | Vecinos k | 1.000 | 0.3817 | −0.0008 |
|  | Vecinos k | 4.000 | 0.3838 | +0.0013 |
|  | Contracción (*shrink*) | 500 | 0.3830 | +0.0005 |
|  | Contracción (*shrink*) | 2.000 | 0.3810 | −0.0015 |
| User-kNN | Punto de partida (ronda 1) | k = 300; *shrink* = 100 | 0.3886 | — |
|  | Vecinos k | 100 | 0.3670 | −0.0216 |
|  | Vecinos k | 1.000 | 0.3871 | −0.0015 |
|  | Contracción (*shrink*) | 10 | 0.3874 | −0.0012 |
|  | Contracción (*shrink*) | **1.000** | 0.3908 | +0.0023 |
|  | Punto de partida (ronda 2) | k = 300; *shrink* = 1.000 | 0.3908 | — |
|  | Vecinos k | 1.000 | 0.3858 | −0.0050 |
|  | Contracción (*shrink*) | 3.000 | 0.3889 | −0.0019 |
| ALS | Punto de partida (ronda 1) | 10 factores; regularización 0,05; α = 1 | 0.4019 | — |
|  | Factores | 20 | 0.4011 | −0.0008 |
|  | Factores | 50 | 0.4001 | −0.0018 |
|  | Regularización | 0,01 | 0.4019 | 0.0000 |
|  | Regularización | 0,1 | 0.4018 | −0.0001 |
|  | Punto de partida (ronda 2) | 10 factores; regularización 0,05; α = 1 | 0.4019 | — |
|  | Peso de la confianza α y factores | α = 1; 5 factores | 0.3886 | −0.0133 |
|  | Peso de la confianza α y factores | α = 1; 20 factores | 0.4011 | −0.0008 |
|  | Peso de la confianza α y factores | α = 3; 5 factores | 0.3908 | −0.0111 |
|  | Peso de la confianza α y factores | α = 3; 10 factores | 0.4013 | −0.0006 |
|  | Peso de la confianza α y factores | α = 3; 20 factores | 0.4034 | +0.0015 |
|  | Peso de la confianza α y factores | α = 10; 5 factores | 0.3875 | −0.0145 |
|  | Peso de la confianza α y factores | α = 10; 10 factores | 0.3990 | −0.0030 |
|  | Peso de la confianza α y factores | α = 10; 20 factores | 0.4012 | −0.0007 |
|  | Peso de la confianza α y factores | α = 30; 5 factores | 0.3805 | −0.0214 |
|  | Peso de la confianza α y factores | α = 30; 10 factores | 0.3887 | −0.0132 |
|  | Peso de la confianza α y factores | α = 30; 20 factores | 0.3905 | −0.0114 |
| BPR-MF | Punto de partida (ronda 1) | 64 factores; tasa 0,01; regularización 0,01; 100 iteraciones | 0.3501 | — |
|  | Factores | 32 | 0.3483 | −0.0018 |
|  | Factores | 128 | 0.3509 | +0.0008 |
|  | Tasa de aprendizaje | **0,005** | 0.3530 | +0.0028 |
|  | Tasa de aprendizaje | 0,05 | 0.3386 | −0.0115 |
|  | Regularización | 0,001 | 0.3364 | −0.0138 |
|  | Regularización | 0,1 | 0.3196 | −0.0305 |
|  | Iteraciones | 50 | 0.3508 | +0.0006 |
|  | Iteraciones | 300 | 0.3425 | −0.0076 |
|  | Punto de partida (ronda 2) | 64 factores; tasa 0,005; regularización 0,01; 100 iteraciones | 0.3530 | — |
|  | Iteraciones | 200 | 0.3525 | −0.0005 |
|  | Iteraciones | 400 | 0.3454 | −0.0076 |
|  | Factores | 128 | 0.3538 | +0.0008 |
|  | Regularización | 0,003 | 0.3533 | +0.0003 |
|  | Regularización | 0,03 | 0.3443 | −0.0087 |
|  | Tasa de aprendizaje | 0,0025 | 0.3404 | −0.0126 |
| EASE | Punto de partida | λ = 500; matriz binaria | 0.3927 | — |
|  | λ | 100 | 0.3767 | −0.0160 |
|  | λ | 250 | 0.3848 | −0.0079 |
|  | λ | 1.000 | 0.3952 | +0.0025 |
|  | λ | **2.500** | 0.3983 | +0.0056 |
|  | λ | 5.000 | 0.3955 | +0.0028 |
|  | Valores de la matriz | Puntuaciones | 0.3546 | −0.0381 |
| Neural CF (*ranking*) | Punto de partida | 5 épocas; sin regularización | 0.3693 | — |
|  | Épocas | 3 | 0.3556 | −0.0137 |
|  | Épocas | 10 | 0.3646 | −0.0046 |
|  | Regularización L2 | 0,001 | 0.3383 | −0.0310 |
| *Content-based* | Punto de partida (ronda 1) | Resumen; orden por puntuación predicha | 0.1220 | — |
|  | Fuente de contenido | Resumen y críticas | 0.1151 | −0.0069 |
|  | Fuente de contenido | Críticas con respaldo en el resumen | 0.0994 | −0.0226 |
|  | Punto de partida (ronda 2) | Resumen; orden por puntuación predicha | 0.1220 | — |
|  | Criterio de orden | **Similitud al perfil** | 0.1705 | +0.0485 |

::tabla Tabla A.3. Ajuste de los modelos de referencia que se seleccionan por RMSE (validación, semilla 42). Δ: variación del RMSE respecto del punto de partida de la ronda, en la que un valor negativo indica una mejora. En negrita, los valores que forman parte de la configuración final. Elaboración propia.
| Modelo | Hiperparámetro | Valor | RMSE | Δ RMSE |
|---|---|---|---|---|
| PMF | Punto de partida (ronda 1) | 20 factores; regularización 0,1; 20 épocas | 2.1005 | — |
|  | Factores | 10 | 2.1019 | +0.0014 |
|  | Factores | 50 | 2.1257 | +0.0252 |
|  | Factores | 100 | 2.1558 | +0.0553 |
|  | Regularización | 0,02 | 2.1255 | +0.0251 |
|  | Regularización | 0,05 | 2.1124 | +0.0119 |
|  | Regularización | 0,2 | 2.0949 | −0.0056 |
|  | Épocas | 10 | 2.3337 | +0.2333 |
|  | Épocas | 40 | 1.9637 | −0.1367 |
|  | Punto de partida (ronda 2) | 20 factores; regularización 0,2; 40 épocas | 1.9376 | — |
|  | Épocas | 60 | 1.9051 | −0.0325 |
|  | Épocas | **100** | 1.8965 | −0.0412 |
|  | Regularización | **0,3** | 1.9350 | −0.0026 |
|  | Regularización | 0,5 | 1.9470 | +0.0093 |
|  | Factores | 10 | 1.9384 | +0.0008 |
|  | Factores | 50 | 1.9612 | +0.0236 |
|  | Punto de partida (ronda 3) | 20 factores; regularización 0,3; 100 épocas | 1.8907 | — |
|  | Épocas | 150 | 1.8902 | −0.0005 |
|  | Épocas | 250 | 1.8906 | −0.0001 |
|  | Tasa de aprendizaje | 0,01 | 1.8941 | +0.0034 |
| NMF | Punto de partida (ronda 1) | 15 factores; 50 épocas; regularización 0,06; sin sesgos | 2.1412 | — |
|  | Factores | 5 | 2.8558 | +0.7146 |
|  | Factores | **30** | 1.9226 | −0.2186 |
|  | Factores | 60 | 2.3247 | +0.1835 |
|  | Épocas | 20 | 2.5257 | +0.3845 |
|  | Épocas | **100** | 1.9708 | −0.1704 |
|  | Regularización del lector | 0,01 | 2.4314 | +0.2902 |
|  | Regularización del lector | 0,2 | 1.9533 | −0.1879 |
|  | Regularización del libro | 0,01 | 2.4207 | +0.2795 |
|  | Regularización del libro | 0,2 | 1.9596 | −0.1816 |
|  | Sesgos | Sí | 1.9324 | −0.2089 |
|  | Punto de partida (ronda 2) | 30 factores; 100 épocas; regularización 0,2; con sesgos | 1.8180 | — |
|  | Factores | 15 | 1.8209 | +0.0029 |
|  | Factores | 50 | 3.3711 | +1.5531 |
|  | Épocas | 50 | 1.8320 | +0.0139 |
|  | Épocas | 200 | 1.8184 | +0.0003 |
|  | Regularización del lector | 0,1 | 1.8328 | +0.0148 |
|  | Regularización del lector | **0,4** | 1.8143 | −0.0037 |
|  | Regularización del libro | 0,1 | 1.8326 | +0.0145 |
|  | Regularización del libro | **0,4** | 1.8143 | −0.0038 |
|  | Sesgos | **No** | 1.8876 | +0.0696 |
|  | Punto de partida (ronda 3) | 30 factores; 100 épocas; regularización 0,4; con sesgos | 1.8164 | — |
|  | Regularización del lector | 0,6 | 1.8188 | +0.0024 |
|  | Regularización del libro | 0,6 | 1.8187 | +0.0024 |
| SVD | Punto de partida (ronda 1) | 50 factores; regularización 0,1; 20 épocas; tasa 0,005 | 1.8116 | — |
|  | Factores | **20** | 1.8089 | −0.0027 |
|  | Factores | 100 | 1.8097 | −0.0019 |
|  | Regularización | 0,05 | 1.8148 | +0.0031 |
|  | Regularización | 0,15 | 1.8124 | +0.0008 |
|  | Punto de partida (ronda 2) | 20 factores; regularización 0,1; 20 épocas; tasa 0,005 | 1.8089 | — |
|  | Épocas | 40 | 1.8144 | +0.0055 |
|  | Épocas | 100 | 1.8375 | +0.0286 |
|  | Tasa de aprendizaje | 0,01 | 1.8203 | +0.0114 |
|  | Regularización | 0,2 | 1.8136 | +0.0047 |
|  | Regularización | 0,3 | 1.8172 | +0.0083 |
| Neural CF (regresión) | Punto de partida | 20 épocas; regularización 0,01 | 1.8503 | — |
|  | Épocas | 10 | 1.8534 | +0.0031 |
|  | Épocas | 30 | 1.8526 | +0.0024 |
|  | Regularización L2 | 0,001 | 1.8578 | +0.0075 |
|  | Regularización L2 | 0,1 | 1.9333 | +0.0830 |

::tabla Tabla B.1. Variantes de la composición de las torres del Two-Tower (validación, promedio de tres semillas). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración propia.
| Prueba | Variante | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| Referencia | Configuración vigente | 0.4190 | 0.1689 | 0.2063 |
| Torre del libro | Solo identificador (sin contenido ni atributos) | 0.3652 | 0.0114 | 0.2242 |
|  | Solo resumen y género (sin identificador, autor ni editorial) | 0.3104 | 0.1160 | 0.1672 |
| Torre del lector | Identificador + perfil de contenido de los libros leídos | 0.3922 | 0.1479 | 0.2010 |
|  | Identificador + perfil de las críticas escritas | 0.3900 | 0.1450 | 0.2003 |
| Perfil de autores | Configuración vigente | 0.4243 | 0.1565 | 0.2123 |
|  | Identificador + perfil de autores de los libros leídos | 0.4241 | 0.1538 | 0.2134 |
|  | Identificador + perfil de autores y editoriales de los libros leídos | 0.4226 | 0.1527 | 0.2138 |

::tabla Tabla B.2. Variantes del contenido textual del libro en el Two-Tower (validación). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración propia.
| Prueba | Variante | Semillas | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|---|
| Promedio de las críticas | Resumen (configuración vigente) | 1 | 0.4125 | — | — |
|  | Resumen + promedio de las críticas | 1 | 0.3991 | — | — |
| Críticas por polaridad | Resumen (configuración vigente) | 3 | 0.4149 | 0.1650 | 0.2058 |
|  | Críticas separadas por polaridad, en lugar del resumen | 3 | 0.3932 | 0.0114 | 0.2404 |
|  | Resumen + críticas separadas por polaridad | 3 | 0.4052 | 0.0708 | 0.2287 |
| Sentimiento de las críticas | Resumen (configuración vigente) | 3 | 0.4190 | 0.1689 | 0.2063 |
|  | Resumen + sentimiento de las críticas | 3 | 0.4135 | 0.0964 | 0.2247 |
| Longitud del resumen | Primeros 128 *tokens* (configuración vigente) | 3 | 0.4190 | 0.1689 | 0.2063 |
|  | Resumen completo, hasta 512 *tokens* | 3 | 0.4201 | 0.1674 | 0.2075 |

::tabla Tabla B.3. Variantes de los atributos categóricos del libro en el Two-Tower (validación). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración propia.
| Prueba | Variante | Semillas | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|---|
| Género y autor | Resumen, género y autor (configuración vigente) | 1 | 0.4125 | — | — |
|  | Sin género | 1 | 0.4090 | — | — |
|  | Sin autor | 1 | 0.3956 | — | — |
| Autor y editorial | Autor (configuración vigente) | 3 | 0.4149 | 0.1650 | 0.2058 |
|  | Sin atributos categóricos | 3 | 0.3998 | 0.1060 | 0.2166 |
|  | Editorial en lugar de autor | 3 | 0.4101 | 0.1292 | 0.2136 |
|  | Autor + editorial | 3 | 0.4188 | 0.1695 | 0.2057 |
| *Dropout* y dimensión de los atributos | Configuración vigente | 1 | 0.4203 | 0.1689 | — |
|  | *Dropout* de los atributos: 0,1 | 1 | 0.4215 | 0.1616 | — |
|  | *Dropout* de los atributos: 0,3 | 1 | 0.4188 | 0.1518 | — |
|  | *Dropout* de los atributos: 0,5 | 1 | 0.4177 | 0.1420 | — |
|  | Autor y editorial de 16 dimensiones (en lugar de 32) | 1 | 0.4187 | 0.1616 | — |
|  | Autor y editorial de 64 dimensiones (en lugar de 32) | 1 | 0.4259 | 0.1662 | — |
| Confirmación de las 64 dimensiones | Autor y editorial de 32 dimensiones (configuración vigente) | 3 | 0.4188 | — | — |
|  | Autor y editorial de 64 dimensiones | 3 | 0.4200 | — | — |

::tabla Tabla B.4. Variantes de los hiperparámetros de entrenamiento del Two-Tower (validación). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración propia.
| Prueba | Variante | Semillas | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|---|
| Negativos, dimensión, *dropout* y épocas | Configuración vigente | 1 | 0.4125 | — | — |
|  | 4 negativos por positivo (en lugar de 8) | 1 | 0.4072 | — | — |
|  | 16 negativos por positivo | 1 | 0.4141 | — | — |
|  | *Embeddings* de 64 dimensiones (en lugar de 128) | 1 | 0.4044 | — | — |
|  | *Dropout* de *cold-start* 0 (en lugar de 0,3) | 1 | 0.4093 | — | — |
|  | *Dropout* de *cold-start* 0,5 | 1 | 0.4143 | — | — |
|  | 10 épocas (en lugar de 5) | 1 | 0.4180 | — | — |
| Lote, tasa de aprendizaje y regularización | Configuración vigente | 1 | 0.4203 | 0.1689 | 0.2070 |
|  | Lotes de 2.048 (en lugar de 8.192) | 1 | 0.4193 | 0.1747 | — |
|  | Lotes de 4.096 | 1 | 0.4186 | 0.1724 | — |
|  | Lotes de 16.384 | 1 | 0.4170 | 0.1618 | — |
|  | Tasa con calentamiento y decaimiento | 1 | 0.4153 | 0.1512 | — |
|  | Minería de cuatro negativos difíciles | 1 | 0.4226 | 0.1724 | — |
|  | Regularización L2 10⁻⁵ (en lugar de 0) | 1 | 0.4259 | 0.1564 | 0.2124 |
|  | Regularización L2 10⁻⁴ | 1 | 0.4217 | 0.1284 | 0.2189 |
|  | Regularización L2 10⁻³ | 1 | 0.3675 | 0.1027 | 0.2016 |
|  | Tasa de aprendizaje 0,0003 (en lugar de 0,001) | 1 | 0.4071 | 0.1416 | 0.2097 |
|  | Tasa de aprendizaje 0,003 | 1 | 0.4180 | 0.1744 | 0.2029 |
|  | Tasa de aprendizaje 0,01 | 1 | 0.4122 | 0.1684 | 0.2027 |
| Confirmación de la regularización | Configuración vigente | 3 | 0.4190 | 0.1695 | 0.2059 |
|  | Regularización L2 10⁻⁵ | 3 | 0.4239 | 0.1564 | 0.2124 |
| Ponderación de cada interacción por su puntuación | Configuración vigente (sin ponderar) | 3 | 0.4243 | 0.1565 | 0.2123 |
|  | Peso proporcional a la puntuación | 3 | 0.4276 | 0.1553 | 0.2138 |
|  | Peso 1 con puntuación de 7 o más y 0,5 en el resto | 3 | 0.4270 | 0.1534 | 0.2142 |
|  | Peso proporcional al cuadrado de la puntuación | 3 | 0.4290 | 0.1538 | 0.2144 |
|  | Peso proporcional al cubo de la puntuación | 3 | 0.4301 | 0.1535 | 0.2148 |
|  | Peso proporcional a la cuarta potencia de la puntuación | 3 | 0.4309 | 0.1524 | 0.2150 |

::tabla Tabla B.5. Variantes del Two-Tower de regresión, que se selecciona por RMSE (validación). Cada grupo se compara con la configuración vigente al momento de la prueba. El RMSE de la variante de *ranking* no se incluye, ya que su salida no se encuentra en la escala de las puntuaciones. Elaboración propia.
| Prueba | Variante | Semillas | NDCG@10 | *Hit*@10 frío | RMSE |
|---|---|---|---|---|---|
| Objetivo y atributos | Regresión sin atributos categóricos (configuración vigente) | 3 | 0.2015 | 0.0461 | 1.8339 |
|  | Regresión con atributos categóricos | 3 | 0.2273 | 0.1096 | 1.8318 |
|  | *Ranking* con atributos categóricos | 3 | 0.4204 | 0.1689 | — |
| Épocas | 10 épocas (configuración vigente) | 1 | — | — | 1.8286 |
|  | 5 épocas | 1 | — | — | 1.9184 |
|  | 20 épocas | 1 | — | — | 1.8557 |
| Regularización | Sin regularización (configuración vigente) | 1 | 0.2248 | 0.1067 | 1.8266 |
|  | Regularización L2 10⁻⁴ | 1 | 0.2056 | 0.0468 | 1.8265 |
|  | Regularización L2 10⁻³ | 1 | 0.1221 | 0.0389 | 1.9683 |
|  | Regularización L2 10⁻² | 1 | 0.1307 | 0.0617 | 2.3428 |

::tabla Tabla B.6. Error de predicción de las variantes de *ranking* del Two-Tower y de Neural CF, sin calibrar y con su salida calibrada sobre el conjunto de entrenamiento (test, semilla 42). Elaboración propia.
| Modelo | Calibración | RMSE | MAE | NDCG@10 |
|---|---|---|---|---|
| Two-Tower (*ranking*) | Sin calibrar | 5.2797 | 4.6029 | 0.6197 |
|  | Afín | 2.3787 | 1.7705 | 0.6197 |
|  | Isotónica | 2.8715 | 2.1480 | 0.6197 |
| Neural CF (*ranking*) | Sin calibrar | 6.5031 | 5.5448 | 0.5194 |
|  | Afín | 2.3084 | 1.6510 | 0.5194 |
|  | Isotónica | 2.3090 | 1.6445 | 0.5194 |
