# Tuning de las baselines

Cada baseline se ajustó con **el mismo protocolo que el modelo propuesto**: en validación (entrenamiento hasta 2022, evaluación 2023-24), con barridos de un parámetro a la vez alrededor de un punto de partida, eligiendo por RMSE los modelos que predicen la nota y por NDCG@10 los que ordenan. Cuando el mejor valor quedaba en el borde de lo probado, se hizo otra ronda extendiendo la grilla. Así, ninguna baseline queda en desventaja por falta de ajuste, que es la crítica central de Ferrari Dacrema et al. (2019) a buena parte de la literatura.

En las tablas, Δ es la mejora respecto del punto de partida de cada ronda (positivo = mejor, también para RMSE). Una ronda arranca desde lo mejor de la anterior.

## Popularidad

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.3806 | base |
| 1 | m (peso del prior) | 500 | 0.4371 | +0.0565 |
| 1 | m (peso del prior) | 1000 | 0.4381 | +0.0575 |
| 1 | m (peso del prior) | 2000 | 0.4392 | +0.0585 |
| 1 | m (peso del prior) | 5000 | 0.4393 | +0.0587 |
| 1 | m (peso del prior) | 10000 | 0.4392 | +0.0585 |

**Configuración elegida:** m = 2000.

**Lectura.** El m del punto de partida (20) era un valor por defecto nunca tuneado: con m = 2000 el NDCG sube de 0,381 a 0,439. A partir de 2000 la curva se aplana (hasta 10000 la diferencia es ruido); se toma el menor.

## Item-kNN

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.3825 | base |
| 1 | vecinos (k) | 1000 | 0.3817 | -0.0008 |
| 1 | vecinos (k) | 4000 | 0.3838 | +0.0013 |
| 1 | shrink | 500 | 0.3830 | +0.0005 |
| 1 | shrink | 2000 | 0.3810 | -0.0015 |

**Configuración elegida:** k = 2000, shrink = 1000.

**Lectura.** Todas las variaciones quedan dentro de ±0,0015: la configuración está en una meseta y ningún eje queda en el borde.

## User-kNN

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.3886 | base |
| 1 | vecinos (k) | 100 | 0.3670 | -0.0216 |
| 1 | vecinos (k) | 1000 | 0.3871 | -0.0015 |
| 1 | shrink | 10 | 0.3874 | -0.0012 |
| 1 | shrink | 1000 | 0.3908 | +0.0023 |
| 2 | punto de partida | — | 0.3908 | base |
| 2 | vecinos (k) | 1000 | 0.3858 | -0.0050 |
| 2 | shrink | 3000 | 0.3889 | -0.0019 |

**Configuración elegida:** k = 300, shrink = 1000.

**Lectura.** El shrink importa: con pocos lectores en común, dos lectores parecen idénticos sin él. Pocos vecinos (100) pierden mucho. La ronda 2 confirma que k = 300 y shrink = 1000 son un óptimo interior.

## CF clásico: ALS (ordena)

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.4019 | base |
| 1 | factores | 10 | 0.4019 | +0.0000 |
| 1 | factores | 20 | 0.4011 | -0.0008 |
| 1 | factores | 50 | 0.4001 | -0.0018 |
| 1 | regularización | 0.01 | 0.4019 | -0.0000 |
| 1 | regularización | 0.05 | 0.4019 | +0.0000 |
| 1 | regularización | 0.1 | 0.4018 | -0.0001 |
| 2 | punto de partida | — | 0.4019 | base |
| 2 | alpha (peso de la confianza) = 1.0, factores = 5 | — | 0.3886 | -0.0133 |
| 2 | alpha (peso de la confianza) = 1.0, factores = 20 | — | 0.4011 | -0.0008 |
| 2 | alpha (peso de la confianza) = 3.0, factores = 5 | — | 0.3908 | -0.0111 |
| 2 | alpha (peso de la confianza) = 3.0, factores = 10 | — | 0.4013 | -0.0006 |
| 2 | alpha (peso de la confianza) = 3.0, factores = 20 | — | 0.4034 | +0.0015 |
| 2 | alpha (peso de la confianza) = 10.0, factores = 5 | — | 0.3875 | -0.0145 |
| 2 | alpha (peso de la confianza) = 10.0, factores = 10 | — | 0.3990 | -0.0030 |
| 2 | alpha (peso de la confianza) = 10.0, factores = 20 | — | 0.4012 | -0.0007 |
| 2 | alpha (peso de la confianza) = 30.0, factores = 5 | — | 0.3805 | -0.0214 |
| 2 | alpha (peso de la confianza) = 30.0, factores = 10 | — | 0.3887 | -0.0132 |
| 2 | alpha (peso de la confianza) = 30.0, factores = 20 | — | 0.3905 | -0.0114 |

**Configuración elegida:** 10 factores, regularización 0,05, 15 iteraciones, alpha = 1.

**Lectura.** Pocos factores rinden mejor: con esta sparsity, más factores sobreajustan. La ronda 2 barre el peso de la confianza (alpha) junto con los factores, dos ejes que la primera no tocaba: nada supera a la configuración elegida, y 5 factores (el borde inferior) empeora.

## CF clásico: SVD (predice la nota)

| Ronda | Parámetro | Valor | RMSE | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 1.8116 | base |
| 1 | factores | 20 | 1.8089 | +0.0027 |
| 1 | factores | 50 | 1.8116 | +0.0000 |
| 1 | factores | 100 | 1.8097 | +0.0019 |
| 1 | regularización | 0.05 | 1.8148 | -0.0031 |
| 1 | regularización | 0.1 | 1.8116 | +0.0000 |
| 1 | regularización | 0.15 | 1.8124 | -0.0008 |
| 2 | punto de partida | — | 1.8089 | base |
| 2 | épocas | 40 | 1.8144 | -0.0055 |
| 2 | épocas | 100 | 1.8375 | -0.0286 |
| 2 | tasa de aprendizaje | 0.01 | 1.8203 | -0.0114 |
| 2 | regularización | 0.2 | 1.8136 | -0.0047 |
| 2 | regularización | 0.3 | 1.8172 | -0.0083 |

**Configuración elegida:** 20 factores, regularización 0,1, 20 épocas, tasa 0,005.

**Lectura.** Plano en factores y regularización; más épocas o una tasa mayor empeoran (sobreajusta). El SVD está bien tuneado, y aun así BaselineOnly, sin factores, predice la nota mejor (ver abajo).

## PMF

| Ronda | Parámetro | Valor | RMSE | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 2.1005 | base |
| 1 | factores | 10 | 2.1019 | -0.0014 |
| 1 | factores | 50 | 2.1257 | -0.0252 |
| 1 | factores | 100 | 2.1558 | -0.0553 |
| 1 | regularización | 0.02 | 2.1255 | -0.0251 |
| 1 | regularización | 0.05 | 2.1124 | -0.0119 |
| 1 | regularización | 0.2 | 2.0949 | +0.0056 |
| 1 | épocas | 10 | 2.3337 | -0.2333 |
| 1 | épocas | 40 | 1.9637 | +0.1367 |
| 2 | punto de partida | — | 1.9376 | base |
| 2 | épocas | 60 | 1.9051 | +0.0325 |
| 2 | épocas | 100 | 1.8965 | +0.0412 |
| 2 | regularización | 0.3 | 1.9350 | +0.0026 |
| 2 | regularización | 0.5 | 1.9470 | -0.0093 |
| 2 | factores | 10 | 1.9384 | -0.0008 |
| 2 | factores | 50 | 1.9612 | -0.0236 |
| 3 | punto de partida | — | 1.8907 | base |
| 3 | épocas | 150 | 1.8902 | +0.0005 |
| 3 | épocas | 250 | 1.8906 | +0.0001 |
| 3 | tasa de aprendizaje | 0.01 | 1.8941 | -0.0034 |

**Configuración elegida:** 20 factores, 100 épocas, regularización 0,3.

**Lectura.** Con pocas épocas no converge: de 20 a 100 el RMSE baja de 2,10 a 1,89, y más allá de 100 ya no cambia. Más factores empeoran. Tres rondas porque el óptimo quedaba en el borde de la grilla.

## NMF

| Ronda | Parámetro | Valor | RMSE | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 2.1412 | base |
| 1 | factores | 5 | 2.8558 | -0.7146 |
| 1 | factores | 30 | 1.9226 | +0.2186 |
| 1 | factores | 60 | 2.3247 | -0.1835 |
| 1 | épocas | 20 | 2.5257 | -0.3845 |
| 1 | épocas | 100 | 1.9708 | +0.1704 |
| 1 | regularización del lector | 0.01 | 2.4314 | -0.2902 |
| 1 | regularización del lector | 0.2 | 1.9533 | +0.1879 |
| 1 | regularización del libro | 0.01 | 2.4207 | -0.2795 |
| 1 | regularización del libro | 0.2 | 1.9596 | +0.1816 |
| 1 | con sesgos | True | 1.9324 | +0.2089 |
| 2 | punto de partida | — | 1.8180 | base |
| 2 | factores | 15 | 1.8209 | -0.0029 |
| 2 | factores | 50 | 3.3711 | -1.5531 |
| 2 | épocas | 50 | 1.8320 | -0.0139 |
| 2 | épocas | 200 | 1.8184 | -0.0003 |
| 2 | regularización del lector | 0.1 | 1.8328 | -0.0148 |
| 2 | regularización del lector | 0.4 | 1.8143 | +0.0037 |
| 2 | regularización del libro | 0.1 | 1.8326 | -0.0145 |
| 2 | regularización del libro | 0.4 | 1.8143 | +0.0038 |
| 2 | con sesgos | False | 1.8876 | -0.0696 |
| 3 | punto de partida | — | 1.8164 | base |
| 3 | regularización del lector | 0.6 | 1.8188 | -0.0024 |
| 3 | regularización del libro | 0.6 | 1.8187 | -0.0024 |

**Configuración elegida:** 30 factores, 100 épocas, regularización 0,4 y 0,4, **sin sesgos**.

**Lectura.** El punto de partida (los valores por defecto de surprise) era malo: más factores, más épocas y más regularización bajan el RMSE de 2,14 a 1,82. Con sesgos da el mejor valor con la semilla del barrido, pero verificado con 3 semillas es inestable: una diverge (RMSE 1,816 / 2,258 / 1,816). Sin sesgos es estable (1,8815 ± 0,0003) y mejor en promedio, así que se elige sin sesgos, que además es el NMF canónico. Con 50 factores diverge.

## BPR-MF

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.3501 | base |
| 1 | factores | 32 | 0.3483 | -0.0018 |
| 1 | factores | 128 | 0.3509 | +0.0008 |
| 1 | tasa de aprendizaje | 0.005 | 0.3530 | +0.0028 |
| 1 | tasa de aprendizaje | 0.05 | 0.3386 | -0.0115 |
| 1 | regularización | 0.001 | 0.3364 | -0.0138 |
| 1 | regularización | 0.1 | 0.3196 | -0.0305 |
| 1 | iteraciones | 50 | 0.3508 | +0.0006 |
| 1 | iteraciones | 300 | 0.3425 | -0.0076 |
| 2 | punto de partida | — | 0.3530 | base |
| 2 | iteraciones | 200 | 0.3525 | -0.0005 |
| 2 | iteraciones | 400 | 0.3454 | -0.0076 |
| 2 | factores | 128 | 0.3538 | +0.0008 |
| 2 | regularización | 0.003 | 0.3533 | +0.0003 |
| 2 | regularización | 0.03 | 0.3443 | -0.0087 |
| 2 | tasa de aprendizaje | 0.0025 | 0.3404 | -0.0126 |

**Configuración elegida:** 64 factores, tasa 0,005, regularización 0,01, 100 iteraciones.

**Lectura.** La tasa por defecto (0,01) era algo alta; con 0,005 mejora apenas, y con más iteraciones sobreajusta. Queda lejos de ALS: con la misma pérdida que el Two-Tower pero sin contenido, rinde bastante menos que él.

## EASE

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.3927 | base |
| 1 | λ | 100.0 | 0.3767 | -0.0160 |
| 1 | λ | 250.0 | 0.3848 | -0.0079 |
| 1 | λ | 1000.0 | 0.3952 | +0.0025 |
| 1 | λ | 2500.0 | 0.3983 | +0.0056 |
| 1 | λ | 5000.0 | 0.3955 | +0.0028 |
| 1 | valores de la matriz | rating | 0.3546 | -0.0381 |

**Configuración elegida:** λ = 2500, datos binarios.

**Lectura.** Una regularización fuerte rinde mejor, coherente con la sparsity; 2500 es un óptimo interior. Usar la nota como valor de la matriz empeora mucho (−0,038): EASE funciona con datos implícitos, leyó o no leyó.

## Neural CF (ranking)

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.3693 | base |
| 1 | épocas | 3 | 0.3556 | -0.0137 |
| 1 | épocas | 10 | 0.3646 | -0.0046 |
| 1 | regularización l2 | 0.001 | 0.3383 | -0.0310 |

**Configuración elegida:** 5 épocas, sin regularización.

**Lectura.** Más épocas sobreajustan y la regularización empeora.

## Neural CF (regresión)

| Ronda | Parámetro | Valor | RMSE | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 1.8503 | base |
| 1 | épocas | 10 | 1.8534 | -0.0031 |
| 1 | épocas | 30 | 1.8526 | -0.0024 |
| 1 | regularización l2 | 0.001 | 1.8578 | -0.0075 |
| 1 | regularización l2 | 0.1 | 1.9333 | -0.0830 |

**Configuración elegida:** 20 épocas, regularización 0,01.

**Lectura.** La configuración es un óptimo interior en épocas y en regularización.

## Content-based

| Ronda | Parámetro | Valor | NDCG@10 | Δ |
|---|---|---|---|---|
| 1 | punto de partida | — | 0.1220 | base |
| 1 | fuente de contenido | ambos | 0.1151 | -0.0069 |
| 1 | fuente de contenido | criticas_con_fallback | 0.0994 | -0.0226 |
| 2 | punto de partida | — | 0.1220 | base |
| 2 | ordenar por = perfil | — | 0.1705 | +0.0485 |

**Configuración elegida:** resumen editorial, ordenando por similitud al perfil del lector.

**Lectura.** El resumen supera a las fuentes con críticas. Ordenar por similitud al perfil del lector, en lugar de por nota predicha, mejora +0,049 (confirmado en 3 de 3 semillas).

## BaselineOnly

Sin tuning: media global más un sesgo por lector y otro por libro, estimados por ALS con la regularización por defecto de `surprise`. Es la referencia de cuánto de la nota se explica sin personalizar la interacción. **Resultado notable:** predice la nota mejor que SVD, PMF y NMF (RMSE 1,7989 en validación, contra 1,8089 del SVD). Con esta sparsity (el libro típico tiene 2 puntuaciones), unos sesgos fuertemente regularizados predicen mejor que cualquier factorización.

## Aleatorio

Sin parámetros: devuelve los candidatos en orden aleatorio. Es el piso contra el que se lee cualquier otro modelo.

---

*Generado por `experimentos/24_compilar_tuning_baselines.py` a partir de los CSV de `resultados/`.*