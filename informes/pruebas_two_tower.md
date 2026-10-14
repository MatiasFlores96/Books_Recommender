# Todas las pruebas del Two-Tower

Todo lo que se probó sobre el modelo propuesto, no solo la configuración ganadora. Cada prueba se midió en **validación** (entrenamiento hasta 2022, evaluación 2023-24), con el protocolo común, y se eligió por NDCG@10 (RMSE en la variante de regresión). El ruido entre corridas del mismo modelo es de ~0.003: una mejora menor que eso no se adopta, y una mayor se confirma con 3 semillas antes de adoptarla.

Las pruebas se hicieron en distintos momentos, cada una contra la configuración vigente en ese momento; por eso cada tabla muestra su propia base. Las conclusiones son relativas a esa base.

**Configuración final:** resumen editorial (embedding multilingüe) + género + autor + editorial en la torre del libro, con el ID apagado el 30 % del entrenamiento (`cs_drop`); solo el ID en la torre del lector; vectores de 128 dimensiones; pérdida BPR con 8 negativos por positivo; 10 épocas; l2 = 1e-5.

## 1. Arquitectura: qué ve la torre del libro

Experimento 07, 3 semillas. Base: la configuración vigente (resumen + género + autor + editorial).

| Torre del libro | NDCG@10 | Δ | Recall@10 | Hit frío | Hit cálido |
|---|---|---|---|---|---|
| **ID + contenido (la del modelo)** | 0.4190 | base | 0.3483 | 0.1689 | 0.2063 |
| solo ID (sin contenido) | 0.3652 | -0.0539 | 0.2881 | 0.0114 | 0.2242 |
| solo contenido (sin ID) | 0.3104 | -0.1086 | 0.2463 | 0.1160 | 0.1672 |

**Lectura.** Las dos mitades aportan cosas distintas: el ID da el mejor hit cálido (0,2242) pero es ciego en frío; el contenido resuelve el frío pero pierde precisión en cálido. Juntas superan a cada una por separado, y el hit frío de la combinación (0,1689) supera incluso al de la torre de solo contenido (0,1160): el ID, apagado a veces durante el entrenamiento (`cs_drop`), obliga al contenido a aprender una representación mejor. Es complementariedad, no superposición.

## 2. Contenido del libro: resumen y críticas (H4)

| Exp. | Variante | Semillas | NDCG@10 | Δ | Hit frío | Hit cálido | ¿Se adopta? |
|---|---|---|---|---|---|---|---|
| 03 | resumen (base) | 1 | 0.4125 | base | — | — | base |
| 03 | resumen + críticas (promedio de críticas por libro) | 1 | 0.3991 | -0.0135 | — | — | no |
| 05 | resumen (base) | 3 | 0.4149 | base | 0.1650 | 0.2058 | base |
| 05 | críticas separadas por polaridad (en lugar del resumen) | 3 | 0.3932 | -0.0217 | 0.0114 | 0.2404 | no |
| 05 | resumen + críticas por polaridad | 3 | 0.4052 | -0.0096 | 0.0708 | 0.2287 | no |
| 18 | resumen, primeros 128 tokens (base) | 3 | 0.4190 | base | 0.1689 | 0.2063 | base |
| 18 | resumen completo (512 tokens) | 3 | 0.4201 | +0.0010 | 0.1674 | 0.2075 | no |
| 19 | base | 3 | 0.4190 | base | 0.1689 | 0.2063 | base |
| 19 | + sentimiento de las críticas como escalar | 3 | 0.4135 | -0.0055 | 0.0964 | 0.2247 | no |

**Lectura.** Ninguna forma de incorporar las críticas mejora al resumen editorial. El patrón es el mismo en todas: las críticas mejoran el hit **cálido** y hunden el **frío**. La razón es estructural y está medida: un libro sin interacciones en entrenamiento tampoco puede tener críticas en entrenamiento, así que ninguno de los 2.516 libros fríos de test tiene una crítica utilizable. La señal existe donde no hace falta y falta donde haría falta. Leer el resumen completo (512 tokens en vez de 128) no cambia el resultado: lo que el modelo extrae del texto es una señal gruesa.

## 3. Atributos del libro: género, autor y editorial

| Exp. | Variante | Semillas | NDCG@10 | Δ | Hit frío | ¿Se adopta? |
|---|---|---|---|---|---|---|
| 03 | sin género | 1 | 0.4090 | -0.0035 | — | no (se conserva) |
| 03 | sin autor | 1 | 0.3956 | -0.0169 | — | no (se conserva) |
| 05 | autor (base) | 3 | 0.4149 | base | 0.1650 | base |
| 05 | sin categóricos | 3 | 0.3998 | -0.0150 | 0.1060 | no |
| 05 | editorial en lugar de autor | 3 | 0.4101 | -0.0048 | 0.1292 | no |
| 05 | **autor + editorial** | 3 | 0.4188 | +0.0040 | 0.1695 | **sí** |
| 06 | dropout de los categóricos = 0.1 | 1 | 0.4215 | +0.0012 | 0.1616 | no |
| 06 | dropout de los categóricos = 0.3 | 1 | 0.4188 | -0.0015 | 0.1518 | no |
| 06 | dropout de los categóricos = 0.5 | 1 | 0.4177 | -0.0026 | 0.1420 | no |
| 06 | dimensión de autor y editorial = 16 | 1 | 0.4187 | -0.0016 | 0.1616 | no |
| 06 | dimensión de autor y editorial = 64 | 1 | 0.4259 | +0.0056 | 0.1662 | no (confirmación: 1/3 semillas) |

**Lectura.** El autor es el atributo más valioso: sacarlo cuesta 0,017 de NDCG. Tiene sentido: el 65,6 % de las filas frías de test son de un autor que ya aparece en entrenamiento, de modo que el modelo conoce su "perfil" aunque el libro sea nuevo. La editorial suma poco sobre el autor (casi siempre coinciden), pero llega a los libros de autores nuevos: el 96,4 % de las filas frías tiene una editorial conocida. Sacar el género cuesta poco (0,0035, apenas por encima del ruido y con una sola semilla): se conserva porque no tiene costo y cubre todos los libros. Apagar los categóricos durante el entrenamiento (como se hace con el ID) no ayuda: el frío cae de forma monótona.

## 4. Torre del lector

Experimento 07, 3 semillas.

| Torre del lector | NDCG@10 | Δ | Hit frío | Hit cálido |
|---|---|---|---|---|
| solo ID del lector (la del modelo) | 0.4190 | base | 0.1689 | 0.2063 |
| ID + promedio del contenido de lo que leyó | 0.3922 | -0.0268 | 0.1479 | 0.2010 |
| ID + promedio de lo que escribió en sus críticas | 0.3900 | -0.0290 | 0.1450 | 0.2003 |

**Lectura.** Darle al lector un perfil de contenido empeora el modelo. El ID ya captura sus preferencias a partir de lo que leyó, y el promedio de contenido agrega una señal más ruidosa sobre lo mismo. Lo que escribió en sus críticas tampoco agrega información nueva.

## 5. Entrenamiento: hiperparámetros

| Exp. | Variante | Semillas | NDCG@10 | Δ | Hit frío | ¿Se adopta? |
|---|---|---|---|---|---|---|
| 03 | negativos por positivo: 8 (base) | 1 | 0.4125 | base | — | base |
| 03 | negativos por positivo: 4 | 1 | 0.4072 | -0.0053 | — | no |
| 03 | negativos por positivo: 16 | 1 | 0.4141 | +0.0016 | — | no |
| 03 | dimensión de los vectores: 128 (base) | 1 | 0.4125 | base | — | base |
| 03 | dimensión de los vectores: 64 | 1 | 0.4044 | -0.0081 | — | no |
| 03 | cs_drop (apagado del ID): 0.3 (base) | 1 | 0.4125 | base | — | base |
| 03 | cs_drop (apagado del ID): 0.0 | 1 | 0.4093 | -0.0033 | — | no |
| 03 | cs_drop (apagado del ID): 0.5 | 1 | 0.4143 | +0.0017 | — | no |
| 03 | épocas: 5 (base) | 1 | 0.4125 | base | — | base |
| 03 | épocas: 10 | 1 | 0.4180 | +0.0055 | — | **sí** |
| 06 | base | 1 | 0.4203 | base | — | base |
| 06 | tamaño de lote: 2048 | 1 | 0.4193 | -0.0009 | 0.1747 | no |
| 06 | tamaño de lote: 4096 | 1 | 0.4186 | -0.0017 | 0.1724 | no |
| 06 | tamaño de lote: 16384 | 1 | 0.4170 | -0.0032 | 0.1618 | no |
| 06 | tasa con calentamiento y decaimiento: True | 1 | 0.4153 | -0.0050 | 0.1512 | no |
| 06 | negativos difíciles: 4 | 1 | 0.4226 | +0.0023 | 0.1724 | no |
| 20 | l2 = 0, tasa 0,001 (base) | 1 | 0.4203 | base | 0.1689 | base |
| 20 | regularización l2: 1e-05 | 1 | 0.4259 | +0.0056 | 0.1564 | **sí** (3/3 semillas, +0.0049) |
| 20 | regularización l2: 0.0001 | 1 | 0.4217 | +0.0014 | 0.1284 | no |
| 20 | regularización l2: 0.001 | 1 | 0.3675 | -0.0528 | 0.1027 | no |
| 20 | tasa de aprendizaje: 0.0003 | 1 | 0.4071 | -0.0131 | 0.1416 | no |
| 20 | tasa de aprendizaje: 0.003 | 1 | 0.4180 | -0.0023 | 0.1744 | no |
| 20 | tasa de aprendizaje: 0.01 | 1 | 0.4122 | -0.0080 | 0.1684 | no |

**Lectura.** Solo dos cambios superaron el ruido entre corridas (~0.003) y se confirmaron: entrenar 10 épocas en lugar de 5, y una regularización l2 suave (1e-5), que cambia algo de acierto en libros fríos por acierto en cálidos. La tasa de aprendizaje por defecto (0,001) resultó la mejor de las probadas. Ni los negativos difíciles, ni el calentamiento de la tasa, ni cambiar el tamaño de lote mejoran. Que la mayoría de los ejes no se mueva es un resultado en sí: el modelo no estaba subajustado en ninguno de ellos.

## 6. Objetivo de entrenamiento: predecir la nota o ordenar

Experimento 08: la misma arquitectura entrenada con los dos objetivos.

| Variante | NDCG@10 | Recall@10 | Hit frío | RMSE |
|---|---|---|---|---|
| regresión, sin categóricos | 0.2015 | 0.1505 | 0.0461 | 1.8339 |
| regresión, con categóricos | 0.2273 | 0.1627 | 0.1096 | 1.8318 |
| **ranking (BPR), con categóricos** | 0.4204 | 0.3483 | 0.1689 | 4.8282 |

La variante de ranking no predice notas (su salida no está en la escala 1-10), por eso su RMSE no es comparable. Medido aparte (experimento 08), el objetivo de entrenamiento explica cerca del 88 % de la diferencia de NDCG entre las dos variantes; el resto es arquitectura.

Regularización de la variante de regresión (experimento 20, selección por RMSE):

| Variante | RMSE |
|---|---|
| l2 = 0 (base) | 1.8266 |
| l2 = 0.0001 | 1.8265 |
| l2 = 0.001 | 1.9683 |
| l2 = 0.01 | 2.3428 |

**Lectura.** Ordenar y predecir la nota son tareas distintas: el mismo modelo, entrenado para ordenar, es mucho mejor ordenando, y el que se entrena para predecir la nota queda muy por detrás en ranking aunque su RMSE sea bueno. La regresión rinde mejor sin regularización.

## 7. ¿El RMSE alto del Two-Tower de ranking es error o escala?

Experimento 04: recalibrar la salida del modelo final (test) sin tocar el orden.

| Calibración | RMSE | MAE | NDCG@10 | ¿Ranking idéntico? |
|---|---|---|---|---|
| ninguna | 5.2051 | 4.5138 | 0.6097 | sí |
| afin | 2.3066 | 1.6526 | 0.6097 | sí |
| isotonica | 2.3291 | 1.6916 | 0.6097 | sí |

**Lectura.** Una transformación lineal de la salida baja el RMSE de más de 5 a 2,31 sin mover una sola posición del ranking: la mayor parte de ese error es escala, no calidad. Lo que queda (2,31 contra 2,20 de SVD) sí es real: ordenar bien no implica estimar bien la magnitud de la nota.

## 8. Umbral del híbrido conmutado

Experimento 11 (validación, 3 semillas): los libros con hasta *umbral* interacciones en entrenamiento se ordenan con el Two-Tower; el resto, con ALS.

| Variante | NDCG@10 |
|---|---|
| ALS solo | 0.4041 |
| Two-Tower solo | 0.4239 |
| umbral = 0 | 0.4248 |
| umbral = 5 | 0.4265 |
| umbral = 10 | 0.4282 |
| umbral = 20 | 0.4297 |
| umbral = 30 | 0.4307 |
| umbral = 50 | 0.4293 |
| umbral = 100 | 0.4253 |
| umbral = 300 | 0.4251 |

**Lectura.** La curva es plana en un rango amplio: el máximo (umbral 30) supera al umbral adoptado (10) por menos que el ruido. Con el umbral mínimo posible (solo los libros sin ninguna interacción) ya se obtiene la mayor parte de la ganancia del híbrido sobre ALS: la ganancia no depende de afinar el umbral, sino de separar el caso estructural de los libros sin historia.

## 9. Otra forma de combinar: mezcla lineal de ALS y contenido

Experimento 26 (validación, 3 semillas), con el content-based de la configuración final (similitud al perfil del lector): puntaje = α · ALS + (1 − α) · content-based, con los dos puntajes normalizados por lector. α = 1 es ALS puro; α = 0, content-based puro.

| α | NDCG@10 | Hit frío | Hit cálido |
|---|---|---|---|
| 0.0 | 0.1718 | 0.0804 | 0.0944 |
| 0.3 | 0.3065 | 0.0115 | 0.1795 |
| 0.5 | 0.3695 | 0.0114 | 0.2178 |
| 0.7 | 0.3937 | 0.0114 | 0.2354 |
| 0.9 | 0.4027 | 0.0114 | 0.2427 |
| 1.0 | 0.4030 | 0.0114 | 0.2432 |

**Lectura.** Ninguna mezcla supera a ALS solo: la mejor (α = 0,9) empata con él. Y en cuanto ALS entra en la mezcla, el hit frío cae al nivel de ALS: un libro sin historia recibe el peor puntaje posible de la parte de ALS y queda al fondo de la lista. Promediar los dos puntajes no aprovecha la complementariedad. Aprovecharla exige asignar cada libro al modelo que le corresponde (el híbrido conmutado) o aprender la combinación dentro de un mismo modelo (el Two-Tower).

---

*Generado por `experimentos/23_compilar_pruebas_two_tower.py` a partir de los CSV de `resultados/`.*