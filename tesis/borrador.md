::nota Borrador de respaldo: contiene solo las secciones ya entregadas, en su última versión. El documento de trabajo es el de Matt; este archivo se regenera con tesis/armar_docx.py.

# Capítulo 1 - Introducción

## 1.1. Contexto y motivación

Durante las últimas décadas, la oferta editorial creció hasta superar ampliamente la capacidad de exploración de cualquier lector. Las librerías digitales y las plataformas de lectura ponen a disposición catálogos de cientos de miles de títulos, a los que cada año se suman miles de novedades. En este escenario, el descubrimiento se convierte en un problema central: gran parte de los libros nunca llega a los lectores a los que podría interesar, y los lectores dependen de mecanismos de recomendación para orientarse dentro de la oferta disponible [1].

Las comunidades de lectura social, como Goodreads en el ámbito angloparlante o quelibroleo.com en el hispanohablante, constituyen una fuente valiosa de información para abordar este problema. En ellas, los usuarios registran los libros que leyeron, los puntúan y escriben críticas, lo que genera un registro detallado de sus preferencias. Sin embargo, los conjuntos de datos públicos utilizados en la investigación sobre recomendación de libros provienen mayoritariamente de plataformas en inglés [2], [3], y no se dispone de un corpus equivalente en español que combine puntuaciones, metadatos y texto escrito por los propios lectores.

El dominio de los libros presenta, además, características que dificultan la recomendación. Cada lector interactúa con una fracción ínfima del catálogo, lo que produce matrices de interacción extremadamente dispersas, y la atención se concentra en un conjunto reducido de títulos populares. A esto se suma un flujo continuo de novedades: un libro recién publicado no cuenta con historial de interacciones, por lo que los métodos basados exclusivamente en el comportamiento colectivo no pueden recomendarlo. Este problema, conocido como *cold-start* de ítem, afecta precisamente a los títulos que más necesitan visibilidad [4].

En los últimos años, las arquitecturas neuronales de tipo Two-Tower se consolidaron como una alternativa para la recomendación a gran escala [5], [6]. Este tipo de modelo aprende por separado una representación del usuario y otra del ítem, y estima la afinidad entre ambos mediante el producto punto de sus *embeddings*. Su principal atractivo para el problema planteado es que la representación del ítem puede construirse a partir de sus atributos de contenido, como el resumen editorial o el autor, y no solamente de su identificador. En principio, esto permite recomendar libros que todavía no recibieron interacciones.

Al mismo tiempo, la literatura reciente advierte que muchos modelos neuronales no superan a métodos clásicos correctamente ajustados cuando se los compara bajo condiciones equivalentes [7]. En consecuencia, evaluar una arquitectura de este tipo exige un marco experimental riguroso: *baselines* ajustadas con el mismo cuidado que el modelo propuesto, una separación temporal entre entrenamiento y evaluación, y un análisis que distinga en qué segmentos del catálogo aporta cada enfoque. Esta tesis se enmarca en esa necesidad.

## 1.2. Problema de investigación

El problema central que aborda esta tesis consiste en recomendar libros a los lectores de una comunidad de lectura en español a partir de su historial de puntuaciones, anticipando qué títulos leerán y valorarán en el futuro.

En este trabajo, la preferencia se observa a través de las puntuaciones explícitas, en una escala de 1 a 10, que los lectores asignan a los libros. A partir de ellas, el problema admite dos formulaciones complementarias. La primera es la predicción del *rating* que un lector asignaría a un libro, evaluada mediante métricas de error. La segunda es la generación de una lista ordenada de libros relevantes (recomendación *top-N*), evaluada mediante métricas de *ranking*. Esta última corresponde al uso real de un sistema de recomendación y constituye el foco principal del trabajo.

El problema se encuentra condicionado por dos características del dominio. Por un lado, la extrema dispersión de los datos: de todas las combinaciones posibles entre lectores y libros, menos de una de cada mil está observada. Por otro, el *cold-start* de ítem: en el período de evaluación, casi una de cada cuatro interacciones (23,8%) corresponde a libros sin ninguna interacción previa, sobre los que los métodos puramente colaborativos no disponen de información.

Este problema puede analizarse desde tres dimensiones principales:

- Dimensión técnica: relacionada con la representación de lectores y libros, incluyendo señales colaborativas derivadas de las interacciones, atributos de contenido estructurado y representaciones semánticas obtenidas a partir de texto.
- Dimensión metodológica: vinculada al esquema de evaluación, que debe respetar el orden temporal de los datos, comparar todos los modelos bajo un mismo protocolo y ajustar las *baselines* con el mismo cuidado que el modelo propuesto.
- Dimensión interpretativa: orientada a comprender en qué segmentos del catálogo resulta más útil cada fuente de información, en particular según la cantidad de historial disponible para cada libro y cada lector.

## 1.3. Propuesta

Para abordar el problema planteado, esta tesis propone un enfoque experimental basado en la comparación sistemática de un modelo neuronal de recomendación con los principales enfoques clásicos, sobre un conjunto de datos propio de lectura en español.

El núcleo de la propuesta es un modelo Two-Tower cuya representación del libro combina la señal colaborativa, aprendida a partir de las interacciones, con información de contenido: el resumen editorial, representado mediante *embeddings* semánticos multilingües, el género, el autor y la editorial. Durante el entrenamiento, el modelo aprende a prescindir ocasionalmente del identificador del libro, de modo que puede representar también a los libros que todavía no recibieron interacciones.

Para evaluar esta propuesta, se construye un conjunto de datos a partir de la comunidad de lectura quelibroleo.com, que reúne las puntuaciones de más de diez mil lectores, los metadatos y resúmenes de los libros y las críticas escritas por los propios lectores. Sobre estos datos, el modelo se compara con catorce modelos de referencia, que abarcan desde métodos sin personalización hasta factorizaciones, modelos de vecindad y modelos neuronales. Todos los modelos se ajustan con el mismo procedimiento, se entrenan y evalúan sobre el mismo conjunto de libros y respetan una separación temporal estricta entre entrenamiento y evaluación.

La evaluación considera tanto la predicción de puntuaciones como la calidad de las listas de recomendación, bajo dos protocolos: uno con negativos muestreados, habitual en la literatura, y otro sobre el catálogo completo, más cercano a un sistema real. Además de la precisión global, se analiza el desempeño según el historial de cada libro y de cada lector, lo que permite identificar en qué segmentos aporta cada enfoque. Este análisis motiva, a su vez, un híbrido conmutado que asigna cada libro al modelo más adecuado según su historial. Por último, se evalúa si las críticas escritas por los lectores aportan información útil como fuente adicional de contenido.

## 1.4. Objetivo General

Comparar el desempeño de un modelo Two-Tower, que integra señales colaborativas y de contenido, con el de los principales enfoques de recomendación sobre un conjunto de datos propio de lectura en español, con especial atención a la recomendación de libros sin historial de interacciones.

## 1.5. Objetivos Específicos

- Construir un conjunto de datos de recomendación de libros en español a partir de quelibroleo.com, que incluya puntuaciones, metadatos, resúmenes editoriales y críticas de los lectores, y seudonimizar la información personal de los usuarios.
- Definir un esquema de evaluación temporal y un protocolo común que permitan comparar todos los modelos en igualdad de condiciones.
- Implementar y ajustar catorce modelos de referencia que cubran las principales familias de sistemas de recomendación.
- Diseñar y ajustar un modelo Two-Tower que incorpore el contenido y los atributos del libro, capaz de recomendar libros sin historial de interacciones.
- Evaluar todos los modelos mediante métricas de predicción de puntuaciones, de *ranking* y de composición de las listas, bajo dos protocolos de evaluación y con validación estadística.
- Analizar el desempeño de los modelos según el historial de libros y lectores, en particular en el segmento de *cold-start* de ítem.
- Analizar la complementariedad entre los enfoques colaborativo y de contenido, y evaluar un híbrido conmutado que la aproveche.
- Evaluar la utilidad de las críticas escritas por los lectores como fuente adicional de contenido.

## 1.6. Hipótesis

En un escenario de alta dispersión y con incorporación continua de novedades, un modelo Two-Tower que aprende conjuntamente de las interacciones y del contenido de los libros compite con los enfoques clásicos de recomendación en la precisión global. En los libros sin historial de interacciones, donde los métodos colaborativos no disponen de información y los basados exclusivamente en contenido resultan insuficientes, los supera ampliamente.

## 1.7. Contribuciones

El principal aporte de esta tesis es una evaluación rigurosa de un modelo Two-Tower para la recomendación de libros en español, que contrasta su desempeño con el de catorce modelos de referencia ajustados con el mismo procedimiento y evaluados bajo un mismo protocolo experimental.

Sobre esta base, las contribuciones concretas son las siguientes:

- Construye un conjunto de datos de recomendación de libros en español, obtenido de una comunidad de lectura real y seudonimizado conforme a la normativa de protección de datos personales, que reúne puntuaciones, metadatos, resúmenes editoriales y críticas de los lectores.
- Propone un modelo Two-Tower que integra la señal colaborativa con el resumen editorial y los atributos del libro y que, gracias a un *dropout* del identificador durante el entrenamiento, es capaz de recomendar libros sin historial de interacciones.
- Compara el modelo con catorce modelos de referencia de las principales familias, ajustados con el mismo procedimiento que el modelo propuesto, y documenta todas las pruebas realizadas y sus resultados.
- Implementa un protocolo de evaluación temporal y común a todos los modelos, con negativos muestreados y sobre el catálogo completo, y muestra que el ordenamiento de los modelos depende del protocolo elegido.
- Muestra que los enfoques colaborativo y basado en contenido son complementarios según el historial de cada libro, y que un híbrido conmutado que asigna cada libro al modelo adecuado supera a ALS en ambos protocolos, mientras que una combinación ponderada de ambos enfoques no lo logra.
- Analiza por qué las críticas de los lectores, pese a contener información útil, no mejoran la recomendación de libros nuevos: un libro sin interacciones previas tampoco dispone de críticas.

## 1.8. Organización del documento

El presente trabajo se organiza de la siguiente manera: el Capítulo 2 presenta el estado de la cuestión, revisando los principales enfoques de recomendación, el problema de *cold-start* y los esquemas de evaluación.

- El Capítulo 3 describe la metodología: el conjunto de datos y su preprocesamiento, el esquema de evaluación, los modelos comparados y el procedimiento de ajuste y validación.
- El Capítulo 4 presenta los resultados de los modelos bajo cada protocolo de evaluación, junto con el análisis por segmentos y las pruebas complementarias.
- El Capítulo 5 discute los hallazgos, verifica la hipótesis y analiza las limitaciones del trabajo.
- El Capítulo 6 presenta las conclusiones y las líneas de trabajo futuro.
- Finalmente, el Capítulo 7 contiene las referencias bibliográficas, y los anexos reúnen el detalle del ajuste de hiperparámetros y de las pruebas realizadas sobre el modelo propuesto.

# Capítulo 3 - Metodología

## 3.1. *Dataset*

El conjunto de datos utilizado en este trabajo se construyó mediante un proceso de extracción automatizada (*web scraping*) sobre quelibroleo.com, una comunidad de lectura en español en la que los usuarios registran los libros leídos, los puntúan en una escala de 1 a 10 y publican críticas. La extracción se implementó en seis programas que se ejecutan de forma secuencial:

- El índice de editoriales del sitio.
- El catálogo de libros de cada editorial.
- Los perfiles de los lectores.
- Los historiales de puntuaciones.
- El detalle de cada libro.
- Las críticas publicadas en cada libro.

Todas las solicitudes se espaciaron con pausas, para no sobrecargar el sitio. La Tabla 3.1 resume las entidades obtenidas.

::tabla Tabla 3.1. Entidades del *dataset*. Elaboración propia.
| Entidad | Registros | Contenido |
|---|---|---|
| Libros | 136.404 | Título, autor, editorial, género, año de edición, ISBN y resumen editorial |
| Lectores | 11.345 | Identificador seudonimizado; 10.703 con al menos una puntuación |
| Puntuaciones | 482.415 | Lector, libro, puntuación de 1 a 10 y fecha (2008–2026) |
| Críticas | 105.401 | Texto libre escrito por los lectores, sobre 25.519 libros |

Del total de libros del catálogo, 48.943 cuentan con resumen editorial y 51.114 registran al menos una puntuación. El universo de evaluación se define como la intersección de ambos conjuntos: 48.868 libros con resumen y con al menos una interacción. Esta restricción garantiza que todos los modelos, incluidos los que dependen del contenido, puedan representar cada libro evaluado (sección 3.4).

La matriz de interacciones presenta una dispersión del 99,91%: de todas las combinaciones posibles entre lectores y libros, menos de una de cada mil está observada. La distribución es, además, marcadamente asimétrica. Un libro recibe una mediana de 2 puntuaciones y el 44,7% de los títulos tiene una sola, mientras que el 1% más popular concentra el 38,8% de todas las interacciones. Del lado de los lectores, la mediana es de 9 puntuaciones, con un máximo de 2.821.

Las puntuaciones se concentran en la parte alta de la escala: la media es 7,24, el valor más frecuente es 8 y el 86,9% de las puntuaciones se ubica entre 6 y 10. Esta asimetría es habitual en plataformas donde los usuarios registran principalmente los libros que eligieron leer. En consecuencia, la puntuación refleja más el grado de satisfacción con un libro elegido por el propio lector que una preferencia positiva o negativa.

Por último, la fecha de cada interacción corresponde al momento en que se registró en la plataforma, que no siempre coincide con el de la lectura. El 61,2% de las puntuaciones forma parte de lotes de cuatro o más, cargadas por un mismo lector en una misma fecha, un patrón compatible con la carga retrospectiva de lecturas previas. Por lo tanto, la separación temporal descrita en la sección 3.3 ordena las interacciones según su registro y no según el momento de la lectura.

## 3.2. Preprocesamiento y seudonimización

Las tablas obtenidas mediante la extracción requieren un proceso de limpieza antes de ser utilizadas por los modelos. Este proceso se implementó en un módulo específico que aplica siempre las mismas reglas sobre los datos crudos y almacena el resultado en archivos intermedios, a partir de los cuales se construyen las particiones descritas en la sección 3.3.

En la tabla de libros, el género presentaba 66 valores distintos, producto de inconsistencias de escritura y de categorías definidas con distintos niveles de detalle, como "Novela negra" y "Novela negra, intriga, terror". Mediante un mapeo construido manualmente, estos valores se consolidaron en 19 categorías, y los géneros con menos de 130 libros se agruparon en una categoría residual. Además, los campos de texto vacíos se tratan como faltantes: un libro cuyo resumen no contiene texto se considera sin resumen, lo que evita generar representaciones de contenido a partir de una cadena vacía. Los campos numéricos con valores inválidos, como códigos de producto en lugar de ISBN, se descartan.

En la tabla de puntuaciones se eliminan los registros cuya fecha no puede interpretarse, que representan el 0,013% del total. Las críticas, por su parte, conservan su texto completo, pero la plataforma informa su fecha de forma relativa (por ejemplo, "hace 2 meses"), por lo que no es posible ubicarlas con precisión en el tiempo. Esta característica condiciona su incorporación al esquema temporal, como se describe en la sección 3.8.

Por otro lado, los datos extraídos incluyen información personal de lectores reales. El identificador de cada lector corresponde a su nombre de usuario en la plataforma, y los perfiles contienen nombre, ciudad de residencia y fecha de nacimiento. En cumplimiento de la Ley 25.326 de Protección de los Datos Personales [8], se aplica un proceso de seudonimización: cada identificador se reemplaza por un código opaco mediante una correspondencia generada aleatoriamente, que se guarda por separado y no se publica, y se eliminan el nombre, la ciudad y la fecha de nacimiento. Ninguno de estos campos es necesario para los modelos, ya que cada lector se representa exclusivamente mediante su identificador seudonimizado y su historial de interacciones.

Cabe señalar que este procedimiento constituye una seudonimización y no una anonimización completa. En datos de interacción dispersos, los patrones de puntuación de un usuario pueden permitir su reidentificación si se cruzan con otras fuentes de información [9]. Por este motivo, el conjunto de datos crudo no se publica.

## 3.3. Esquema de evaluación temporal

En problemas de recomendación, una partición aleatoria de las interacciones permite que el modelo aprenda a partir de información posterior a la que debe predecir, lo que produce estimaciones de desempeño artificialmente optimistas [10]. Para evitarlo, este trabajo adopta una separación temporal: los modelos se entrenan con las interacciones registradas hasta una fecha de corte y se evalúan sobre las posteriores. Así se simula el escenario real, en el que un sistema desplegado debe anticipar el comportamiento futuro de sus usuarios.

El esquema utiliza dos cortes sucesivos, resumidos en la Tabla 3.2. El primero separa el conjunto de entrenamiento, con las interacciones registradas entre 2008 y 2024, del conjunto de test, con las registradas entre enero de 2025 y junio de 2026. El conjunto de test proviene de una extracción independiente, que se conservó sin modificaciones durante todo el desarrollo del trabajo. Las interacciones de ese mismo período presentes en la tabla principal se excluyen del entrenamiento.

El segundo corte se aplica dentro del período de entrenamiento: las interacciones hasta 2022 conforman el conjunto de ajuste (*train_tune*) y las de 2023 y 2024, el conjunto de validación. Ambos constituyen una partición exacta del conjunto de entrenamiento, de modo que la selección de configuraciones ocurre enteramente dentro del período disponible para entrenar.

::tabla Tabla 3.2. Particiones temporales del *dataset*. Elaboración propia.
| Partición | Período | Interacciones | Lectores | Libros | Uso |
|---|---|---|---|---|---|
| Entrenamiento | 2008 – 2024 | 461.512 | 10.675 | 48.141 | Entrenamiento de los modelos finales |
| Test | ene. 2025 – jun. 2026 | 18.419 | 884 | 9.517 | Evaluación final |
| Ajuste (*train_tune*) | 2008 – 2022 | 430.072 | 10.041 | 44.312 | Entrenamiento durante la selección de configuraciones |
| Validación | 2023 – 2024 | 31.440 | 1.739 | 12.630 | Selección de hiperparámetros y configuraciones |

Todas las decisiones de configuración, como los hiperparámetros, las variantes de arquitectura o las fuentes de contenido, se toman exclusivamente sobre el conjunto de validación. El conjunto de test no interviene en ninguna de ellas: se utiliza únicamente para la evaluación final de los modelos ya configurados, entrenados sobre la totalidad del período de entrenamiento.

Adicionalmente, para verificar que las conclusiones no dependen de la fecha de corte elegida, se define una ventana temporal independiente, con entrenamiento hasta 2023 y evaluación sobre 2024. En ella, los modelos principales se evalúan con las configuraciones ya seleccionadas, sin reajustar sus hiperparámetros (sección 4.10).

## 3.4. Protocolo común

Los modelos comparados no pueden representar el mismo conjunto de libros. Los enfoques colaborativos pueden modelar cualquier libro con interacciones en el conjunto de entrenamiento, mientras que los modelos que utilizan contenido, como el *content-based* y el Two-Tower, requieren el resumen editorial para construir su representación. Si cada modelo se entrenara y evaluara sobre los libros que puede representar, la comparación mediría en parte la cobertura de cada uno en lugar de su capacidad de recomendación.

Para evitarlo, se define un protocolo común: todos los modelos se entrenan y se evalúan exclusivamente sobre el universo de libros descrito en la sección 3.1, es decir, los libros con resumen editorial y al menos una interacción. Las interacciones sobre libros fuera de ese universo se excluyen de todas las particiones. La reducción es pequeña, entre el 0,8% y el 3,0% de las interacciones según la partición, como se observa en la Tabla 3.3. De este modo, ningún modelo accede a datos que otro no pueda utilizar, y el catálogo de entrenamiento coincide con el de evaluación.

::tabla Tabla 3.3. Particiones bajo el protocolo común. Elaboración propia.
| Partición | Interacciones originales | Interacciones bajo el protocolo común | Proporción conservada | Lectores | Libros |
|---|---|---|---|---|---|
| Entrenamiento | 461.512 | 457.290 | 99,1% | 10.670 | 46.049 |
| Test | 18.419 | 17.867 | 97,0% | 878 | 9.246 |
| Ajuste (*train_tune*) | 430.072 | 426.455 | 99,2% | 10.036 | 42.412 |
| Validación | 31.440 | 30.835 | 98,1% | 1.738 | 12.301 |

La restricción se aplica por igual a todos los modelos y elimina la ventaja que obtendrían los modelos sin contenido al entrenar con interacciones sobre libros que los demás no pueden representar. El universo define, además, el conjunto de candidatos a partir del cual se construyen las listas de recomendación en los protocolos de evaluación (sección 3.9).

Dado que la condición de tener al menos una interacción se evalúa sobre todo el período observado, el universo prácticamente coincide con el conjunto de libros que cuentan con resumen: incluye 48.868 de los 48.943 libros con resumen (99,8%). En particular, incorpora los libros que se sumaron a la plataforma después del corte temporal, que conforman el segmento de *cold-start* de ítem en el período de evaluación. Las implicancias de esta definición se discuten en la sección 5.5.

Sobre los datos resultantes, las dos etapas presentan una proporción similar de *cold-start* de ítem: el 23,7% de las interacciones de validación y el 23,8% de las de test corresponden a libros sin interacciones en el conjunto de entrenamiento respectivo. En cambio, difieren en el *cold-start* de lector. El 36,5% de los lectores de validación no registra interacciones previas, frente al 1,6% de los de test. Por este motivo, los valores absolutos obtenidos en ambas particiones no son directamente comparables (sección 4.2). La selección de configuraciones no se ve afectada, ya que siempre compara variantes de un mismo modelo sobre la misma partición.

## 3.5. Modelos de referencia

Para evaluar el modelo propuesto se implementaron catorce modelos de referencia (*baselines*), que cubren las principales familias de sistemas de recomendación. Incluyen modelos sin personalización, métodos de vecindad, factorización de matrices, modelos de *ranking* para *feedback* implícito, modelos neuronales basados en identificadores y un modelo basado en contenido. La Tabla 3.4 resume los modelos, su familia, el objetivo con el que se entrenan y la información que utilizan.

::tabla Tabla 3.4. Modelos de referencia. Elaboración propia.
| Modelo | Familia | Objetivo | Información utilizada |
|---|---|---|---|
| Aleatorio | Sin personalización | — | Ninguna |
| Popularidad | Sin personalización | *Ranking* | Puntuaciones agregadas por libro |
| Item-kNN | Vecindad | *Ranking* | Interacciones |
| User-kNN | Vecindad | *Ranking* | Interacciones |
| BaselineOnly | Factorización | *Rating* | Interacciones |
| PMF | Factorización | *Rating* | Interacciones |
| NMF | Factorización | *Rating* | Interacciones |
| SVD | Factorización | *Rating* | Interacciones |
| ALS | *Ranking* implícito | *Ranking* | Interacciones |
| BPR-MF | *Ranking* implícito | *Ranking* | Interacciones |
| EASE | *Ranking* implícito | *Ranking* | Interacciones |
| Neural CF (regresión) | Neuronal | *Rating* | Identificadores |
| Neural CF (*ranking*) | Neuronal | *Ranking* | Identificadores |
| *Content-based* | Contenido | *Ranking* | Resumen editorial |

El modelo aleatorio ordena los candidatos al azar y predice, para cualquier par, la media global de las puntuaciones; constituye el piso contra el que se interpreta el resto de los resultados. El modelo de popularidad recomienda a todos los lectores los mismos libros, ordenados según un promedio bayesiano que combina la puntuación media de cada libro con la media global, ponderadas según la cantidad de puntuaciones recibidas. De este modo, un libro con pocas puntuaciones muy altas no supera a otro con cientos de puntuaciones apenas menores.

Los métodos de vecindad recomiendan a partir de similitudes calculadas directamente sobre la matriz de interacciones. Item-kNN estima la afinidad de un lector con un libro a partir de la similitud entre ese libro y los que el lector ya puntuó [11]. User-kNN, en cambio, la estima a partir de las puntuaciones de los lectores más parecidos [12]. En ambos casos, la similitud es el coseno entre los vectores de puntuaciones, con un término de contracción (*shrinkage*) que penaliza las similitudes calculadas sobre pocas coincidencias, y se conservan únicamente los k vecinos más similares, siguiendo la formulación de [7].

Los modelos de factorización representan a lectores y libros mediante vectores latentes de baja dimensión y se entrenan para predecir la puntuación, minimizando el error sobre las puntuaciones observadas. BaselineOnly no utiliza factores: estima cada puntuación como la media global más un sesgo propio del lector y otro del libro, lo que permite medir cuánto de la puntuación se explica sin modelar la interacción [13]. PMF plantea la factorización desde un enfoque probabilístico [14], NMF restringe los factores a valores no negativos [15] y SVD incorpora a la factorización los sesgos del lector y del libro [16]. Para recomendar, estos modelos ordenan los candidatos según la puntuación predicha.

Los modelos de *ranking* para *feedback* implícito se entrenan directamente para ordenar, sin predecir puntuaciones. ALS factoriza la matriz completa de interacciones, incluidos los pares lector–libro no observados, y trata cada puntuación como una medida de confianza sobre la preferencia del lector; sus factores se estiman mediante mínimos cuadrados alternados [17]. BPR-MF aprende una factorización que maximiza la probabilidad de que el lector prefiera un libro que leyó por sobre uno que no leyó [18]. Optimiza una pérdida de *ranking* por pares análoga a la del Two-Tower, pero a partir de identificadores únicamente, por lo que permite aislar el aporte del contenido. EASE, por su parte, es un modelo lineal ítem–ítem con solución cerrada, que estima una matriz de pesos entre libros mediante una regresión regularizada sobre la matriz binaria de interacciones [19].

Neural CF reemplaza el producto interno de la factorización por una red neuronal que aprende la función de interacción entre los *embeddings* del lector y del libro [20]. Se utiliza con dos objetivos sobre la misma arquitectura: regresión sobre la puntuación, con error cuadrático medio, y *ranking*, con muestreo de negativos y entropía cruzada binaria. Al igual que los modelos anteriores, representa a lectores y libros exclusivamente por sus identificadores.

Por último, el modelo *content-based* representa cada libro mediante el *embedding* de su resumen editorial, obtenido con un modelo multilingüe de la familia Sentence Transformers (paraphrase-multilingual-mpnet-base-v2) [21], [22]. El perfil de cada lector se construye como la suma de los *embeddings* de los libros que puntuó, ponderados por su puntuación, y los candidatos se ordenan según su similitud con ese perfil. Para predecir puntuaciones, en cambio, se promedian las puntuaciones del lector ponderadas por la similitud entre cada libro leído y el candidato.

Todos los modelos comparten una interfaz común de entrenamiento, predicción y *ranking*, lo que permite evaluarlos con el mismo código (sección 3.11). Los hiperparámetros de cada uno se seleccionan mediante el procedimiento descrito en la sección 3.8, y sus valores finales se detallan en el Anexo A.

## 3.6. Modelo propuesto: Two-Tower

El modelo propuesto se basa en la arquitectura Two-Tower [5], [6], compuesta por dos redes independientes: una torre del lector y una torre del libro. Cada torre proyecta su entrada a un espacio vectorial común de 128 dimensiones, y la afinidad entre un lector y un libro se estima mediante el producto punto de sus *embeddings*. Esta separación permite calcular por adelantado los *embeddings* de todos los libros del catálogo, de modo que ordenar los candidatos para un lector se reduce a una multiplicación entre una matriz y un vector. La Figura 3.1 presenta un esquema de la arquitectura.

::figura ../informes/figuras/figura_3_1_two_tower.png | Figura 3.1. Arquitectura del modelo Two-Tower. Elaboración propia.

La torre del lector consiste en una tabla de *embeddings* indexada por el identificador seudonimizado de cada lector. No incorpora atributos adicionales: las variantes que suman al lector un perfil de contenido, construido a partir de los libros que leyó o de las críticas que escribió, obtuvieron un desempeño inferior en validación (Anexo B).

La torre del libro, en cambio, combina cuatro fuentes de información, que se procesan por separado antes de integrarse:

- Contenido textual: el *embedding* del resumen editorial, obtenido con el mismo modelo de Sentence Transformers que utiliza el *content-based* (sección 3.5), concatenado con la codificación *one-hot* del género. Este vector se procesa mediante una red densa de tres capas.
- Autor: un *embedding* aprendido de 32 dimensiones.
- Editorial: un *embedding* aprendido de 32 dimensiones.
- Identificador del libro: un *embedding* aprendido de 64 dimensiones, que captura la señal colaborativa propia de cada título.

Los cuatro bloques se concatenan y se proyectan al espacio común mediante una capa lineal seguida de una normalización (*layer normalization*). Cuando el autor o la editorial de un libro no aparecen en el conjunto de entrenamiento, su *embedding* se reemplaza por un vector nulo, de modo que el modelo no utiliza valores sin entrenar.

Para evitar que la torre dependa exclusivamente del identificador, durante el entrenamiento se aplica un *dropout* de *cold-start*, siguiendo la idea propuesta en DropoutNet [23]: con probabilidad 0,3, el *embedding* del identificador de cada ejemplo se reemplaza por un vector nulo. De este modo, el modelo aprende a representar los libros también a partir de su contenido y sus atributos, que constituyen la única información disponible para un libro sin interacciones. Los atributos categóricos no se someten a este *dropout*, lo que favorece su uso como fuente de información cuando el identificador falta.

Al momento de recomendar, los libros sin interacciones en el entrenamiento se representan con el *embedding* del identificador en cero, igual que los ejemplos afectados por el *dropout*, junto con su contenido y sus atributos. Así, el modelo puede puntuar cualquier libro del universo de evaluación, tenga o no historial, a diferencia de los modelos de referencia que dependen únicamente de las interacciones.

El entrenamiento se plantea como un problema de *ranking* a partir de *feedback* implícito. Toda interacción registrada en el conjunto de entrenamiento se considera una señal positiva, con independencia de su puntuación, y se agrupa con ocho libros negativos muestreados de manera uniforme sobre el catálogo de entrenamiento. La función de pérdida es la pérdida logística por pares de BPR [18], que crece a medida que la afinidad de cada negativo se acerca o supera a la del positivo. De este modo, el modelo aprende a ordenar los libros que el lector efectivamente leyó por encima del resto.

Los parámetros se optimizan con Adam [24], con una tasa de aprendizaje de 0,001 y lotes de 8.192 ejemplos, durante diez épocas. Sobre los *embeddings* y las capas densas se aplica una regularización L2 con un coeficiente de 10⁻⁵.

Una vez entrenado el modelo, se calculan los *embeddings* de todos los libros del universo. Los libros con historial se representan mediante la torre completa, y los libros sin historial, con el identificador anulado, como se describió anteriormente. Estos vectores se almacenan, de modo que recomendar a un lector requiere únicamente obtener su *embedding* y multiplicarlo por la matriz de *embeddings* de los libros candidatos.

Además del modelo de *ranking*, se entrena una variante de regresión con la misma arquitectura, que minimiza el error cuadrático medio entre la afinidad estimada y la puntuación observada, sin muestreo de negativos. Esta variante permite analizar si el desempeño depende más del objetivo de entrenamiento que de la arquitectura (Capítulo 4).

Los hiperparámetros de ambas variantes se seleccionan en validación con el procedimiento descrito en la sección 3.8. El Anexo B reúne todas las configuraciones evaluadas, incluidas las fuentes de contenido alternativas, los atributos del libro y las variantes de la torre del lector.

## 3.7. Híbrido conmutado

Además del Two-Tower, se evalúa un híbrido conmutado (*switching hybrid*) [25] que combina ALS y el Two-Tower. En esta estrategia de hibridación, un criterio explícito determina, para cada caso, cuál de los modelos componentes produce la recomendación. La motivación proviene del comportamiento complementario de ambos modelos según el historial de cada libro, que se analiza en la sección 4.7. El Two-Tower obtiene mejores resultados en los libros con pocas interacciones, mientras que ALS es superior en los libros con historial abundante.

El criterio de conmutación es la cantidad de interacciones de cada libro en el conjunto de entrenamiento. Los libros con hasta diez interacciones, incluidos los que no tienen ninguna, se puntúan con el Two-Tower, y el resto, con ALS. Como ambos modelos producen puntajes en escalas distintas, no pueden compararse directamente. Por eso, cada modelo ordena primero la totalidad de los candidatos, y cada posición se convierte en un rango percentil dentro de ese conjunto. Cada libro recibe el percentil del modelo que le corresponde según el criterio, y la lista final se ordena según esos valores. El rango percentil es invariante a cualquier transformación monótona de los puntajes y no se ve afectado por valores extremos, por lo que resulta adecuado para combinar modelos cuyas salidas no son comparables.

El criterio utiliza únicamente información disponible al momento de recomendar, ya que la cantidad de interacciones de cada libro en el entrenamiento es conocida. Para la predicción de puntuaciones, el híbrido delega en SVD, dado que la conmutación responde a un problema de ordenamiento y no de estimación de la puntuación.

El umbral se selecciona en validación, con el procedimiento descrito en la sección 3.8 y tres semillas (Tabla 3.5). El desempeño es estable en un rango amplio de valores. El máximo se alcanza con un umbral de 30 interacciones, pero supera al umbral vigente de 10 por 0.0025, una diferencia menor que el margen de ruido, por lo que se mantiene el valor de 10. Con un umbral de 0, que envía al Two-Tower únicamente los libros sin ninguna interacción, ya se obtiene el 78% de la mejora máxima sobre ALS. La ganancia depende, por lo tanto, de separar el caso de los libros sin historial más que del ajuste fino del umbral.

::tabla Tabla 3.5. Selección del umbral del híbrido conmutado (validación, promedio de tres semillas). Elaboración propia.
| Configuración | NDCG@10 |
|---|---|
| ALS (sin conmutación) | 0.4041 |
| Two-Tower (sin conmutación) | 0.4239 |
| Umbral 0 | 0.4248 |
| Umbral 5 | 0.4265 |
| **Umbral 10 (adoptado)** | **0.4282** |
| Umbral 20 | 0.4297 |
| Umbral 30 | 0.4307 |
| Umbral 50 | 0.4293 |
| Umbral 100 | 0.4253 |
| Umbral 300 | 0.4251 |

Como alternativa a la conmutación, se evalúa también un híbrido ponderado (*weighted hybrid*) [25], que combina linealmente los puntajes de ALS y del modelo *content-based*, previamente normalizados para cada lector: el puntaje de cada libro es α · ALS + (1 − α) · *content-based*. Como muestra la Tabla 3.6, ninguna de las combinaciones exploradas supera a ALS por sí solo: la mejor, con α = 0,9, empata con él (0.4027 frente a 0.4030). Además, en cuanto ALS interviene en la mezcla, los libros sin historial reciben el puntaje más bajo de su parte y quedan relegados al final de la lista, por lo que el acierto en frío cae al nivel de ALS. Promediar los puntajes, por lo tanto, no aprovecha la complementariedad entre ambos enfoques: aprovecharla requiere asignar cada libro al modelo adecuado, como hace la conmutación.

::tabla Tabla 3.6. Híbrido ponderado entre ALS y el modelo *content-based* (validación, promedio de tres semillas). Elaboración propia.
| α (peso de ALS) | NDCG@10 | *Hit*@10 frío |
|---|---|---|
| 0,0 (solo *content-based*) | 0.1718 | 0.0804 |
| 0,3 | 0.3065 | 0.0115 |
| 0,5 | 0.3695 | 0.0114 |
| 0,7 | 0.3937 | 0.0114 |
| 0,9 | 0.4027 | 0.0114 |
| 1,0 (solo ALS) | 0.4030 | 0.0114 |

Por último, para verificar que la ganancia proviene de la conmutación y no de la simple combinación de ambos modelos, se evalúa además una fusión que promedia los percentiles de ALS y del Two-Tower para todos los libros, sin distinguir su historial. Los resultados de esta comparación se presentan en la sección 4.7.

## 3.8. Ajuste de hiperparámetros y pruebas realizadas

Todas las decisiones de configuración se toman sobre el conjunto de validación, bajo el protocolo común: los modelos se entrenan con las interacciones hasta 2022 (*train_tune*) y se evalúan sobre las de 2023 y 2024. La métrica de selección depende del objetivo de cada modelo: el RMSE para los que predicen puntuaciones y el NDCG@10 para los que ordenan.

La búsqueda sigue un barrido por coordenadas. A partir de una configuración inicial, se varía un hiperparámetro por vez, manteniendo fijos los demás, y se incorpora el mejor valor de cada eje. Cuando el mejor valor queda en el borde del rango explorado, o cuando varios ejes mejoran a la vez, se realiza una nueva ronda que extiende el rango o verifica la combinación. Como configuración inicial se utilizan los valores habituales en la literatura o los valores por defecto de la biblioteca correspondiente.

El entrenamiento de un mismo modelo con la misma configuración presenta una variación del orden de 0.003 en NDCG@10 entre ejecuciones. Por este motivo, en el modelo propuesto un cambio se adopta solo si mejora la métrica por encima de ese margen y la mejora se confirma con tres semillas distintas. Las pruebas del modelo propuesto se realizan de forma secuencial: cada una se compara con la configuración vigente al momento de realizarla, que incorpora los cambios adoptados previamente. Finalmente, las configuraciones finales de todos los modelos se evalúan con tres semillas en validación.

Las Tablas 3.7 y 3.8 resumen, para cada modelo, las pruebas realizadas y la decisión adoptada en cada caso. El detalle completo de los resultados se presenta en los Anexos A y B.

::tabla Tabla 3.7. Ajuste de hiperparámetros de los modelos de referencia (validación). Elaboración propia.
| Modelo | Hiperparámetros y valores explorados | Configuración final | Cambios respecto de la configuración inicial |
|---|---|---|---|
| Aleatorio | — | — | — |
| Popularidad | Peso del prior m: 20, 500, 1.000, 2.000, 5.000, 10.000 | m = 2.000 | m: 20 → 2.000 |
| Item-kNN | Vecinos k: 1.000, 2.000, 4.000; *shrink*: 500, 1.000, 2.000 | k = 2.000; *shrink* = 1.000 | Ninguno |
| User-kNN | Vecinos k: 100, 300, 1.000; *shrink*: 10, 100, 1.000, 3.000 | k = 300; *shrink* = 1.000 | *shrink*: 100 → 1.000 |
| BaselineOnly | — (valores por defecto de la biblioteca) | Por defecto | — |
| PMF | Factores: 10, 20, 50, 100; regularización: 0,02 a 0,5; épocas: 10 a 250; tasa: 0,005, 0,01 | 20 factores; regularización 0,3; 100 épocas | Regularización: 0,1 → 0,3; épocas: 20 → 100 |
| NMF | Factores: 5 a 60; épocas: 20 a 200; regularización del lector y del libro: 0,01 a 0,6; con y sin sesgos | 30 factores; 100 épocas; regularización 0,4; sin sesgos | Factores: 15 → 30; épocas: 50 → 100; regularización: 0,06 → 0,4 |
| SVD | Factores: 20, 50, 100; regularización: 0,05 a 0,3; épocas: 20, 40, 100; tasa: 0,005, 0,01 | 20 factores; regularización 0,1; 20 épocas; tasa 0,005 | Factores: 50 → 20 |
| ALS | Factores: 5, 10, 20, 50; regularización: 0,01, 0,05, 0,1; peso de la confianza α: 1, 3, 10, 30 | 10 factores; regularización 0,05; α = 1; 15 iteraciones | Ninguno |
| BPR-MF | Factores: 32, 64, 128; tasa: 0,0025 a 0,05; regularización: 0,001 a 0,1; iteraciones: 50 a 400 | 64 factores; tasa 0,005; regularización 0,01; 100 iteraciones | Tasa: 0,01 → 0,005 |
| EASE | λ: 100, 250, 500, 1.000, 2.500, 5.000; matriz binaria o con puntuaciones | λ = 2.500; matriz binaria | λ: 500 → 2.500 |
| Neural CF (*ranking*) | Épocas: 3, 5, 10; regularización L2: 0, 0,001 | 5 épocas; sin regularización | Ninguno |
| Neural CF (regresión) | Épocas: 10, 20, 30; regularización L2: 0,001, 0,01, 0,1 | 20 épocas; regularización 0,01 | Ninguno |
| *Content-based* | Fuente: resumen, resumen y críticas, críticas con respaldo en el resumen; criterio de orden: puntuación predicha o similitud al perfil | Resumen; similitud al perfil | Criterio de orden |

En la mayoría de las *baselines*, el ajuste modifica al menos un hiperparámetro respecto de la configuración inicial. El cambio de mayor impacto se observa en Popularidad: al aumentar el peso del promedio global, el NDCG@10 en validación pasa de 0.381 a 0.439. También cambian los modelos de factorización con pérdida de error cuadrático (PMF y NMF), que requieren más épocas y una regularización más fuerte que la inicial. En NMF, la variante con sesgos obtiene el mejor valor con una semilla, pero resulta inestable con tres: una de las ejecuciones diverge. Por eso se adopta la variante sin sesgos. En item-kNN, ALS y Neural CF, en cambio, ninguna de las variaciones exploradas supera a la configuración inicial.

Las pruebas del Two-Tower incluyen variantes que incorporan las críticas de los lectores como fuente de contenido, que requieren un tratamiento particular. Dado que las fechas de las críticas son relativas, no es posible filtrarlas por el corte temporal. En su lugar, cada representación se construye únicamente con las críticas cuyo par (lector, libro) pertenece al conjunto de entrenamiento correspondiente, de modo que ninguna crítica asociada a una interacción de evaluación interviene en el entrenamiento. Las críticas se representan con el mismo modelo de Sentence Transformers utilizado para los resúmenes y se agregan por libro, ya sea como promedio o separadas según su polaridad.

::tabla Tabla 3.8. Pruebas realizadas sobre el modelo Two-Tower (validación). Δ: variación de NDCG@10 respecto de la configuración vigente. Elaboración propia.
| Grupo | Prueba | Δ NDCG@10 | Decisión |
|---|---|---|---|
| Composición de la torre del libro | Solo identificador (sin contenido) | −0.0539 | Se mantiene identificador + contenido |
| | Solo contenido (sin identificador) | −0.1086 | |
| Contenido del libro | Resumen + promedio de las críticas | −0.0135 | Se mantiene el resumen |
| | Críticas separadas por polaridad, en lugar del resumen | −0.0217 | |
| | Resumen + críticas separadas por polaridad | −0.0096 | |
| | Resumen + sentimiento de las críticas | −0.0055 | |
| | Resumen completo (512 *tokens*) en lugar de 128 | +0.0010 | Se mantienen 128 *tokens* (diferencia menor que el ruido) |
| Atributos del libro | Sin género | −0.0035 | Se mantiene el género |
| | Sin autor | −0.0169 | Se mantiene el autor |
| | Sin atributos categóricos | −0.0150 | — |
| | Editorial en lugar de autor | −0.0048 | — |
| | Autor + editorial | +0.0040 | **Se adopta la editorial** (3 de 3 semillas) |
| | *Dropout* de los atributos categóricos: 0,1; 0,3; 0,5 | +0.0012; −0.0015; −0.0026 | No se aplica |
| | Dimensión de autor y editorial: 16; 64 (en lugar de 32) | −0.0016; +0.0056 | Se mantiene 32 (la mejora con 64 no se confirma: 1 de 3 semillas) |
| Torre del lector | Identificador + perfil de contenido de los libros leídos | −0.0268 | Se mantiene solo el identificador |
| | Identificador + perfil de las críticas escritas | −0.0290 | |
| Entrenamiento | Negativos por positivo: 4; 16 (en lugar de 8) | −0.0053; +0.0016 | Se mantienen 8 |
| | Dimensión de los *embeddings*: 64 (en lugar de 128) | −0.0081 | Se mantiene 128 |
| | *Dropout* de *cold-start*: 0; 0,5 (en lugar de 0,3) | −0.0033; +0.0017 | Se mantiene 0,3 |
| | Épocas: 10 (en lugar de 5) | +0.0055 | **Se adopta** (3 de 3 semillas) |
| | Tamaño de lote: 2.048; 4.096; 16.384 (en lugar de 8.192) | −0.0009; −0.0017; −0.0032 | Se mantiene 8.192 |
| | Tasa de aprendizaje con calentamiento y decaimiento | −0.0050 | No se aplica |
| | Minería de negativos difíciles | +0.0023 | No se aplica (menor que el ruido) |
| | Regularización L2: 10⁻⁵; 10⁻⁴; 10⁻³ (en lugar de 0) | +0.0056; +0.0014; −0.0528 | **Se adopta 10⁻⁵** (3 de 3 semillas) |
| | Tasa de aprendizaje: 0,0003; 0,003; 0,01 (en lugar de 0,001) | −0.0131; −0.0023; −0.0080 | Se mantiene 0,001 |
| Objetivo de entrenamiento | Regresión (error cuadrático medio) en lugar de *ranking* | NDCG@10: 0.2273 frente a 0.4204 | Se mantiene el *ranking*; la regresión se conserva como variante de comparación |
| | Variante de regresión con atributos categóricos | NDCG@10: 0.2015 → 0.2273; RMSE: 1.8339 → 1.8318 | **Se adoptan** |
| | Variante de regresión con regularización L2: 10⁻⁴; 10⁻³; 10⁻² | RMSE: 1.8265; 1.9683; 2.3428 (base 1.8266) | Se mantiene sin regularización |

De las pruebas realizadas sobre el modelo de *ranking*, solo tres cambios superan el margen de ruido y se confirman con tres semillas: incorporar la editorial como atributo, entrenar durante diez épocas en lugar de cinco y aplicar una regularización L2 de 10⁻⁵. Ninguna de las demás variantes mejora a la configuración vigente, lo que indica que el modelo no se encuentra subajustado en los ejes explorados. Las pruebas sobre la composición de la torre, la fuente de contenido y la torre del lector se analizan con mayor detalle en el Capítulo 4.

## 3.9. Protocolos y métricas de evaluación

Los modelos se evalúan sobre el período de test mediante dos protocolos, que difieren en el conjunto de candidatos que cada modelo debe ordenar para cada lector.

En el primero, de negativos muestreados, los candidatos de cada lector son los libros con los que interactuó durante el período de evaluación, que constituyen los ítems relevantes, junto con 100 libros del universo elegidos al azar entre los que no puntuó ni en el entrenamiento ni en la evaluación. Este esquema, difundido en la literatura de recomendación neuronal [20], reduce el costo de evaluar y permite repetir la evaluación con distintas semillas. La muestra se genera a partir de una semilla y del identificador del lector, de modo que la lista de candidatos es idéntica para todos los modelos, y se presenta en un orden aleatorio, para que la posición inicial de un libro no influya en el resultado. La mediana es de 109 candidatos por lector. Este protocolo se utiliza tanto en la selección de configuraciones como en la evaluación principal, con tres semillas en validación y cinco en test.

En el segundo protocolo, de catálogo completo, los candidatos de cada lector son todos los libros del universo que no puntuó en el entrenamiento, con una mediana de 48.779 por lector. Este escenario es el más cercano al de un sistema desplegado y el más exigente. Se reporta porque las métricas calculadas con negativos muestreados pueden ordenar a los modelos de forma distinta que las calculadas sobre el catálogo completo [26]. Las métricas que evalúan la composición de las listas se calculan únicamente con este protocolo, ya que un conjunto reducido de candidatos limita artificialmente la variedad de libros que un modelo puede recomendar.

En ambos protocolos, todas las interacciones del lector durante el período de evaluación se consideran relevantes, y de la lista ordenada que produce cada modelo se evalúan las diez primeras posiciones. Para el NDCG, la ganancia de cada libro relevante es su puntuación, de modo que la métrica premia ubicar en las primeras posiciones los libros que el lector efectivamente leyó y, entre ellos, los que mejor valoró [27]. La Tabla 3.9 resume las métricas utilizadas.

::tabla Tabla 3.9. Métricas de evaluación utilizadas. Elaboración propia.
| Métrica | Se calcula sobre | Descripción |
|---|---|---|
| RMSE | Interacciones de test | Raíz del error cuadrático medio entre la puntuación predicha y la observada. Penaliza con mayor peso los errores grandes. Menor es mejor. |
| MAE | Interacciones de test | Error absoluto medio entre la puntuación predicha y la observada. Menor es mejor. |
| NDCG@10 | Ambos protocolos | Ganancia acumulada descontada y normalizada en las diez primeras posiciones, con la puntuación como relevancia. Varía entre 0 y 1. |
| Recall@10 | Ambos protocolos | Fracción de los libros relevantes del lector que aparecen entre los diez primeros. |
| MAP@10 | Negativos muestreados | Promedio de la precisión en cada posición con un acierto, normalizado por el mínimo entre 10 y la cantidad de libros relevantes. |
| MRR | Negativos muestreados | Inverso de la posición del primer libro relevante. |
| *Hit*@10 frío y cálido | Negativos muestreados | Fracción de las interacciones de evaluación sobre libros sin interacciones en el entrenamiento (frío) o con ellas (cálido) cuyo libro aparece entre los diez primeros del lector. |
| Cobertura | Catálogo completo | Fracción del catálogo que aparece en al menos una lista. |
| Gini | Catálogo completo | Concentración de las recomendaciones sobre el catálogo: 0 indica un reparto uniforme y 1, que todas las listas repiten los mismos libros. |
| Novedad | Catálogo completo | Autoinformación media de los libros recomendados, calculada a partir de su frecuencia en el entrenamiento. Un valor mayor indica libros menos populares. |
| Diversidad intra-lista | Catálogo completo | Uno menos la similitud coseno media entre los resúmenes de los libros de cada lista. |
| Serendipia | Catálogo completo | Fracción de la lista compuesta por libros relevantes que el modelo de popularidad no habría recomendado. |

Las métricas de *ranking* se calculan para cada lector y se promedian sobre todos los lectores del período de evaluación. Las excepciones son el *hit* frío y cálido, que se promedian sobre las interacciones, y el RMSE y el MAE, que se calculan sobre todas las interacciones de evaluación.

Las cinco últimas métricas complementan a las de precisión, ya que un sistema puede acertar recomendando siempre los mismos libros populares. La cobertura y la serendipia siguen las definiciones de [28]; para la serendipia, un libro se considera inesperado si no figura en la lista que el modelo de popularidad genera para el mismo lector. La novedad se define como la autoinformación de cada libro recomendado [29], y la diversidad intra-lista mide cuán distintos son entre sí los libros de una misma lista [2], a partir de los *embeddings* de sus resúmenes.

Por último, el RMSE y el MAE solo son comparables entre modelos entrenados para predecir la puntuación. Los modelos entrenados para ordenar producen puntajes fuera de la escala de 1 a 10, y ALS, BPR-MF y EASE no predicen puntuaciones.

## 3.10. Validación estadística

Los resultados de cada modelo están sujetos a dos fuentes de variabilidad: el entrenamiento, en los modelos que dependen de una inicialización aleatoria o de un muestreo de negativos, y la selección de candidatos del protocolo de negativos muestreados. Para tenerlas en cuenta, cada evaluación se repite con varias semillas: cinco en test y tres en validación. Con cada semilla, los modelos estocásticos se vuelven a entrenar y el evaluador genera un nuevo conjunto de negativos; los modelos deterministas se entrenan una única vez y solo varía la evaluación. Los valores reportados corresponden al promedio sobre las semillas. En los modelos neuronales, además, el entrenamiento en CPU con múltiples hilos no es exactamente reproducible: dos ejecuciones con la misma semilla difieren en hasta 0.003 de NDCG@10, lo que origina el margen de ruido utilizado en la sección 3.8.

Para determinar si la diferencia entre dos modelos es significativa, se utiliza el test de rangos con signo de Wilcoxon [30], apareado por lector. Ambos modelos se evalúan sobre los mismos lectores y los mismos candidatos, y el test compara, lector por lector, sus valores de NDCG@10 o de Recall@10. Al tratarse de un test no paramétrico, no requiere suponer que las diferencias siguen una distribución normal, lo que resulta adecuado para métricas acotadas y con distribuciones asimétricas como las de *ranking*. El test se aplica en cada semilla por separado, y se reporta en cuántas de ellas la diferencia resulta significativa con un nivel de 0,05. Para la comparación principal, entre el Two-Tower y ALS, se utilizan diez semillas.

Además de su significancia, la magnitud de cada diferencia se acompaña de un intervalo de confianza del 95%, obtenido por *bootstrap* [31]. Los lectores de test se remuestrean con reposición 10.000 veces y, en cada remuestreo, se calcula la diferencia media entre los dos modelos; el intervalo corresponde a los percentiles 2,5 y 97,5 de esa distribución. El remuestreo se realiza sobre lectores, y no sobre interacciones, porque el lector es la unidad de observación independiente: las interacciones de un mismo lector están correlacionadas entre sí.

En el protocolo de catálogo completo, cuyo costo computacional es considerablemente mayor, la evaluación se realiza con una única semilla, y las comparaciones principales se contrastan con el mismo test de Wilcoxon por lector. La ventana temporal independiente descrita en la sección 3.3 se evalúa con tres semillas.

## 3.11. Herramientas y reproducibilidad

La implementación se realizó en Python 3.12. La extracción de datos utiliza las bibliotecas requests y lxml, y los datos crudos se almacenan en una base SQLite. El procesamiento de los datos se realiza con pandas [32] y NumPy [33], y las operaciones con matrices dispersas y los tests estadísticos, con SciPy [34]. Los modelos se implementan con distintas bibliotecas según su familia, como resume la Tabla 3.10.

::tabla Tabla 3.10. Bibliotecas utilizadas en la implementación de los modelos. Elaboración propia.
| Biblioteca | Versión | Uso |
|---|---|---|
| surprise [35] | 1.1.4 | BaselineOnly, PMF, NMF y SVD |
| implicit [36] | 0.7.2 | ALS y BPR-MF |
| Keras [37], con PyTorch [38] como motor de cálculo | 3.11 y 2.13 | Neural CF y Two-Tower |
| Keras Recommenders [39] | 0.2.1 | Pérdida logística por pares del Two-Tower |
| Sentence Transformers [21] | 6.0 | *Embeddings* de los resúmenes y de las críticas |
| pysentimiento [40] | 0.7.3 | Polaridad de las críticas |
| NumPy y SciPy | 1.26 y 1.13 | Implementación propia de Aleatorio, Popularidad, Item-kNN, User-kNN, EASE y *content-based* |

Todos los experimentos se ejecutaron en una única computadora personal, con un procesador AMD Ryzen 7 5700X3D de 8 núcleos y 16 hilos, 32 GB de memoria y sin GPU.

La implementación se organiza de modo que cada resultado reportado pueda regenerarse. En primer lugar, todos los modelos implementan una interfaz común, con operaciones de entrenamiento, predicción de puntuaciones y ordenamiento de candidatos, de modo que un único módulo de evaluación mide a todos los modelos con el mismo código. En segundo lugar, la configuración final de cada modelo se define en un único archivo, del que la leen todos los experimentos: ningún experimento define hiperparámetros por su cuenta. En tercer lugar, cada tabla y figura de los Capítulos 3 y 4 se genera mediante un programa específico, a partir de los datos procesados y con semillas fijas, y sus resultados se guardan en archivos intermedios.

Por último, un conjunto de 48 pruebas automáticas verifica las propiedades metodológicas de las que dependen los resultados. Entre otras, verifica que los candidatos de evaluación sean los mismos para todos los modelos y no dependan del orden de los datos, que las representaciones construidas a partir de las críticas utilicen solo interacciones de entrenamiento, que los libros que un modelo no puede representar queden al final de su *ranking* y que las implementaciones propias coincidan con sus formulaciones de referencia.

# Capítulo 4 - Resultados - Solución

## 4.1. Comparación general de modelos

En este capítulo se presentan los resultados obtenidos por los diecisiete modelos sobre el conjunto de test, siguiendo la metodología descrita en el Capítulo 3. Salvo que se indique lo contrario, los valores corresponden al protocolo de negativos muestreados y al promedio de cinco semillas, con desvíos estándar del NDCG@10 que se ubican entre 0.001 y 0.006 según el modelo. En esta primera sección se comparan todos los modelos en conjunto, mientras que las secciones siguientes profundizan en los aspectos que surgen de esta comparación.

En la Tabla 4.1 se presentan las métricas de *ranking* de cada modelo, agrupados por familia. En todas ellas, un valor más alto indica un mejor desempeño. Las dos últimas columnas separan el acierto según el libro tenga o no interacciones en el conjunto de entrenamiento, lo que permite analizar por separado el comportamiento de cada modelo frente a los libros nuevos.

::tabla Tabla 4.1. Métricas de *ranking* en test (negativos muestreados, promedio de cinco semillas). En negrita, el mejor valor de cada columna. Elaboración propia.
| Familia | Modelo | NDCG@10 | Recall@10 | MAP@10 | MRR | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|---|---|---|
| Sin personalización | Aleatorio | 0.1184 | 0.0878 | 0.0705 | 0.2577 | 0.0582 | 0.0643 |
|  | Popularidad | 0.4581 | 0.3298 | 0.3814 | 0.6607 | 0.0000 | 0.2310 |
| Vecindad | Item-kNN | 0.5533 | 0.4316 | 0.5025 | 0.7329 | 0.0017 | 0.2896 |
|  | User-kNN | 0.5504 | 0.4301 | 0.4983 | 0.7238 | 0.0017 | 0.2898 |
| Factorización | BaselineOnly | 0.3958 | 0.2982 | 0.3058 | 0.5841 | 0.0017 | 0.2046 |
|  | PMF | 0.1285 | 0.1222 | 0.0647 | 0.2058 | 0.0017 | 0.0847 |
|  | NMF | 0.0975 | 0.0908 | 0.0465 | 0.1709 | 0.0017 | 0.0669 |
|  | SVD | 0.3695 | 0.2787 | 0.2778 | 0.5542 | 0.0017 | 0.1942 |
| *Ranking* implícito | ALS | 0.5756 | 0.4496 | 0.5310 | 0.7475 | 0.0017 | 0.3005 |
|  | BPR-MF | 0.4978 | 0.3729 | 0.4496 | 0.7016 | 0.0017 | 0.2653 |
|  | EASE | 0.5752 | 0.4479 | 0.5329 | 0.7452 | 0.0017 | **0.3017** |
| Neuronales con identificadores | Neural CF (regresión) | 0.4100 | 0.3001 | 0.3256 | 0.6096 | 0.0017 | 0.2103 |
|  | Neural CF (*ranking*) | 0.5203 | 0.4147 | 0.4599 | 0.7018 | 0.0017 | 0.2760 |
| Contenido | *Content-based* | 0.2017 | 0.1583 | 0.1367 | 0.3749 | 0.0720 | 0.1038 |
| Modelo propuesto | Two-Tower (regresión) | 0.2903 | 0.2143 | 0.2033 | 0.4850 | 0.1131 | 0.1183 |
|  | Two-Tower (*ranking*) | 0.6149 | **0.5081** | 0.5732 | 0.7696 | **0.1800** | 0.2678 |
|  | Híbrido conmutado | **0.6179** | 0.5067 | **0.5733** | **0.7726** | 0.1382 | 0.2792 |

Se puede observar que el híbrido conmutado y el Two-Tower obtienen los mejores resultados en casi todas las métricas, ocupando los dos primeros lugares en NDCG@10 con 0.6179 y 0.6149, respectivamente. En particular, el Two-Tower supera a ALS, el modelo de referencia con mayor NDCG@10, por 0.039 en esa métrica y por 0.058 en Recall@10, siendo además el modelo con mayor Recall@10 de toda la comparación. Las métricas MAP@10 y MRR producen prácticamente el mismo orden, ya que las únicas inversiones se dan entre modelos con valores muy cercanos, como ALS y EASE, o entre los que se ubican en el nivel del azar.

En cuanto a los modelos de referencia, ALS y EASE obtienen los mejores resultados, con valores prácticamente idénticos. Les siguen los métodos de vecindad y, luego, la versión de *ranking* de Neural CF y BPR-MF, que también aprenden a ordenar a partir de identificadores. Por otro lado, el modelo de popularidad, que recomienda la misma lista a todos los lectores, supera a todos los modelos entrenados para predecir la puntuación. Entre estos últimos, PMF y NMF obtienen resultados similares a los del modelo aleatorio, lo que indica que su ordenamiento prácticamente no aporta información. Por último, el modelo *content-based*, que utiliza únicamente el resumen de los libros, no alcanza la mitad del valor obtenido por la popularidad.

Este resultado coincide con lo reportado en la literatura, donde se observa que predecir con precisión la puntuación no garantiza un buen ordenamiento [41]. Los modelos de predicción ordenan los candidatos según la puntuación estimada, y esa estimación resulta poco confiable en los libros con una sola puntuación, que representan casi la mitad del catálogo (sección 3.1). En el caso de PMF, que no incluye sesgos, estos libros reciben predicciones extremas, incluso fuera de la escala de 1 a 10, y pasan a ocupar los primeros lugares de las listas. De hecho, para el lector mediano, al menos la mitad de los cien libros con mayor puntuación predicha tiene una única puntuación en el entrenamiento.

La Tabla 4.2 muestra el mismo fenómeno desde la perspectiva de la predicción de puntuaciones. En ella se presentan el RMSE y el MAE de los modelos que predicen la puntuación, donde un valor más bajo indica un mejor desempeño. BaselineOnly, que no modela la interacción entre lector y libro, obtiene el menor error, aunque ocupa el undécimo lugar en NDCG@10.

::tabla Tabla 4.2. Error de predicción de puntuaciones en test (promedio de cinco semillas), de menor a mayor RMSE. En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | RMSE | MAE |
|---|---|---|
| BaselineOnly | **2.1791** | **1.5137** |
| SVD | 2.1950 | 1.5206 |
| Two-Tower (regresión) | 2.2333 | 1.5494 |
| Popularidad | 2.2363 | 1.5828 |
| *Content-based* | 2.2388 | 1.5697 |
| Neural CF (regresión) | 2.2407 | 1.5681 |
| Item-kNN | 2.2870 | 1.6044 |
| PMF | 2.2957 | 1.6195 |
| NMF | 2.2987 | 1.6321 |
| Aleatorio | 2.3226 | 1.6642 |
| User-kNN | 2.3568 | 1.6801 |

Las diferencias de error entre los modelos resultan reducidas, ya que el mejor de ellos mejora en apenas un 6,2% el RMSE del modelo aleatorio, que predice siempre la media global, mientras que User-kNN ni siquiera logra mejorarlo. La tabla no incluye a ALS, BPR-MF y EASE, que no predicen puntuaciones, ni al híbrido conmutado, que delega esta tarea en SVD. Tampoco incluye a las versiones de *ranking* de Neural CF y del Two-Tower, cuya salida es un puntaje que no se encuentra en la escala de las puntuaciones, lo que eleva su RMSE por encima de 5.

Sin embargo, una transformación lineal de la salida del Two-Tower, que no modifica ninguna posición del *ranking*, reduce su RMSE a 2.31 (Anexo B). Esto indica que la mayor parte de ese error se debe a la escala, mientras que la diferencia restante con SVD refleja que ordenar bien no implica estimar con precisión el valor de la puntuación.

Respecto del historial de los libros, las dos últimas columnas de la Tabla 4.1 muestran comportamientos muy distintos entre los modelos. Los modelos basados exclusivamente en identificadores ubican al final de la lista a los libros sin interacciones en el entrenamiento, por lo que su acierto en ese segmento es prácticamente nulo. El pequeño valor que obtienen proviene de los 14 lectores de test (1,6%) que tampoco tienen historial, ya que estos modelos no pueden puntuar sus candidatos y los dejan en orden aleatorio. Por su parte, el modelo de popularidad, que ordena igual a todos los lectores, no acierta ningún libro sin historial.

Solo los modelos que utilizan contenido superan al azar en este segmento. Entre ellos, el Two-Tower obtiene el mejor resultado, con un acierto de 0.1800, dos veces y media superior al del modelo *content-based*, que a su vez apenas supera al modelo aleatorio. En los libros con historial, en cambio, la relación se invierte, ya que EASE y ALS superan al Two-Tower.

La Figura 4.1 resume este compromiso. Los modelos basados en identificadores se alinean sobre el eje horizontal, ya que no recomiendan libros sin historial y solo se diferencian por su acierto en los libros con historial. A diferencia de ellos, el Two-Tower y el híbrido conmutado son los únicos que combinan un acierto alto en ambos segmentos. Entre estos dos, el híbrido gana acierto en los libros con historial a costa de parte del acierto en los libros nuevos, por lo que ningún modelo obtiene el mejor resultado en ambos segmentos a la vez. Este comportamiento se analiza en detalle en las secciones 4.4 y 4.7.

::figura ../informes/figuras/figura_4_1_dispersion.png | Figura 4.1. Acierto en libros sin historial (*hit*@10 frío) frente a libros con historial (*hit*@10 cálido), en test (promedio de cinco semillas). Elaboración propia.

## 4.2. Resultados en validación

La partición de validación es la que se utiliza para seleccionar las configuraciones de todos los modelos (sección 3.8). Con el objetivo de presentar ambas etapas del protocolo bajo un mismo criterio, los diecisiete modelos se evalúan también sobre esta partición con su configuración final, promediando tres semillas. En la Tabla 4.3 se presenta el NDCG@10 obtenido, separado según el lector tenga o no historial en el conjunto de ajuste, junto con el valor de test de cada modelo.

::tabla Tabla 4.3. NDCG@10 en validación (promedio de tres semillas), sobre todos los lectores y separado según el lector tenga o no historial en el conjunto de ajuste, junto con el NDCG@10 en test (Tabla 4.1). Entre paréntesis, el puesto del modelo en la columna. En negrita, el mejor valor de cada columna. Elaboración propia.
| Familia | Modelo | Validación, todos los lectores | Validación, sin historial | Validación, con historial | Test |
|---|---|---|---|---|---|
| Sin personalización | Aleatorio | 0.1136 (16) | 0.0903 | 0.1269 (16) | 0.1184 (16) |
|  | Popularidad | **0.4385** (1) | **0.3771** | 0.4738 (9) | 0.4581 (9) |
| Vecindad | Item-kNN | 0.3829 (7) | 0.0861 | 0.5534 (6) | 0.5533 (5) |
|  | User-kNN | 0.3903 (6) | 0.0861 | 0.5649 (5) | 0.5504 (6) |
| Factorización | BaselineOnly | 0.2931 (11) | 0.0861 | 0.4120 (11) | 0.3958 (11) |
|  | PMF | 0.1208 (15) | 0.0861 | 0.1407 (15) | 0.1285 (15) |
|  | NMF | 0.0967 (17) | 0.0861 | 0.1028 (17) | 0.0975 (17) |
|  | SVD | 0.2758 (12) | 0.0861 | 0.3848 (12) | 0.3695 (12) |
| *Ranking* implícito | ALS | 0.4041 (4) | 0.0861 | 0.5867 (3) | 0.5756 (3) |
|  | BPR-MF | 0.3527 (9) | 0.0861 | 0.5058 (8) | 0.4978 (8) |
|  | EASE | 0.3982 (5) | 0.0861 | 0.5774 (4) | 0.5752 (4) |
| Neuronales con identificadores | Neural CF (regresión) | 0.3009 (10) | 0.0861 | 0.4242 (10) | 0.4100 (10) |
|  | Neural CF (*ranking*) | 0.3656 (8) | 0.0861 | 0.5262 (7) | 0.5203 (7) |
| Contenido | *Content-based* | 0.1725 (14) | 0.0879 | 0.2210 (14) | 0.2017 (14) |
| Modelo propuesto | Two-Tower (regresión) | 0.2241 (13) | 0.0861 | 0.3033 (13) | 0.2903 (13) |
|  | Two-Tower (*ranking*) | 0.4239 (3) | 0.0861 | 0.6179 (2) | 0.6149 (2) |
|  | Híbrido conmutado | 0.4285 (2) | 0.0861 | **0.6252** (1) | **0.6179** (1) |

Los resultados muestran que los valores de validación son sistemáticamente menores que los de test. El NDCG@10 del Two-Tower, por ejemplo, desciende de 0.6149 en test a 0.4239 en validación. Sin embargo, esta diferencia no refleja un deterioro de los modelos, sino una población de lectores distinta.

En validación, el 36,5% de los 1.738 lectores no tiene interacciones en el conjunto de ajuste, frente al 1,6% de los 878 lectores de test (sección 3.3). Se trata de los 634 lectores que registran su primera puntuación en 2023 o 2024, mientras que a partir de 2025 solo se incorporan 14. Además, los lectores de validación cuentan con un historial más corto, con una mediana de 16 puntuaciones previas frente a 88,5 en test.

Como se mencionó en la sección 4.1, los modelos personalizados no pueden representar a un lector sin historial y dejan sus candidatos en orden aleatorio. En validación, esta situación alcanza a más de un tercio de los lectores, lo que explica que el modelo de popularidad, que no depende del historial del lector, ocupe el primer lugar de la tabla. En los lectores sin historial, la popularidad obtiene un NDCG@10 de 0.3771, mientras que ninguno de los demás modelos supera 0.091.

En cambio, al considerar únicamente a los lectores con historial, la comparación reproduce el orden de test. Quince de los diecisiete modelos ocupan el mismo puesto en ambas particiones, y solo Item-kNN y User-kNN intercambian sus posiciones. El híbrido conmutado y el Two-Tower vuelven a encabezar la tabla, seguidos por ALS y EASE, mientras que la popularidad desciende al noveno lugar, al igual que en test. Los valores absolutos también resultan similares, ya que en todos los modelos el NDCG@10 de los lectores con historial supera al de test en menos de 0.02. En consecuencia, la diferencia entre ambas particiones proviene casi por completo de los lectores sin historial.

Por otro lado, en lo que respecta a los libros, ambas particiones resultan comparables. Los libros sin historial concentran el 23,7% de las interacciones de validación y el 23,8% de las de test, y en las dos particiones el Two-Tower obtiene el mayor acierto en ese segmento, con 0.1564 en validación y 0.1800 en test, seguido por el híbrido conmutado. Los modelos basados en identificadores, por su parte, alcanzan en validación un acierto de 0.0114, mayor que en test. Este valor se explica por el mismo motivo descrito en la sección 4.1, ya que sus aciertos provienen de los lectores sin historial, cuyas listas quedan en orden aleatorio.

Por último, cabe destacar que esta composición no sesga la selección de configuraciones. Para una semilla dada, un lector sin historial recibe la misma lista con cualquier configuración de un modelo personalizado, por lo que aporta el mismo valor a todas las variantes comparadas. De este modo, las diferencias medidas sobre todos los lectores equivalen al 63,5% de las que se observan sobre los lectores con historial. La ventaja del Two-Tower sobre ALS, por ejemplo, es de 0.020 sobre todos los lectores de validación y de 0.031 sobre los que tienen historial.

El ruido entre ejecuciones también proviene únicamente de los lectores con historial, por lo que se atenúa en la misma proporción y la relación entre ambos, que es la que determina la adopción de un cambio (sección 3.8), se conserva. A esto se suma que todas las características adoptadas en el modelo propuesto describen al libro y no al lector, y en ese eje la proporción de *cold-start* es la misma en ambas particiones.

## 4.3. El Two-Tower frente a los modelos de referencia

En esta sección se analiza si la ventaja del Two-Tower sobre los modelos de referencia es estadísticamente significativa y de qué factores depende. La comparación principal se realiza contra ALS, el modelo de referencia con mayor NDCG@10 en test, siguiendo el procedimiento descrito en la sección 3.10. Para ello, ambos modelos se entrenan y evalúan con diez semillas, y en cada una de ellas se aplica el test de Wilcoxon por lector.

En la Tabla 4.4 se presentan los resultados obtenidos con cada semilla. Se puede observar que el Two-Tower supera a ALS en las diez, con diferencias que van de 0.031 a 0.046 en NDCG@10 y de 0.051 a 0.070 en Recall@10. En todos los casos, el test de Wilcoxon arroja un p-valor menor a 0,001 en ambas métricas, por lo que la ventaja no depende de la semilla utilizada ni de la muestra de negativos de cada evaluación.

::tabla Tabla 4.4. NDCG@10 y Recall@10 de ALS y del Two-Tower en test, para cada una de las diez semillas. En todas ellas, el test de Wilcoxon por lector arroja un p-valor menor a 0,001 en ambas métricas. Elaboración propia.
| Semilla | NDCG@10 ALS | NDCG@10 Two-Tower | Diferencia | Recall@10 ALS | Recall@10 Two-Tower | Diferencia |
|---|---|---|---|---|---|---|
| 42 | 0.5777 | 0.6097 | +0.0320 | 0.4503 | 0.5017 | +0.0514 |
| 1 | 0.5758 | 0.6072 | +0.0314 | 0.4474 | 0.5039 | +0.0565 |
| 2 | 0.5744 | 0.6179 | +0.0435 | 0.4503 | 0.5091 | +0.0589 |
| 3 | 0.5746 | 0.6184 | +0.0439 | 0.4461 | 0.5071 | +0.0610 |
| 4 | 0.5756 | 0.6213 | +0.0457 | 0.4542 | 0.5186 | +0.0644 |
| 5 | 0.5758 | 0.6175 | +0.0417 | 0.4496 | 0.5130 | +0.0633 |
| 6 | 0.5719 | 0.6145 | +0.0426 | 0.4429 | 0.5130 | +0.0700 |
| 7 | 0.5793 | 0.6174 | +0.0381 | 0.4509 | 0.5081 | +0.0572 |
| 8 | 0.5742 | 0.6081 | +0.0339 | 0.4476 | 0.5024 | +0.0549 |
| 9 | 0.5797 | 0.6155 | +0.0359 | 0.4503 | 0.5174 | +0.0671 |
| **Promedio** | **0.5759** | **0.6148** | **+0.0389** | **0.4489** | **0.5094** | **+0.0605** |

Además de su significancia, interesa conocer la magnitud de la diferencia. El intervalo de confianza del 95% obtenido por *bootstrap* sobre los lectores, para la semilla 42, ubica la ventaja del Two-Tower en NDCG@10 entre 0.018 y 0.046, mientras que en Recall@10 la ubica entre 0.036 y 0.068. Ninguno de los dos intervalos incluye el cero, lo que confirma que la diferencia es positiva aun considerando la variabilidad entre lectores.

Sin embargo, la ventaja del Two-Tower no es uniforme entre los libros. En las diez semillas, el Two-Tower obtiene un acierto muy superior en los libros sin historial, mientras que ALS acierta más en los libros con historial. La ventaja global se explica, por lo tanto, por la capacidad del Two-Tower de recomendar libros nuevos, que compensa con creces su menor acierto en el resto del catálogo. Este comportamiento se analiza en detalle en la sección 4.4.

Por otro lado, la comparación entre las dos variantes del Two-Tower permite distinguir el efecto del objetivo de entrenamiento del de la arquitectura. Ambas variantes comparten la arquitectura y las características del libro, y solo difieren en la función de pérdida y en la regularización, que se ajusta por separado para cada una. Aun así, la variante entrenada para predecir la puntuación obtiene menos de la mitad del NDCG@10 de la entrenada para ordenar, y queda incluso por debajo de la popularidad (Tabla 4.1). Neural CF presenta el mismo comportamiento, aunque con una brecha menor entre sus dos variantes. En consecuencia, el objetivo de entrenamiento resulta más determinante que la arquitectura, ya que con un objetivo de regresión ni siquiera el contenido del libro permite al Two-Tower superar a los modelos de *ranking* basados únicamente en identificadores.

Por último, BPR-MF optimiza una pérdida de *ranking* por pares análoga a la del Two-Tower, pero a partir de identificadores únicamente, y obtiene un NDCG@10 considerablemente menor. Esta diferencia constituye una primera aproximación al aporte del contenido, que la sección 4.6 mide de forma directa al eliminarlo de la propia arquitectura del Two-Tower.

# Capítulo 7 - Bibliografía

[1] C. C. Aggarwal, Recommender Systems: The Textbook. Cham, Suiza: Springer, 2016.

[2] C.-N. Ziegler, S. M. McNee, J. A. Konstan, y G. Lausen, “Improving recommendation lists through topic diversification,” en Proc. 14th Int. Conf. World Wide Web (WWW), Chiba, Japón, 2005, pp. 22–32.

[3] M. Wan y J. McAuley, “Item recommendation on monotonic behavior chains,” en Proc. 12th ACM Conf. Recommender Systems (RecSys), Vancouver, Canadá, 2018, pp. 86–94.

[4] A. I. Schein, A. Popescul, L. H. Ungar, y D. M. Pennock, “Methods and metrics for cold-start recommendations,” en Proc. 25th Annual Int. ACM SIGIR Conf. Research and Development in Information Retrieval, Tampere, Finlandia, 2002, pp. 253–260.

[5] P. Covington, J. Adams, y E. Sargin, “Deep neural networks for YouTube recommendations,” en Proc. 10th ACM Conf. Recommender Systems (RecSys), Boston, MA, EE. UU., 2016, pp. 191–198.

[6] X. Yi, J. Yang, L. Hong, D. Z. Cheng, L. Heldt, A. Kumthekar, Z. Zhao, L. Wei, y E. Chi, “Sampling-bias-corrected neural modeling for large corpus item recommendations,” en Proc. 13th ACM Conf. Recommender Systems (RecSys), Copenhague, Dinamarca, 2019, pp. 269–277.

[7] M. Ferrari Dacrema, P. Cremonesi, y D. Jannach, “Are we really making much progress? A worrying analysis of recent neural recommendation approaches,” en Proc. 13th ACM Conf. Recommender Systems (RecSys), Copenhague, Dinamarca, 2019, pp. 101–109.

[8] Ley N.º 25.326 de Protección de los Datos Personales, Boletín Oficial de la República Argentina, 2 nov. 2000.

[9] A. Narayanan y V. Shmatikov, “Robust de-anonymization of large sparse datasets,” en Proc. 2008 IEEE Symp. Security and Privacy (SP), Oakland, CA, EE. UU., 2008, pp. 111–125.

[10] P. G. Campos, F. Díez, y I. Cantador, “Time-aware recommender systems: A comprehensive survey and analysis of existing evaluation protocols,” User Modeling and User-Adapted Interaction, vol. 24, no. 1–2, pp. 67–119, 2014.

[11] B. Sarwar, G. Karypis, J. Konstan, y J. Riedl, “Item-based collaborative filtering recommendation algorithms,” en Proc. 10th Int. Conf. World Wide Web (WWW), Hong Kong, China, 2001, pp. 285–295.

[12] J. L. Herlocker, J. A. Konstan, A. Borchers, y J. Riedl, “An algorithmic framework for performing collaborative filtering,” en Proc. 22nd Annual Int. ACM SIGIR Conf. Research and Development in Information Retrieval, Berkeley, CA, EE. UU., 1999, pp. 230–237.

[13] Y. Koren, “Factor in the neighbors: Scalable and accurate collaborative filtering,” ACM Transactions on Knowledge Discovery from Data, vol. 4, no. 1, pp. 1–24, 2010.

[14] R. Salakhutdinov y A. Mnih, “Probabilistic matrix factorization,” en Advances in Neural Information Processing Systems 20 (NIPS), Vancouver, Canadá, 2008, pp. 1257–1264.

[15] X. Luo, M. Zhou, Y. Xia, y Q. Zhu, “An efficient non-negative matrix-factorization-based approach to collaborative filtering for recommender systems,” IEEE Transactions on Industrial Informatics, vol. 10, no. 2, pp. 1273–1284, 2014.

[16] Y. Koren, R. Bell, y C. Volinsky, “Matrix factorization techniques for recommender systems,” Computer, vol. 42, no. 8, pp. 30–37, 2009.

[17] Y. Hu, Y. Koren, y C. Volinsky, “Collaborative filtering for implicit feedback datasets,” en Proc. 8th IEEE Int. Conf. Data Mining (ICDM), Pisa, Italia, 2008, pp. 263–272.

[18] S. Rendle, C. Freudenthaler, Z. Gantner, y L. Schmidt-Thieme, “BPR: Bayesian personalized ranking from implicit feedback,” en Proc. 25th Conf. Uncertainty in Artificial Intelligence (UAI), Montreal, Canadá, 2009, pp. 452–461.

[19] H. Steck, “Embarrassingly shallow autoencoders for sparse data,” en Proc. World Wide Web Conf. (WWW), San Francisco, CA, EE. UU., 2019, pp. 3251–3257.

[20] X. He, L. Liao, H. Zhang, L. Nie, X. Hu, y T.-S. Chua, “Neural collaborative filtering,” en Proc. 26th Int. Conf. World Wide Web (WWW), Perth, Australia, 2017, pp. 173–182.

[21] N. Reimers e I. Gurevych, “Sentence-BERT: Sentence embeddings using siamese BERT-networks,” en Proc. 2019 Conf. Empirical Methods in Natural Language Processing (EMNLP), Hong Kong, China, 2019, pp. 3982–3992.

[22] N. Reimers e I. Gurevych, “Making monolingual sentence embeddings multilingual using knowledge distillation,” en Proc. 2020 Conf. Empirical Methods in Natural Language Processing (EMNLP), 2020, pp. 4512–4525.

[23] M. Volkovs, G. Yu, y T. Poutanen, “DropoutNet: Addressing cold start in recommender systems,” en Advances in Neural Information Processing Systems 30 (NIPS), Long Beach, CA, EE. UU., 2017.

[24] D. P. Kingma y J. Ba, “Adam: A method for stochastic optimization,” en Proc. 3rd Int. Conf. Learning Representations (ICLR), San Diego, CA, EE. UU., 2015.

[25] R. Burke, “Hybrid recommender systems: Survey and experiments,” User Modeling and User-Adapted Interaction, vol. 12, no. 4, pp. 331–370, 2002.

[26] W. Krichene y S. Rendle, “On sampled metrics for item recommendation,” en Proc. 26th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining (KDD), 2020, pp. 1748–1757.

[27] K. Järvelin y J. Kekäläinen, “Cumulated gain-based evaluation of IR techniques,” ACM Transactions on Information Systems, vol. 20, no. 4, pp. 422–446, 2002.

[28] M. Ge, C. Delgado-Battenfeld, y D. Jannach, “Beyond accuracy: Evaluating recommender systems by coverage and serendipity,” en Proc. 4th ACM Conf. Recommender Systems (RecSys), Barcelona, España, 2010, pp. 257–260.

[29] T. Zhou, Z. Kuscsik, J.-G. Liu, M. Medo, J. R. Wakeling, y Y.-C. Zhang, “Solving the apparent diversity-accuracy dilemma of recommender systems,” Proceedings of the National Academy of Sciences, vol. 107, no. 10, pp. 4511–4515, 2010.

[30] F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.

[31] B. Efron y R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, EE. UU.: Chapman & Hall, 1993.

[32] W. McKinney, “Data structures for statistical computing in Python,” en Proc. 9th Python in Science Conf. (SciPy), Austin, TX, EE. UU., 2010, pp. 56–61.

[33] C. R. Harris, K. J. Millman, S. J. van der Walt et al., “Array programming with NumPy,” Nature, vol. 585, no. 7825, pp. 357–362, 2020.

[34] P. Virtanen, R. Gommers, T. E. Oliphant et al., “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” Nature Methods, vol. 17, pp. 261–272, 2020.

[35] N. Hug, “Surprise: A Python library for recommender systems,” Journal of Open Source Software, vol. 5, no. 52, p. 2174, 2020.

[36] B. Frederickson, “Implicit: Fast Python collaborative filtering for implicit datasets,” 2017. [En línea]. Disponible: https://github.com/benfred/implicit

[37] F. Chollet et al., “Keras,” 2015. [En línea]. Disponible: https://keras.io

[38] A. Paszke, S. Gross, F. Massa et al., “PyTorch: An imperative style, high-performance deep learning library,” en Advances in Neural Information Processing Systems 32 (NeurIPS), Vancouver, Canadá, 2019, pp. 8024–8035.

[39] Keras Team, “Keras Recommenders,” 2025. [En línea]. Disponible: https://github.com/keras-team/keras-rs

[40] J. M. Pérez, M. Rajngewerc, J. C. Giudici, D. A. Furman, F. Luque, L. Alonso Alemany, y M. V. Martínez, “pysentimiento: A Python toolkit for opinion mining and social NLP tasks,” arXiv:2106.09462, 2021.

[41] P. Cremonesi, Y. Koren, y R. Turrin, “Performance of recommender algorithms on top-N recommendation tasks,” en Proc. 4th ACM Conf. Recommender Systems (RecSys), Barcelona, España, 2010, pp. 39–46.
