::nota Borrador de respaldo, con los números anteriores a la re-corrida v10 del 2026-11-09 y sin las ediciones que Matt hizo en su documento. La versión vigente es el documento de Word de Matt; tesis/armar_docx.py arma un Word de respaldo desde este archivo.

# Resumen

Las plataformas de lectura ofrecen catálogos de cientos de miles de libros, a los que cada año se suman miles de novedades, por lo que los lectores dependen de sistemas de recomendación para encontrar qué leer. Sin embargo, los métodos colaborativos, que aprenden solo de las interacciones, no pueden recomendar los libros que todavía no recibieron puntuaciones, que son justamente los que más necesitan visibilidad.

Esta tesis propone un modelo Two-Tower que combina la señal colaborativa con el contenido de cada libro, formado por su resumen, su género, su autor y su editorial, y que durante el entrenamiento aprende a funcionar, en algunos casos, sin el identificador del libro, de modo que puede representar también a los libros nuevos.

Para evaluarlo, se construye un conjunto de datos propio a partir de quelibroleo.com, una comunidad de lectura en español, con cerca de medio millón de puntuaciones y más de cien mil críticas de más de diez mil lectores. Sobre estos datos, el modelo se compara con catorce modelos de referencia, ajustados con el mismo procedimiento y evaluados con una separación temporal estricta, bajo dos protocolos, con negativos muestreados y sobre el catálogo completo, y con validación estadística por lector.

Los resultados muestran que el Two-Tower compite con los enfoques clásicos en la precisión global, ya que con negativos muestreados supera a ALS, el mejor modelo de referencia, en las diez semillas evaluadas, aunque en el catálogo completo no se distingue de él. En los libros sin historial, en cambio, obtiene el mayor acierto de todos los modelos, mientras que los basados solo en identificadores no pueden recomendarlos. Las ablaciones indican que esta capacidad proviene principalmente del autor y de la editorial, que vinculan cada libro nuevo con libros ya conocidos, y no del texto del resumen. Por otro lado, las críticas de los lectores no ayudan a los libros nuevos, que tampoco las tienen.

Además, la señal colaborativa y el contenido son complementarios según el historial de cada libro, y un híbrido conmutado que asigna cada libro a ALS o al Two-Tower según ese historial es el único modelo que supera a ALS de forma significativa en ambos protocolos. Por último, el orden de los modelos cambia bastante entre los dos protocolos, por lo que las conclusiones deben contrastarse con más de uno. En conjunto, los resultados indican que el contenido permite recomendar los libros nuevos que los métodos colaborativos no alcanzan, y que combinarlo con ALS mediante el híbrido conmutado es la alternativa más robusta para hacerlo sin resignar precisión en el resto del catálogo.

**Palabras clave:** sistemas de recomendación, recomendación de libros, Two-Tower, *cold-start*, filtrado colaborativo, protocolos de evaluación.

# Abstract

Reading platforms offer catalogs of hundreds of thousands of books, with thousands of new titles added every year, so readers rely on recommender systems to decide what to read. However, collaborative methods, which learn only from interactions, cannot recommend books that have not yet received any ratings, which are precisely the ones that most need visibility.

This thesis proposes a Two-Tower model that combines the collaborative signal with the content of each book, namely its synopsis, genre, author and publisher, and that learns during training to work, in some cases, without the book identifier, so that it can also represent new books.

To evaluate it, a dataset is built from quelibroleo.com, a Spanish-language reading community, with nearly half a million ratings and more than one hundred thousand reviews from over ten thousand readers. On these data, the model is compared with fourteen baseline models, tuned with the same procedure and evaluated under a strict temporal split, under two protocols, one with sampled negatives and one over the full catalog, and with statistical tests paired by reader.

The results show that the Two-Tower is competitive with classical approaches in overall accuracy: with sampled negatives it outperforms ALS, the strongest baseline, in all ten evaluated seeds, although on the full catalog it is not significantly different from it. On books without history, in contrast, it achieves the highest hit rate of all models, whereas models based only on identifiers cannot recommend them. Ablations indicate that this ability comes mainly from the author and the publisher, which link each new book to already known books, rather than from the synopsis text. Reader reviews, on the other hand, do not help new books, since new books have none.

Furthermore, the collaborative signal and content are complementary depending on each book's history, and a switching hybrid that assigns each book to ALS or to the Two-Tower according to that history is the only model that significantly outperforms ALS under both protocols. Finally, the ordering of the models changes considerably between the two protocols, so conclusions should be checked against more than one. Overall, the results indicate that content makes it possible to recommend new books that collaborative methods cannot reach, and that combining it with ALS through the switching hybrid is the most robust way to do so without sacrificing accuracy on the rest of the catalog.

**Keywords:** recommender systems, book recommendation, Two-Tower, cold-start, collaborative filtering, evaluation protocols.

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

# Capítulo 2 - Estado de la Cuestión

## 2.1. Sistemas de recomendación

Los sistemas de recomendación son herramientas de filtrado de información cuyo objetivo es sugerir a cada usuario los ítems que le resultarán de mayor interés, dentro de catálogos demasiado extensos para ser explorados de forma manual [1]. Plataformas de comercio electrónico, servicios de *streaming* y comunidades de lectura los utilizan para personalizar la experiencia de sus usuarios y facilitar el descubrimiento de productos que, de otra forma, pasarían desapercibidos.

En términos generales, el problema consiste en estimar la preferencia de un usuario por los ítems con los que todavía no interactuó, a partir de su comportamiento pasado, del comportamiento de otros usuarios y de las características de los propios ítems [8]. Según la fuente de información que emplean, los métodos se agrupan en dos grandes familias. Por un lado, los enfoques colaborativos explotan los patrones de interacción entre usuarios e ítems, sin necesidad de conocer las características de estos últimos. Por otro lado, los enfoques basados en contenido recurren a los atributos descriptivos de los ítems para recomendar elementos similares a los que el usuario ya valoró. Los sistemas híbridos, por su parte, combinan ambas fuentes para compensar las limitaciones de cada una.

La información de preferencia puede presentarse de dos formas. El *feedback* explícito corresponde a valoraciones expresadas directamente por el usuario, como una puntuación en una escala numérica, mientras que el *feedback* implícito se infiere del comportamiento observado, como una compra, una reproducción o el registro de una lectura [9]. Este último resulta más abundante, pero carece de señales negativas, ya que la ausencia de una interacción no permite distinguir entre el desinterés y el desconocimiento del ítem.

A su vez, la tarea de recomendación admite dos formulaciones. En la predicción de *rating*, el objetivo es estimar el valor que un usuario asignaría a un ítem, y el desempeño se mide con métricas de error como el RMSE o el MAE. En la recomendación *top-N*, en cambio, el objetivo es ordenar el catálogo para presentar al usuario una lista breve de ítems relevantes, y el desempeño se mide con métricas de *ranking*. Ambas formulaciones no son equivalentes, ya que un modelo que predice con precisión los *ratings* no necesariamente produce buenas listas de recomendación [10].

Por último, los datos de interacción presentan una dispersión extrema. Cada usuario interactúa con una fracción ínfima del catálogo, por lo que la gran mayoría de las celdas de la matriz usuario–ítem se encuentran vacías. A esto se suma una distribución de cola larga (*long tail*), en la que unos pocos ítems concentran la mayor parte de las interacciones y la mayoría recibe muy pocas [11]. Ambas características condicionan el diseño de los métodos que se presentan en las secciones siguientes y se manifiestan con particular intensidad en el dominio de los libros (sección 3.1).

## 2.2. Filtrado colaborativo basado en vecindad

El filtrado colaborativo es la familia de métodos con mayor trayectoria en el área. Sus primeros exponentes, como Tapestry [12] y GroupLens [13], partían de una idea simple: un usuario tenderá a valorar un ítem de forma similar a como lo hicieron otros usuarios con gustos parecidos. A diferencia de los enfoques basados en contenido, estos métodos no requieren ninguna descripción de los ítems, ya que toda la información proviene de las interacciones registradas.

Los métodos basados en vecindad implementan esta idea de forma directa, a partir de medidas de similitud calculadas sobre la matriz de interacciones. En la variante basada en usuarios, la preferencia de un usuario por un ítem se estima a partir de las valoraciones de los usuarios más similares a él [14]. En la variante basada en ítems, en cambio, se estima a partir de la similitud entre ese ítem y los que el usuario ya valoró [15]. Esta última suele resultar más estable y escalable, ya que las relaciones entre ítems cambian más lentamente que las preferencias de los usuarios y pueden calcularse por adelantado.

La principal fortaleza de estos métodos es su simplicidad, que facilita su implementación y permite explicar cada recomendación a partir de los vecinos que la originan. Sin embargo, su desempeño depende de que existan suficientes coincidencias entre usuarios o ítems para estimar similitudes confiables, lo que se dificulta en matrices muy dispersas. Por este motivo, las formulaciones habituales incorporan un término de contracción que penaliza las similitudes calculadas sobre pocas coincidencias [16].

En el marco de esta tesis, los métodos de vecindad conservan una relevancia particular. Trabajos recientes muestran que, cuando se ajustan con el mismo cuidado que los modelos neuronales, siguen siendo competitivos frente a propuestas mucho más complejas [7], por lo que constituyen una referencia ineludible en cualquier comparación. Al mismo tiempo, comparten con el resto de los métodos colaborativos una limitación estructural, ya que un ítem sin interacciones no tiene vecinos y, por lo tanto, no puede ser recomendado.

## 2.3. Factorización de matrices

Los modelos de factores latentes abordan la dispersión de los datos desde otra perspectiva. En lugar de comparar usuarios o ítems de forma directa, representan a ambos mediante vectores de baja dimensión, de modo que la afinidad entre un usuario y un ítem se estima como el producto interno de sus vectores [17]. Cada dimensión de este espacio latente puede interpretarse como un factor que resume algún aspecto de las preferencias, como el género o el tono de un libro, aunque estos factores se aprenden de forma automática a partir de las interacciones y no necesariamente tienen una interpretación explícita.

Esta familia de modelos adquirió notoriedad a partir del Netflix Prize, una competencia en la que la factorización de matrices obtuvo los mejores resultados en la predicción de *ratings* [17]. Sobre la formulación básica se desarrollaron distintas variantes. Algunas incorporan sesgos propios de cada usuario y de cada ítem, que capturan la tendencia de ciertos usuarios a puntuar más alto y de ciertos ítems a recibir mejores valoraciones [16]. Otras plantean la factorización desde un enfoque probabilístico [18] o restringen los factores a valores no negativos para facilitar su interpretación [19].

En su formulación clásica, estos modelos se entrenan para minimizar el error de predicción sobre las puntuaciones observadas. Este objetivo resulta natural cuando la tarea consiste en estimar *ratings*, pero no garantiza un buen ordenamiento de los ítems, ya que el entrenamiento solo considera los pares observados y no aprende a distinguir los ítems que el usuario prefiere de los que nunca consideró [10]. Esta limitación motivó el desarrollo de los modelos de *ranking* para *feedback* implícito que se describen en la sección siguiente.

Por otro lado, la factorización de matrices hereda la limitación de los métodos colaborativos frente a los ítems nuevos. El vector de cada ítem se aprende exclusivamente a partir de sus interacciones, por lo que un ítem sin historial carece de una representación útil, mientras que los ítems con muy pocas interacciones reciben estimaciones poco confiables.

## 2.4. *Ranking* a partir de *feedback* implícito

Cuando las preferencias se observan a través de interacciones, como compras, reproducciones o lecturas registradas, el problema de recomendación se reformula como un problema de *ranking*. En este escenario solo se dispone de ejemplos positivos, y el objetivo pasa a ser ordenar los ítems de modo que aquellos con los que el usuario interactuará aparezcan en las primeras posiciones.

Uno de los primeros enfoques en esta dirección es ALS, que adapta la factorización de matrices al *feedback* implícito considerando todos los pares usuario–ítem, incluidos los no observados [9]. Cada interacción se interpreta como una preferencia positiva acompañada de un nivel de confianza, mientras que la ausencia de interacción se interpreta como una preferencia negativa de baja confianza. Los factores se estiman mediante mínimos cuadrados alternados, lo que permite procesar la matriz completa de forma eficiente.

BPR, por su parte, propone un criterio de optimización por pares que maximiza la probabilidad de que el usuario prefiera un ítem con el que interactuó por sobre uno con el que no lo hizo [20]. Este criterio se aplica sobre pares de ítems muestreados durante el entrenamiento y se convirtió en una de las funciones de pérdida más utilizadas en recomendación, incluso en modelos neuronales. Más recientemente, EASE mostró que un modelo lineal entre ítems, con una solución cerrada y un único hiperparámetro de regularización, alcanza resultados comparables o superiores a los de modelos mucho más complejos [21].

En conjunto, estos modelos constituyen las referencias más exigentes para la recomendación *top-N* basada en interacciones. Sin embargo, al igual que los anteriores, representan a cada ítem únicamente a partir de su identificador, por lo que no pueden recomendar ítems sin historial. Esta limitación motiva la incorporación de información de contenido que se discute en las secciones siguientes.

## 2.5. Modelos neuronales y arquitectura Two-Tower

Durante la última década, el aprendizaje profundo se extendió también a los sistemas de recomendación, con modelos capaces de aprender representaciones a partir de distintas fuentes de información y de capturar relaciones no lineales entre usuarios e ítems [22]. Entre ellos, Neural CF reemplaza el producto interno de la factorización por una red neuronal que aprende la función de interacción entre los *embeddings* del usuario y del ítem [23].

Sin embargo, la ventaja de estos modelos sobre los métodos clásicos no resulta evidente. Distintos trabajos muestran que muchas propuestas neuronales no superan a *baselines* simples correctamente ajustadas [7], e incluso que el producto interno de la factorización resulta difícil de superar mediante una red que intenta aprender la función de interacción [24]. Estos resultados ponen de relieve la importancia de comparar los modelos bajo condiciones equivalentes.

La arquitectura Two-Tower propone una estructura diferente. Originada en los modelos semánticos para la búsqueda web [25], consiste en dos redes independientes, una para el usuario y otra para el ítem, que proyectan ambas entidades a un espacio vectorial común, donde la afinidad se estima mediante el producto punto de sus *embeddings*. Esta separación permite calcular por adelantado los *embeddings* de todos los ítems, de modo que la recomendación se reduce a buscar los vectores más cercanos al del usuario, lo que explica su adopción en sistemas de gran escala, como el de recomendación de videos de YouTube [5], [6].

Además de su eficiencia, la arquitectura Two-Tower ofrece una ventaja particular para el problema de esta tesis. La torre del ítem puede recibir, junto con el identificador, atributos de contenido como el texto o las categorías del ítem, lo que en principio le permite representar ítems que todavía no tienen interacciones. Para que el modelo aprenda efectivamente a utilizar esos atributos, DropoutNet propone anular de forma aleatoria la señal colaborativa durante el entrenamiento, de modo que la red no dependa exclusivamente de ella [26]. Esta idea constituye la base del modelo propuesto en este trabajo (sección 3.6).

## 2.6. Representaciones de contenido y procesamiento de texto

Los sistemas basados en contenido recomiendan ítems similares a los que el usuario valoró en el pasado, a partir de una representación de sus características [27]. Esta representación puede construirse con atributos estructurados, como el género, el autor o la editorial de un libro, o con información textual, como su resumen o las opiniones de otros lectores. Dado que no dependen de las interacciones de otros usuarios, estos sistemas pueden recomendar ítems nuevos, aunque tienden a sugerir elementos muy parecidos a los ya conocidos y su precisión suele ser inferior a la de los métodos colaborativos.

La forma de representar el texto evolucionó considerablemente. Las primeras aproximaciones se basaban en la frecuencia de los términos, ponderada según su capacidad para distinguir documentos [28], lo que produce vectores dispersos que no capturan la similitud entre palabras distintas de significado parecido. Los modelos de lenguaje basados en *transformers*, como BERT [29], permitieron obtener representaciones contextuales del texto, y los Sentence Transformers adaptaron estos modelos para generar *embeddings* de oraciones y párrafos completos, en los que la similitud entre vectores refleja la cercanía semántica [30]. Sus variantes multilingües, además, permiten aplicar estas técnicas a textos en español [31].

Por otro lado, las opiniones escritas por los usuarios constituyen una fuente de contenido particularmente rica, ya que reflejan la percepción de quienes consumieron el ítem. Distintos trabajos incorporaron las reseñas a los modelos de recomendación, ya sea para interpretar los factores latentes [32] o para aprender de forma conjunta las representaciones de usuarios e ítems [33]. Sin embargo, revisiones posteriores encontraron que la mejora atribuida a las reseñas resulta menor de lo reportado cuando las comparaciones se realizan de forma rigurosa [34]. Además, las reseñas solo existen para los ítems que ya fueron consumidos, lo que plantea interrogantes sobre su utilidad para los ítems nuevos.

En el dominio de los libros, el contenido disponible combina atributos estructurados, como el autor, la editorial y el género, con textos como el resumen editorial y las críticas de los lectores. En este trabajo, el resumen se representa mediante un modelo multilingüe de Sentence Transformers, mientras que las críticas se evalúan como fuente adicional de contenido, con el objetivo de determinar si aportan información útil para los libros sin historial.

## 2.7. Enfoques híbridos y el problema de *cold-start*

El problema de *cold-start* es una limitación estructural de los sistemas colaborativos, que se produce cuando un usuario o un ítem no cuenta con interacciones suficientes para construir una representación confiable [4]. Se distinguen dos variantes. El *cold-start* de usuario afecta a los usuarios recién incorporados, mientras que el *cold-start* de ítem afecta a los productos que todavía no recibieron interacciones. Esta segunda variante resulta especialmente relevante en dominios con incorporación continua de novedades, como el de los libros, donde los títulos recién publicados son precisamente los que más necesitan visibilidad.

La estrategia habitual para abordar este problema consiste en combinar la señal colaborativa con información de contenido, que se encuentra disponible desde el momento en que el ítem se incorpora al catálogo. En este sentido, Burke propone una clasificación de las formas de combinar ambos enfoques [35]. Entre ellas se destacan los híbridos ponderados, que promedian los puntajes de varios modelos, los híbridos conmutados, que eligen en cada caso cuál de ellos produce la recomendación, y los que combinan las características de ambas fuentes dentro de un único modelo.

Dentro de esta última categoría, distintos trabajos incorporan los atributos de los ítems directamente en la representación latente. LightFM, por ejemplo, representa a cada ítem como la suma de los *embeddings* de sus atributos, lo que le permite recomendar ítems nuevos a partir de los atributos que comparten con ítems conocidos [36]. Las arquitecturas Two-Tower generalizan esta idea, ya que su torre del ítem puede integrar el identificador con atributos y texto, mientras que técnicas como DropoutNet permiten entrenarla para funcionar también cuando el identificador no aporta información [26].

Sin embargo, la efectividad de estas estrategias depende de la relación entre el contenido disponible y las preferencias de los usuarios, que no siempre está garantizada. Además, la incorporación del contenido puede afectar el desempeño en los ítems con historial abundante, donde la señal colaborativa resulta más precisa. En consecuencia, el análisis del aporte de cada fuente de información según el historial de los ítems constituye uno de los ejes de esta tesis.

## 2.8. Evaluación de sistemas de recomendación

La evaluación de los sistemas de recomendación se realiza mayoritariamente de forma *offline*, a partir de datos históricos de interacción, mediante la simulación de un escenario en el que el modelo debe anticipar interacciones que no observó durante el entrenamiento [37]. Este tipo de evaluación permite comparar muchos modelos a bajo costo, pero sus conclusiones dependen en gran medida de las decisiones del protocolo, como la forma de separar los datos, el conjunto de candidatos y las métricas utilizadas.

En cuanto a la separación de los datos, una partición aleatoria de las interacciones permite que el modelo se entrene con información posterior a la que debe predecir, lo que produce estimaciones optimistas del desempeño. Por este motivo, se recomienda adoptar una separación temporal, en la que el modelo se entrena con las interacciones anteriores a una fecha de corte y se evalúa sobre las posteriores [38]. Este esquema reproduce el escenario real de un sistema desplegado y, además, expone a los modelos a los ítems que se incorporan después del corte.

Respecto del conjunto de candidatos, una práctica difundida consiste en ordenar cada ítem relevante junto con una muestra reducida de ítems elegidos al azar, en lugar de todo el catálogo, lo que reduce considerablemente el costo de la evaluación. Sin embargo, las métricas calculadas sobre muestras pueden ordenar a los modelos de forma distinta que las calculadas sobre el catálogo completo [39], por lo que las conclusiones obtenidas con un único protocolo deben interpretarse con cautela. Las métricas de *ranking*, como el NDCG, que pondera cada acierto según su posición en la lista [40], se complementan además con métricas que evalúan la composición de las listas, como la cobertura del catálogo, la novedad y la serendipia [41], [42].

Por último, la comparación entre modelos requiere un ajuste equivalente de todos los métodos y una validación estadística de sus diferencias. Los trabajos que revisaron la reproducibilidad del área encontraron que muchas de las mejoras reportadas desaparecen cuando las *baselines* se ajustan correctamente [7]. En este trabajo, todos los modelos se ajustan con el mismo procedimiento, se evalúan con ambos protocolos y sus diferencias se contrastan con tests apareados por lector (Capítulo 3).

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

La matriz de interacciones presenta una dispersión del 99,91%: de todas las combinaciones posibles entre lectores y libros, menos de una de cada mil está observada. La distribución es, además, marcadamente asimétrica. Un libro recibe una mediana de 2 puntuaciones y el 44,7% de los títulos tiene una sola, mientras que el 1% más popular concentra el 38,8% de todas las interacciones (Figura 3.1, izquierda). Del lado de los lectores, la mediana es de 9 puntuaciones, con un máximo de 2.821.

Las puntuaciones se concentran en la parte alta de la escala: la media es 7,24, el valor más frecuente es 8 y el 86,9% de las puntuaciones se ubica entre 6 y 10 (Figura 3.1, derecha). Esta asimetría es habitual en plataformas donde los usuarios registran principalmente los libros que eligieron leer. En consecuencia, la puntuación refleja más el grado de satisfacción con un libro elegido por el propio lector que una preferencia positiva o negativa.

::figura ../informes/figuras/figura_3_1_datos.png | Figura 3.1. Proporción de los libros y de las puntuaciones según la cantidad de puntuaciones de cada libro (izquierda) y distribución de las puntuaciones según su valor (derecha).

Por último, la fecha de cada interacción corresponde al momento en que se registró en la plataforma, que no siempre coincide con el de la lectura. El 61,2% de las puntuaciones forma parte de lotes de cuatro o más, cargadas por un mismo lector en una misma fecha, un patrón compatible con la carga retrospectiva de lecturas previas. Por lo tanto, la separación temporal descrita en la sección 3.3 ordena las interacciones según su registro y no según el momento de la lectura.

## 3.2. Preprocesamiento y seudonimización

Las tablas obtenidas mediante la extracción requieren un proceso de limpieza antes de ser utilizadas por los modelos. Este proceso se implementó en un módulo específico que aplica siempre las mismas reglas sobre los datos crudos y almacena el resultado en archivos intermedios, a partir de los cuales se construyen las particiones descritas en la sección 3.3.

En la tabla de libros, el género presentaba 66 valores distintos, producto de inconsistencias de escritura y de categorías definidas con distintos niveles de detalle, como "Novela negra" y "Novela negra, intriga, terror". Mediante un mapeo construido manualmente, estos valores se consolidaron en 19 categorías, y los géneros con menos de 130 libros se agruparon en una categoría residual. Además, los campos de texto vacíos se tratan como faltantes: un libro cuyo resumen no contiene texto se considera sin resumen, lo que evita generar representaciones de contenido a partir de una cadena vacía. Los campos numéricos con valores inválidos, como códigos de producto en lugar de ISBN, se descartan.

En la tabla de puntuaciones se eliminan los registros cuya fecha no puede interpretarse, que representan el 0,013% del total. Las críticas, por su parte, conservan su texto completo, pero la plataforma informa su fecha de forma relativa (por ejemplo, "hace 2 meses"), por lo que no es posible ubicarlas con precisión en el tiempo. Esta característica condiciona su incorporación al esquema temporal, como se describe en la sección 3.8.

Por otro lado, los datos extraídos incluyen información personal de lectores reales. El identificador de cada lector corresponde a su nombre de usuario en la plataforma, y los perfiles contienen nombre, ciudad de residencia y fecha de nacimiento. En cumplimiento de la Ley 25.326 de Protección de los Datos Personales [43], se aplica un proceso de seudonimización: cada identificador se reemplaza por un código opaco mediante una correspondencia generada aleatoriamente, que se guarda por separado y no se publica, y se eliminan el nombre, la ciudad y la fecha de nacimiento. Ninguno de estos campos es necesario para los modelos, ya que cada lector se representa exclusivamente mediante su identificador seudonimizado y su historial de interacciones.

Cabe señalar que este procedimiento constituye una seudonimización y no una anonimización completa. En datos de interacción dispersos, los patrones de puntuación de un usuario pueden permitir su reidentificación si se cruzan con otras fuentes de información [44]. Por este motivo, el conjunto de datos crudo no se publica.

## 3.3. Esquema de evaluación temporal

En problemas de recomendación, una partición aleatoria de las interacciones permite que el modelo aprenda a partir de información posterior a la que debe predecir, lo que produce estimaciones de desempeño artificialmente optimistas [38]. Para evitarlo, este trabajo adopta una separación temporal: los modelos se entrenan con las interacciones registradas hasta una fecha de corte y se evalúan sobre las posteriores. Así se simula el escenario real, en el que un sistema desplegado debe anticipar el comportamiento futuro de sus usuarios.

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

Los métodos de vecindad recomiendan a partir de similitudes calculadas directamente sobre la matriz de interacciones. Item-kNN estima la afinidad de un lector con un libro a partir de la similitud entre ese libro y los que el lector ya puntuó [15]. User-kNN, en cambio, la estima a partir de las puntuaciones de los lectores más parecidos [14]. En ambos casos, la similitud es el coseno entre los vectores de puntuaciones, con un término de contracción (*shrinkage*) que penaliza las similitudes calculadas sobre pocas coincidencias, y se conservan únicamente los k vecinos más similares, siguiendo la formulación de [7].

Los modelos de factorización representan a lectores y libros mediante vectores latentes de baja dimensión y se entrenan para predecir la puntuación, minimizando el error sobre las puntuaciones observadas. BaselineOnly no utiliza factores: estima cada puntuación como la media global más un sesgo propio del lector y otro del libro, lo que permite medir cuánto de la puntuación se explica sin modelar la interacción [16]. PMF plantea la factorización desde un enfoque probabilístico [18], NMF restringe los factores a valores no negativos [19] y SVD incorpora a la factorización los sesgos del lector y del libro [17]. Para recomendar, estos modelos ordenan los candidatos según la puntuación predicha.

Los modelos de *ranking* para *feedback* implícito se entrenan directamente para ordenar, sin predecir puntuaciones. ALS factoriza la matriz completa de interacciones, incluidos los pares lector–libro no observados, y trata cada puntuación como una medida de confianza sobre la preferencia del lector; sus factores se estiman mediante mínimos cuadrados alternados [9]. BPR-MF aprende una factorización que maximiza la probabilidad de que el lector prefiera un libro que leyó por sobre uno que no leyó [20]. Optimiza una pérdida de *ranking* por pares análoga a la del Two-Tower, pero a partir de identificadores únicamente, por lo que permite aislar el aporte del contenido. EASE, por su parte, es un modelo lineal ítem–ítem con solución cerrada, que estima una matriz de pesos entre libros mediante una regresión regularizada sobre la matriz binaria de interacciones [21].

Neural CF reemplaza el producto interno de la factorización por una red neuronal que aprende la función de interacción entre los *embeddings* del lector y del libro [23]. Se utiliza con dos objetivos sobre la misma arquitectura: regresión sobre la puntuación, con error cuadrático medio, y *ranking*, con muestreo de negativos y entropía cruzada binaria. Al igual que los modelos anteriores, representa a lectores y libros exclusivamente por sus identificadores.

Por último, el modelo *content-based* representa cada libro mediante el *embedding* de su resumen editorial, obtenido con un modelo multilingüe de la familia Sentence Transformers (paraphrase-multilingual-mpnet-base-v2) [30], [31]. El perfil de cada lector se construye como la suma de los *embeddings* de los libros que puntuó, ponderados por su puntuación, y los candidatos se ordenan según su similitud con ese perfil. Para predecir puntuaciones, en cambio, se promedian las puntuaciones del lector ponderadas por la similitud entre cada libro leído y el candidato.

Todos los modelos comparten una interfaz común de entrenamiento, predicción y *ranking*, lo que permite evaluarlos con el mismo código (sección 3.11). Los hiperparámetros de cada uno se seleccionan mediante el procedimiento descrito en la sección 3.8, y sus valores finales se detallan en el Anexo A.

## 3.6. Modelo propuesto: Two-Tower

El modelo propuesto se basa en la arquitectura Two-Tower [5], [6], compuesta por dos redes independientes: una torre del lector y una torre del libro. Cada torre proyecta su entrada a un espacio vectorial común de 128 dimensiones, y la afinidad entre un lector y un libro se estima mediante el producto punto de sus *embeddings*. Esta separación permite calcular por adelantado los *embeddings* de todos los libros del catálogo, de modo que ordenar los candidatos para un lector se reduce a una multiplicación entre una matriz y un vector. La Figura 3.2 presenta un esquema de la arquitectura.

::figura ../informes/figuras/figura_3_2_two_tower.png | Figura 3.2. Arquitectura del modelo Two-Tower.

La torre del lector consiste en una tabla de *embeddings* indexada por el identificador seudonimizado de cada lector. No incorpora atributos adicionales: las variantes que suman al lector un perfil de contenido, construido a partir de los libros que leyó o de las críticas que escribió, obtuvieron un desempeño inferior en validación (Anexo B).

La torre del libro, en cambio, combina cuatro fuentes de información, que se procesan por separado antes de integrarse:

- Contenido textual: el *embedding* del resumen editorial, obtenido con el mismo modelo de Sentence Transformers que utiliza el *content-based* (sección 3.5), concatenado con la codificación *one-hot* del género. Este vector se procesa mediante una red densa de tres capas.
- Autor: un *embedding* aprendido de 32 dimensiones.
- Editorial: un *embedding* aprendido de 32 dimensiones.
- Identificador del libro: un *embedding* aprendido de 64 dimensiones, que captura la señal colaborativa propia de cada título.

Los cuatro bloques se concatenan y se proyectan al espacio común mediante una capa lineal seguida de una normalización (*layer normalization*). Cuando el autor o la editorial de un libro no aparecen en el conjunto de entrenamiento, su *embedding* se reemplaza por un vector nulo, de modo que el modelo no utiliza valores sin entrenar.

Para evitar que la torre dependa exclusivamente del identificador, durante el entrenamiento se aplica un *dropout* de *cold-start*, siguiendo la idea propuesta en DropoutNet [26]: con probabilidad 0,3, el *embedding* del identificador de cada ejemplo se reemplaza por un vector nulo. De este modo, el modelo aprende a representar los libros también a partir de su contenido y sus atributos, que constituyen la única información disponible para un libro sin interacciones. Los atributos categóricos no se someten a este *dropout*, lo que favorece su uso como fuente de información cuando el identificador falta.

Al momento de recomendar, los libros sin interacciones en el entrenamiento se representan con el *embedding* del identificador en cero, igual que los ejemplos afectados por el *dropout*, junto con su contenido y sus atributos. Así, el modelo puede puntuar cualquier libro del universo de evaluación, tenga o no historial, a diferencia de los modelos de referencia que dependen únicamente de las interacciones.

El entrenamiento se plantea como un problema de *ranking* a partir de *feedback* implícito. Toda interacción registrada en el conjunto de entrenamiento se considera una señal positiva, con independencia de su puntuación, y se agrupa con ocho libros negativos muestreados de manera uniforme sobre el catálogo de entrenamiento. La función de pérdida es la pérdida logística por pares de BPR [20], que crece a medida que la afinidad de cada negativo se acerca o supera a la del positivo. De este modo, el modelo aprende a ordenar los libros que el lector efectivamente leyó por encima del resto.

Los parámetros se optimizan con Adam [45], con una tasa de aprendizaje de 0,001 y lotes de 8.192 ejemplos, durante diez épocas. Sobre los *embeddings* y las capas densas se aplica una regularización L2 con un coeficiente de 10⁻⁵.

Una vez entrenado el modelo, se calculan los *embeddings* de todos los libros del universo. Los libros con historial se representan mediante la torre completa, y los libros sin historial, con el identificador anulado, como se describió anteriormente. Estos vectores se almacenan, de modo que recomendar a un lector requiere únicamente obtener su *embedding* y multiplicarlo por la matriz de *embeddings* de los libros candidatos.

Además del modelo de *ranking*, se entrena una variante de regresión con la misma arquitectura, que minimiza el error cuadrático medio entre la afinidad estimada y la puntuación observada, sin muestreo de negativos. Esta variante permite analizar si el desempeño depende más del objetivo de entrenamiento que de la arquitectura (Capítulo 4).

Los hiperparámetros de ambas variantes se seleccionan en validación con el procedimiento descrito en la sección 3.8. El Anexo B reúne todas las configuraciones evaluadas, incluidas las fuentes de contenido alternativas, los atributos del libro y las variantes de la torre del lector.

## 3.7. Híbrido conmutado

Además del Two-Tower, se evalúa un híbrido conmutado (*switching hybrid*) [35] que combina ALS y el Two-Tower. En esta estrategia de hibridación, un criterio explícito determina, para cada caso, cuál de los modelos componentes produce la recomendación. La motivación proviene del comportamiento complementario de ambos modelos según el historial de cada libro, que se analiza en la sección 4.7. El Two-Tower obtiene mejores resultados en los libros con pocas interacciones, mientras que ALS es superior en los libros con historial abundante.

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

Como alternativa a la conmutación, se evalúa también un híbrido ponderado (*weighted hybrid*) [35], que combina linealmente los puntajes de ALS y del modelo *content-based*, previamente normalizados para cada lector: el puntaje de cada libro es α · ALS + (1 − α) · *content-based*. Como muestra la Tabla 3.6, ninguna de las combinaciones exploradas supera a ALS por sí solo: la mejor, con α = 0,9, empata con él (0.4027 frente a 0.4030). Además, en cuanto ALS interviene en la mezcla, los libros sin historial reciben el puntaje más bajo de su parte y quedan relegados al final de la lista, por lo que el acierto en frío cae al nivel de ALS. Promediar los puntajes, por lo tanto, no aprovecha la complementariedad entre ambos enfoques: aprovecharla requiere asignar cada libro al modelo adecuado, como hace la conmutación.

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

En el primero, de negativos muestreados, los candidatos de cada lector son los libros con los que interactuó durante el período de evaluación, que constituyen los ítems relevantes, junto con 100 libros del universo elegidos al azar entre los que no puntuó ni en el entrenamiento ni en la evaluación. Este esquema, difundido en la literatura de recomendación neuronal [23], reduce el costo de evaluar y permite repetir la evaluación con distintas semillas. La muestra se genera a partir de una semilla y del identificador del lector, de modo que la lista de candidatos es idéntica para todos los modelos, y se presenta en un orden aleatorio, para que la posición inicial de un libro no influya en el resultado. La mediana es de 109 candidatos por lector. Este protocolo se utiliza tanto en la selección de configuraciones como en la evaluación principal, con tres semillas en validación y cinco en test.

En el segundo protocolo, de catálogo completo, los candidatos de cada lector son todos los libros del universo que no puntuó en el entrenamiento, con una mediana de 48.779 por lector. Este escenario es el más cercano al de un sistema desplegado y el más exigente. Se reporta porque las métricas calculadas con negativos muestreados pueden ordenar a los modelos de forma distinta que las calculadas sobre el catálogo completo [39]. Las métricas que evalúan la composición de las listas se calculan únicamente con este protocolo, ya que un conjunto reducido de candidatos limita artificialmente la variedad de libros que un modelo puede recomendar.

En ambos protocolos, todas las interacciones del lector durante el período de evaluación se consideran relevantes, y de la lista ordenada que produce cada modelo se evalúan las diez primeras posiciones. Para el NDCG, la ganancia de cada libro relevante es su puntuación, de modo que la métrica premia ubicar en las primeras posiciones los libros que el lector efectivamente leyó y, entre ellos, los que mejor valoró [40]. La Tabla 3.9 resume las métricas utilizadas.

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

Las cinco últimas métricas complementan a las de precisión, ya que un sistema puede acertar recomendando siempre los mismos libros populares. La cobertura y la serendipia siguen las definiciones de [41]; para la serendipia, un libro se considera inesperado si no figura en la lista que el modelo de popularidad genera para el mismo lector. La novedad se define como la autoinformación de cada libro recomendado [42], y la diversidad intra-lista mide cuán distintos son entre sí los libros de una misma lista [2], a partir de los *embeddings* de sus resúmenes.

Por último, el RMSE y el MAE solo son comparables entre modelos entrenados para predecir la puntuación. Los modelos entrenados para ordenar producen puntajes fuera de la escala de 1 a 10, y ALS, BPR-MF y EASE no predicen puntuaciones.

## 3.10. Validación estadística

Los resultados de cada modelo están sujetos a dos fuentes de variabilidad: el entrenamiento, en los modelos que dependen de una inicialización aleatoria o de un muestreo de negativos, y la selección de candidatos del protocolo de negativos muestreados. Para tenerlas en cuenta, cada evaluación se repite con varias semillas: cinco en test y tres en validación. Con cada semilla, los modelos estocásticos se vuelven a entrenar y el evaluador genera un nuevo conjunto de negativos; los modelos deterministas se entrenan una única vez y solo varía la evaluación. Los valores reportados corresponden al promedio sobre las semillas. En los modelos neuronales, además, el entrenamiento en CPU con múltiples hilos no es exactamente reproducible: dos ejecuciones con la misma semilla difieren en hasta 0.003 de NDCG@10, lo que origina el margen de ruido utilizado en la sección 3.8.

Para determinar si la diferencia entre dos modelos es significativa, se utiliza el test de rangos con signo de Wilcoxon [46], apareado por lector. Ambos modelos se evalúan sobre los mismos lectores y los mismos candidatos, y el test compara, lector por lector, sus valores de NDCG@10 o de Recall@10. Al tratarse de un test no paramétrico, no requiere suponer que las diferencias siguen una distribución normal, lo que resulta adecuado para métricas acotadas y con distribuciones asimétricas como las de *ranking*. El test se aplica en cada semilla por separado, y se reporta en cuántas de ellas la diferencia resulta significativa con un nivel de 0,05. Para la comparación principal, entre el Two-Tower y ALS, se utilizan diez semillas.

Además de su significancia, la magnitud de cada diferencia se acompaña de un intervalo de confianza del 95%, obtenido por *bootstrap* [47]. Los lectores de test se remuestrean con reposición 10.000 veces y, en cada remuestreo, se calcula la diferencia media entre los dos modelos; el intervalo corresponde a los percentiles 2,5 y 97,5 de esa distribución. El remuestreo se realiza sobre lectores, y no sobre interacciones, porque el lector es la unidad de observación independiente: las interacciones de un mismo lector están correlacionadas entre sí.

En el protocolo de catálogo completo, cuyo costo computacional es considerablemente mayor, la evaluación se realiza con una única semilla, y las comparaciones principales se contrastan con el mismo test de Wilcoxon por lector. La ventana temporal independiente descrita en la sección 3.3 se evalúa con tres semillas.

## 3.11. Herramientas y reproducibilidad

La implementación se realizó en Python 3.12. La extracción de datos utiliza las bibliotecas requests y lxml, y los datos crudos se almacenan en una base SQLite. El procesamiento de los datos se realiza con pandas [48] y NumPy [49], y las operaciones con matrices dispersas y los tests estadísticos, con SciPy [50]. Los modelos se implementan con distintas bibliotecas según su familia, como resume la Tabla 3.10.

::tabla Tabla 3.10. Bibliotecas utilizadas en la implementación de los modelos. Elaboración propia.
| Biblioteca | Versión | Uso |
|---|---|---|
| surprise [51] | 1.1.4 | BaselineOnly, PMF, NMF y SVD |
| implicit [52] | 0.7.2 | ALS y BPR-MF |
| Keras [53], con PyTorch [54] como motor de cálculo | 3.11 y 2.13 | Neural CF y Two-Tower |
| Keras Recommenders [55] | 0.2.1 | Pérdida logística por pares del Two-Tower |
| Sentence Transformers [30] | 6.0 | *Embeddings* de los resúmenes y de las críticas |
| pysentimiento [56] | 0.7.3 | Polaridad de las críticas |
| NumPy y SciPy | 1.26 y 1.13 | Implementación propia de Aleatorio, Popularidad, Item-kNN, User-kNN, EASE y *content-based* |

Todos los experimentos se ejecutaron en una única computadora personal, con un procesador AMD Ryzen 7 5700X3D de 8 núcleos y 16 hilos, 32 GB de memoria y sin GPU.

La implementación se organiza de modo que cada resultado reportado pueda regenerarse. En primer lugar, todos los modelos implementan una interfaz común, con operaciones de entrenamiento, predicción de puntuaciones y ordenamiento de candidatos, de modo que un único módulo de evaluación mide a todos los modelos con el mismo código. En segundo lugar, la configuración final de cada modelo se define en un único archivo, del que la leen todos los experimentos: ningún experimento define hiperparámetros por su cuenta. En tercer lugar, cada tabla y figura de los Capítulos 3 y 4 se genera mediante un programa específico, a partir de los datos procesados y con semillas fijas, y sus resultados se guardan en archivos intermedios.

Por último, un conjunto de 48 pruebas automáticas verifica las propiedades metodológicas de las que dependen los resultados. Entre otras, verifica que los candidatos de evaluación sean los mismos para todos los modelos y no dependan del orden de los datos, que las representaciones construidas a partir de las críticas utilicen solo interacciones de entrenamiento, que los libros que un modelo no puede representar queden al final de su *ranking* y que las implementaciones propias coincidan con sus formulaciones de referencia.

# Capítulo 4 - Resultados - Solución

## 4.1. Comparación general de modelos

En este capítulo se presentan los resultados obtenidos por los diecisiete modelos, siguiendo la metodología descrita en el Capítulo 3. En esta primera sección se comparan todos los modelos sobre el conjunto de test con el protocolo de negativos muestreados, y los valores corresponden al promedio de cinco semillas, con desvíos estándar del NDCG@10 que se ubican entre 0.001 y 0.006 según el modelo. Las secciones siguientes profundizan en los aspectos que surgen de esta comparación.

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

Este resultado coincide con lo reportado en la literatura, donde se observa que predecir con precisión la puntuación no garantiza un buen ordenamiento [10]. Los modelos de predicción ordenan los candidatos según la puntuación estimada, y esa estimación resulta poco confiable en los libros con una sola puntuación, que representan casi la mitad del catálogo (sección 3.1). En el caso de PMF, que no incluye sesgos, estos libros reciben predicciones extremas, incluso fuera de la escala de 1 a 10, y pasan a ocupar los primeros lugares de las listas. De hecho, para el lector mediano, al menos la mitad de los cien libros con mayor puntuación predicha tiene una única puntuación en el entrenamiento.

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

## 4.4. Desempeño según el historial del libro y del lector

En esta sección se analiza cómo varía el desempeño de los modelos según la cantidad de interacciones que registran cada libro y cada lector en el conjunto de entrenamiento. Como se observó en la sección 4.1, el Two-Tower obtiene el mayor acierto en los libros sin historial, mientras que ALS lo supera en los libros con historial. Sin embargo, esa separación en dos grupos no permite determinar a partir de qué cantidad de interacciones conviene uno u otro modelo, ni si el historial del lector produce un efecto similar.

En la Tabla 4.5 se presenta el acierto de ALS, del Two-Tower y del híbrido conmutado en siete segmentos de libros, definidos según su cantidad de interacciones en el entrenamiento. Para cada segmento se incluyen, además, la proporción de las interacciones de test que le corresponde y el año de edición mediano de sus libros. La Figura 4.2 representa los mismos valores de acierto, lo que permite observar cómo evoluciona cada modelo a medida que crece el historial del libro.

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

::figura ../informes/figuras/figura_4_2_cruce.png | Figura 4.2. Acierto (*hit*@10) de ALS, el Two-Tower y el híbrido conmutado según la cantidad de interacciones del libro en el entrenamiento, en test (promedio de tres semillas). Elaboración propia.

Se puede observar que el acierto de ALS crece de forma sostenida con el historial del libro. En los libros con menos de seis interacciones su acierto es prácticamente nulo, ya que con tan pocas observaciones no logra estimar una representación útil, mientras que en los libros con más de cien interacciones alcanza el mayor valor de la tabla. El Two-Tower, en cambio, supera a ALS en todos los segmentos de hasta veinte interacciones, y ALS recupera la ventaja a partir de ese punto. De este modo, las curvas de ambos modelos se cruzan entre los segmentos de 6 a 20 y de 21 a 100 interacciones, lo que delimita la región en la que cada uno resulta preferible.

Por otro lado, el comportamiento del Two-Tower no es monótono. Su acierto en los libros sin historial resulta muy superior al que obtiene en los libros con una a cinco interacciones, a pesar de que estos últimos cuentan con alguna información colaborativa. Esta diferencia se explica por el tipo de libro que compone cada segmento. Los libros sin historial en el período de test son, en su mayoría, novedades editoriales, con un año de edición mediano de 2025, mientras que los libros con pocas interacciones son títulos más antiguos, que forman parte de la cola larga del catálogo descrita en la sección 3.1.

El tipo de libro determina, además, la información disponible para el modelo. El 65,6% de las interacciones de test sobre libros sin historial corresponde a libros cuyo autor ya aparece en el entrenamiento, y el 96,3%, a libros de una editorial conocida, por lo que el modelo puede representarlos a partir de los atributos que comparten con otros libros. Además, las novedades reúnen más lectores por título, con 1,69 interacciones de test por libro frente a 1,24 en los libros con una sola interacción en el entrenamiento. Los libros con pocas interacciones, en cambio, compiten con negativos que provienen mayormente de esa misma cola larga, de los que difícilmente se distinguen, ya que su identificador se estima con muy pocas interacciones y su contenido no los diferencia del resto.

En cuanto al híbrido conmutado, su acierto se ubica entre el de sus dos componentes en casi todos los segmentos, por lo que no obtiene el mejor valor en ninguno de ellos. En los libros sin historial, que el criterio asigna al Two-Tower, pierde parte del acierto de este modelo, ya que esos libros compiten por las primeras posiciones con los que ALS ubica al principio de su ordenamiento. De la misma forma, en los libros con historial abundante no alcanza el acierto de ALS, dado que parte de las primeras posiciones queda ocupada por los libros que favorece el Two-Tower. Su ventaja, por lo tanto, no proviene de mejorar a sus componentes en algún segmento, sino de combinar un acierto alto en ambos extremos, como se analiza en la sección 4.7.

Respecto del historial del lector, en la Tabla 4.6 se presenta el NDCG@10 de los mismos modelos y del modelo de popularidad, según la cantidad de interacciones de cada lector en el entrenamiento. A diferencia de lo que ocurre con los libros, en este eje el Two-Tower no dispone de información adicional, ya que la torre del lector utiliza únicamente su identificador (sección 3.6).

::tabla Tabla 4.6. NDCG@10 según la cantidad de interacciones del lector en el entrenamiento, en test (negativos muestreados, semilla 42). En negrita, el mejor valor de cada fila. Elaboración propia.
| Interacciones del lector en entrenamiento | Lectores | Popularidad | ALS | Two-Tower | Híbrido conmutado |
|---|---|---|---|---|---|
| 0 | 14 | **0.6899** | 0.1602 | 0.1602 | 0.1602 |
| 1 a 5 | 60 | 0.3778 | 0.4698 | **0.5290** | 0.5107 |
| 6 a 20 | 103 | 0.4241 | 0.5578 | 0.6035 | **0.6096** |
| 21 a 100 | 304 | 0.4424 | 0.5844 | 0.6030 | **0.6174** |
| Más de 100 | 397 | 0.4755 | 0.6088 | 0.6446 | **0.6506** |

Los resultados muestran que ninguno de los modelos personalizados resuelve el caso de los lectores sin historial. Para los 14 lectores de test en esta situación, ALS, el Two-Tower y el híbrido conmutado obtienen exactamente el mismo valor, ya que no pueden representarlos y dejan sus candidatos en orden aleatorio (sección 4.1). El modelo de popularidad, en cambio, obtiene en este segmento el valor más alto de toda la tabla, lo que indica que para un lector nuevo la recomendación de los libros mejor valorados constituye una alternativa más adecuada. Esta limitación se retoma en el Capítulo 5.

En los lectores con historial, en cambio, el Two-Tower supera a ALS en todos los segmentos, y la mayor diferencia se observa en los lectores con menos de seis interacciones. El híbrido conmutado, por su parte, supera al Two-Tower en los lectores con más de cinco interacciones, pero queda por debajo de él en los que tienen entre una y cinco, posiblemente porque la representación de ALS, que el híbrido utiliza en los libros con historial, resulta menos precisa en esos lectores. Cabe señalar que estos primeros segmentos reúnen pocos lectores, por lo que sus diferencias deben interpretarse con cautela.

En síntesis, el historial del libro determina cuál de los dos modelos resulta más conveniente, mientras que el historial del lector no modifica esa relación, ya que el Two-Tower mantiene su ventaja sobre ALS en todos los segmentos de lectores con historial. Esta asimetría justifica que el criterio de conmutación del híbrido se base en el historial del libro y no en el del lector.

## 4.5. Las críticas como fuente de contenido

En esta sección se analiza el aporte de las críticas de los lectores como fuente de contenido del Two-Tower. A diferencia del resumen editorial, que presenta el libro desde la perspectiva de la editorial, las críticas reflejan la percepción de quienes lo leyeron, por lo que podrían aportar información que el resumen no contiene. Como se describió en la sección 3.8, cada representación se construye únicamente con las críticas cuyo par (lector, libro) pertenece al conjunto de entrenamiento, y se codifica con el mismo modelo de Sentence Transformers que los resúmenes.

En la Tabla 4.7 se presentan las variantes del Two-Tower que incorporan las críticas a la torre del libro, junto con la configuración vigente al momento de cada prueba. En el primer grupo, las críticas de cada libro se agrupan según su polaridad, positiva o negativa, y se utilizan en lugar del resumen o junto con él. En el segundo, al resumen se le suma el sentimiento medio de las críticas del libro, acompañado de un indicador de si el libro tiene críticas.

::tabla Tabla 4.7. Variantes del Two-Tower que incorporan las críticas como contenido del libro (validación, promedio de tres semillas). Cada grupo se compara con la configuración vigente al momento de la prueba. Elaboración propia.
| Prueba | Variante | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| Fuente de contenido | Resumen (configuración vigente) | 0.4149 | 0.1650 | 0.2058 |
|  | Críticas separadas por polaridad, en lugar del resumen | 0.3932 | 0.0114 | 0.2404 |
|  | Resumen + críticas separadas por polaridad | 0.4052 | 0.0708 | 0.2287 |
| Sentimiento de las críticas | Resumen (configuración vigente) | 0.4190 | 0.1689 | 0.2063 |
|  | Resumen + sentimiento de las críticas | 0.4135 | 0.0964 | 0.2247 |

Se puede observar que ninguna de las variantes mejora el NDCG@10 de la configuración vigente, y que todas presentan el mismo patrón. Las críticas aumentan el acierto en los libros con historial, pero lo reducen de forma marcada en los libros sin historial. Cuando reemplazan al resumen, el acierto en los libros con historial alcanza el valor más alto de la tabla, mientras que en los libros sin historial cae al nivel de los modelos basados en identificadores (sección 4.2). Sumarlas al resumen, ya sea como *embeddings* o como un indicador de sentimiento, atenúa esta caída pero no la evita. La variante que suma al resumen el promedio de las críticas de cada libro, evaluada con una semilla, también reduce el NDCG@10 (Tabla 3.8).

La causa de este comportamiento es estructural. Una crítica solo puede utilizarse si su par (lector, libro) pertenece al conjunto de entrenamiento, por lo que un libro sin interacciones en el entrenamiento tampoco cuenta con críticas utilizables. La Tabla 4.8 muestra cómo varía esta disponibilidad según el historial del libro.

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

Ningún libro sin historial cuenta con críticas utilizables, mientras que en los libros con más de veinte interacciones prácticamente todas las interacciones de test corresponden a libros que las tienen. Entre ambos extremos, la disponibilidad crece con el historial, al igual que la cantidad de críticas de cada libro. En total, el 47,8% de los libros del universo cuenta con al menos una crítica utilizable, y esos libros concentran el 64,5% de las interacciones de test.

En consecuencia, las críticas aportan información precisamente en los libros donde la señal colaborativa ya es abundante, y faltan en aquellos donde resultaría necesaria. Además, como en el entrenamiento la presencia de críticas se asocia con los libros más leídos, el modelo aprende a favorecer a los libros que las tienen, lo que relega en el ordenamiento a los libros nuevos, que nunca las tienen. Por este motivo, la configuración final del Two-Tower utiliza el resumen como única fuente de contenido textual.

Este resultado no implica que las críticas carezcan de valor, ya que mejoran el acierto en los libros con historial, sino que su disponibilidad depende del mismo historial que el modelo busca suplir. Las críticas también se evaluaron como perfil del lector, variante que se analiza junto con la torre del lector en la sección 4.6.

## 4.6. Ablaciones del Two-Tower

En esta sección se mide el aporte de cada componente del Two-Tower, eliminándolos de a uno a partir de su configuración final. A diferencia de las pruebas de la sección 3.8, que se compararon con la configuración vigente al momento de cada una, todas las variantes de esta ablación se comparan con la misma base. Cada variante se entrena con tres semillas sobre el conjunto de ajuste y se evalúa en validación, y en cada semilla se aplica el test de Wilcoxon por lector contra la configuración final.

En la Tabla 4.9 se presentan los resultados de la ablación. El primer grupo modifica la composición de la torre del libro, conservando solo el identificador o solo el contenido textual, mientras que el segundo elimina un atributo por vez y el tercero suprime el *dropout* de *cold-start*. Cabe recordar que en validación las diferencias medidas sobre todos los lectores equivalen al 63,5% de las que se observan sobre los lectores con historial (sección 4.2), por lo que los valores de la tabla subestiman el efecto de cada componente sobre estos últimos.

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

Se puede observar que ambas partes de la torre resultan necesarias. Sin el contenido, el modelo pierde 0.049 de NDCG@10 y su acierto en los libros sin historial cae al nivel de los modelos basados en identificadores, ya que no puede representar esos libros. La torre que conserva únicamente el resumen y el género, sin identificador, autor ni editorial, pierde todavía más, y esa pérdida se concentra en los libros con historial, cuyo acierto resulta el más bajo de la tabla. De este modo, el identificador sostiene el desempeño en los libros con historial, que concentran la mayor parte de las interacciones, mientras que el contenido constituye la única fuente de información para los libros nuevos.

Este resultado completa la comparación con BPR-MF planteada en la sección 4.3. Sin el contenido, el Two-Tower obtiene en validación un NDCG@10 inferior al de ALS y apenas superior al de BPR-MF (Tabla 4.3), a pesar de conservar su arquitectura, su objetivo de *ranking* y su procedimiento de entrenamiento. Por lo tanto, la ventaja del Two-Tower sobre los modelos de referencia proviene principalmente del contenido del libro, cuya eliminación reduce en 0.077 el NDCG@10 de los lectores con historial.

En cuanto a los atributos, eliminar el resumen, el género o la editorial produce variaciones del orden del margen de ruido (sección 3.8), que resultan significativas en a lo sumo una de las tres semillas. El autor, en cambio, es el atributo con mayor aporte individual, ya que su eliminación reduce el NDCG@10 de forma significativa en las tres semillas y disminuye de forma considerable el acierto en los libros sin historial.

Por otro lado, al eliminar el autor y la editorial a la vez, la pérdida supera a la suma de las dos eliminaciones por separado, lo que indica que ambos atributos son en parte sustituibles. Cuando falta uno de ellos, el otro conserva parte de la información sobre el libro, en particular para los libros nuevos, cuya editorial es conocida con mayor frecuencia que su autor (sección 4.4).

El resultado del resumen merece una consideración particular. Su eliminación no modifica el acierto en los libros sin historial, a pesar de que la torre que solo dispone del resumen y del género recomienda esos libros con un acierto similar al de la configuración final sin el autor. Esto indica que el resumen contiene información útil para los libros nuevos, pero que esa información se superpone con la que aportan el autor y la editorial. En consecuencia, en la configuración final el desempeño en los libros sin historial descansa principalmente en estos dos atributos, mientras que el aporte adicional del texto queda dentro del margen de ruido.

Para verificar el mecanismo por el cual actúa el autor, la Tabla 4.10 separa las interacciones de validación sobre libros sin historial según su autor aparezca o no en el entrenamiento, y compara el acierto de la configuración final con el de la variante sin autor.

::tabla Tabla 4.10. Acierto (*hit*@10) del Two-Tower con y sin el atributo de autor, según el historial del libro y el autor aparezca o no en el entrenamiento (validación, promedio de tres semillas). Elaboración propia.
| Libros | Proporción de las interacciones de validación | Configuración final | Sin autor | Diferencia |
|---|---|---|---|---|
| Sin historial, autor conocido | 15,1% | 0.2151 | 0.1256 | −0.0896 |
| Sin historial, autor desconocido | 8,6% | 0.0527 | 0.1028 | +0.0501 |
| Con historial | 76,3% | 0.2123 | 0.2199 | +0.0077 |

Los resultados muestran que la pérdida se concentra por completo en los libros nuevos de autor conocido, cuyo acierto cae en más de un 40% al eliminar el atributo, ya que estos libros heredan la representación que el modelo aprende a partir de los demás libros del mismo autor. En los libros nuevos de autor desconocido, en cambio, el autor tiene el efecto contrario, y su acierto prácticamente se duplica al eliminarlo. Estos libros reciben un vector nulo de autor, y el modelo, que aprendió a apoyarse en ese atributo, los relega en el ordenamiento.

Aun así, el saldo resulta claramente favorable al autor, dado que los libros nuevos de autor conocido son mayoría, aunque muestra que este atributo no beneficia a todos los libros nuevos por igual. Aplicar *dropout* a los atributos categóricos durante el entrenamiento, que podría reducir esta dependencia, no mejora el resultado (Tabla 3.8).

Respecto del *dropout* de *cold-start*, su eliminación reduce el NDCG@10 de forma significativa en las tres semillas, con una caída del acierto en los libros sin historial y un leve aumento en los libros con historial. Este comportamiento coincide con el propósito de la técnica, que obliga al modelo a representar los libros también sin su identificador (sección 3.6), y muestra que ese aprendizaje se traslada a los libros que efectivamente carecen de historial.

Por último, las dos variantes de la torre del lector que agregan a su identificador un perfil de contenido, construido a partir de los resúmenes de los libros que leyó o de las críticas que escribió, reducen el NDCG@10 en 0.027 y 0.029, respectivamente (Tabla 3.8), tanto en los libros con historial como en los libros sin historial. A diferencia de lo que ocurre con el libro, el identificador del lector ya resume sus preferencias a partir de su historial, por lo que el perfil de contenido agrega una versión más ruidosa de la misma información. Además, un lector sin historial tampoco tiene libros leídos ni críticas escritas, por lo que estas variantes no permiten abordar el *cold-start* de lector.

## 4.7. Complementariedad e híbrido conmutado

En esta sección se analiza el híbrido conmutado, que combina ALS y el Two-Tower asignando cada libro a uno de ellos según su historial (sección 3.7). Su motivación surge de la complementariedad descrita en la sección 4.4, según la cual el Two-Tower obtiene el mayor acierto en los libros con pocas interacciones y ALS lo supera en los libros con historial abundante. La pregunta es, entonces, si la combinación de ambos modelos permite aprovechar las fortalezas de cada uno.

En la Tabla 4.11 se compara el híbrido conmutado con sus dos componentes y con la fusión de percentiles, que promedia los percentiles de ambos modelos en todos los libros, sin distinguir su historial (sección 3.7). Las cuatro alternativas se evalúan con las mismas cinco semillas y los mismos candidatos, y ambas combinaciones se construyen con los mismos modelos de ALS y del Two-Tower que se reportan en las dos primeras filas. De este modo, las diferencias entre las filas reflejan únicamente la forma de combinar los modelos.

::tabla Tabla 4.11. ALS, el Two-Tower y sus dos combinaciones en test (negativos muestreados, promedio de cinco semillas). La fusión de percentiles promedia los percentiles de ambos modelos en todos los libros, mientras que el híbrido conmutado asigna cada libro a uno de ellos según su historial. Ambas combinaciones se construyen con los mismos modelos de las dos primeras filas. En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| ALS | 0.5756 | 0.4496 | 0.0017 | 0.3005 |
| Two-Tower | 0.6149 | **0.5081** | **0.1800** | 0.2678 |
| Fusión de percentiles | 0.5864 | 0.4648 | 0.0017 | **0.3069** |
| Híbrido conmutado | **0.6177** | 0.5043 | 0.1389 | 0.2795 |

Se puede observar que el híbrido conmutado obtiene el mayor NDCG@10 de la tabla, seguido de cerca por el Two-Tower, mientras que ALS queda en el último lugar. Frente a ALS, la mejora resulta significativa en las cinco semillas, tanto en NDCG@10 como en Recall@10, con p-valores menores a 0,001, y el intervalo de confianza del 95% obtenido por *bootstrap* para la semilla 42 la ubica entre 0.031 y 0.048 en NDCG@10. Frente al Two-Tower, en cambio, la diferencia no resulta significativa en ninguna semilla, y su intervalo de confianza, que va de −0.002 a 0.017, incluye el cero. En Recall@10, además, el híbrido queda levemente por debajo del Two-Tower.

La comparación por segmentos explica este resultado. Respecto del Two-Tower, el híbrido pierde una parte considerable del acierto en los libros sin historial y gana una parte menor en los libros con historial, que concentran la mayoría de las interacciones, por lo que ambos efectos prácticamente se compensan. Como se observó en la Tabla 4.5, el híbrido no supera a su mejor componente en ningún segmento, sino que ocupa una posición intermedia que resulta conveniente en el agregado.

La fusión de percentiles, por su parte, supera a ALS en las cinco semillas, aunque por un margen mucho menor que el híbrido. Su acierto en los libros con historial es el más alto de la tabla, ya que el promedio combina la información de ambos modelos sobre esos libros. Sin embargo, su acierto en los libros sin historial es idéntico al de ALS, dado que estos libros reciben el percentil más bajo de ese modelo y el promedio no les permite alcanzar las primeras posiciones. En consecuencia, la fusión pierde la capacidad del Two-Tower de recomendar libros nuevos, al igual que el híbrido ponderado de la sección 3.7.

Estos resultados confirman que aprovechar la complementariedad entre ambos modelos requiere asignar cada libro al modelo adecuado, y no promediar sus puntajes o sus percentiles. Aun así, en el protocolo de negativos muestreados el híbrido conmutado no logra superar al Two-Tower de forma significativa, por lo que su principal aporte se observa frente a ALS, al que supera también en el catálogo completo, como se analiza en la sección siguiente.

## 4.8. Dependencia del protocolo de evaluación

En esta sección se comparan los resultados obtenidos con los dos protocolos de evaluación descritos en la sección 3.9. Como se mencionó en esa sección, las métricas calculadas con negativos muestreados pueden ordenar a los modelos de forma distinta que las calculadas sobre el catálogo completo [39], por lo que resulta necesario verificar si las conclusiones de las secciones anteriores se mantienen en este último escenario, que es el más cercano al de un sistema desplegado.

En la Tabla 4.12 se presentan el NDCG@10 y el Recall@10 de los diecisiete modelos en catálogo completo, junto con el NDCG@10 obtenido con negativos muestreados y el puesto de cada modelo en cada columna. Los valores absolutos resultan mucho menores que en el otro protocolo, ya que cada lector cuenta con una mediana de 48.779 candidatos en lugar de 109, por lo que la comparación se centra en el orden de los modelos.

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

Se puede observar que el orden de los modelos cambia de forma considerable entre ambos protocolos (Figura 4.3). BPR-MF, que ocupaba el octavo lugar con negativos muestreados, obtiene el mayor NDCG@10 en catálogo completo, seguido por el híbrido conmutado y EASE. El Two-Tower, en cambio, desciende del segundo al sexto lugar y queda prácticamente empatado con ALS e Item-kNN. La parte inferior de la tabla, por su parte, se mantiene estable, ya que los modelos entrenados para predecir la puntuación vuelven a ubicarse por debajo de la popularidad, y PMF y NMF permanecen en el nivel del modelo aleatorio.

::figura ../informes/figuras/figura_4_3_protocolos.png | Figura 4.3. Puesto de cada modelo según su NDCG@10 con negativos muestreados (promedio de cinco semillas) y en catálogo completo (semilla 42).

Para determinar cuáles de estas diferencias son significativas, los cinco modelos con mayor NDCG@10 en este protocolo se comparan de a pares mediante el test de Wilcoxon por lector. En la Tabla 4.13 se presentan sus métricas, junto con el acierto en los libros sin y con historial y la proporción de libros sin historial en las listas que recomienda cada uno.

::tabla Tabla 4.13. Los cinco modelos con mayor NDCG@10 en catálogo completo (semilla 42): métricas de *ranking*, acierto en libros sin y con historial y proporción de libros sin historial en las listas recomendadas. Los modelos se entrenan nuevamente para esta comparación, por lo que sus valores pueden diferir de los de la Tabla 4.12, en particular en los modelos neuronales (sección 3.10). En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido | Libros sin historial en las listas |
|---|---|---|---|---|---|
| ALS | 0.0260 | 0.0203 | 0.0000 | 0.0145 | 0,0% |
| BPR-MF | **0.0304** | **0.0250** | 0.0000 | **0.0175** | 0,0% |
| EASE | 0.0290 | 0.0218 | 0.0000 | 0.0153 | 0,0% |
| Two-Tower | 0.0251 | 0.0159 | **0.0120** | 0.0117 | 4,1% |
| Híbrido conmutado | 0.0297 | 0.0228 | 0.0092 | 0.0140 | 3,4% |

Los resultados muestran que las diferencias entre BPR-MF, el híbrido conmutado y EASE no son significativas, con p-valores superiores a 0,5 en todos los pares, por lo que estos tres modelos conforman un primer grupo que no puede distinguirse. El híbrido conmutado supera tanto a ALS, con un p-valor menor a 0,001, como al Two-Tower, con un p-valor de 0,046, mientras que la diferencia entre ALS y el Two-Tower no resulta significativa (p = 0,49). De este modo, el híbrido es el único modelo que supera a ALS de forma significativa en ambos protocolos, ya que en catálogo completo ni BPR-MF ni EASE logran distinguirse de él, y el Two-Tower pierde la ventaja que tenía con negativos muestreados.

La comparación de los aciertos por segmento explica el descenso del Two-Tower. En catálogo completo, su acierto en los libros sin historial cae de forma marcada respecto del otro protocolo, ya que cada uno de estos libros deja de competir con cien libros elegidos al azar y pasa a competir con todo el catálogo, incluidos los demás libros nuevos. Aun así, el Two-Tower y el híbrido conmutado son los únicos modelos que recomiendan libros sin historial, mientras que los modelos basados en identificadores no aciertan ninguno. En los libros con historial, en cambio, el Two-Tower obtiene el menor acierto de los cinco modelos, por lo que su ventaja en los libros nuevos apenas compensa esa diferencia.

El híbrido conmutado, por su parte, conserva la mayor parte del acierto de ALS en los libros con historial y la mayor parte del acierto del Two-Tower en los libros sin historial, lo que explica que supere a ambos componentes en este protocolo. Con negativos muestreados, la pérdida del Two-Tower en los libros con historial resultaba pequeña frente a su ganancia en los libros nuevos, mientras que en catálogo completo esa pérdida pesa más, y la combinación con ALS se vuelve necesaria para aprovechar el contenido sin resignar precisión en el resto del catálogo.

Por último, el ascenso de BPR-MF se explica por su acierto en los libros con historial, que es el más alto de la Tabla 4.13, a pesar de que con negativos muestreados ese acierto era inferior al de ALS y EASE (Tabla 4.1). Este cambio de orden coincide con lo reportado en [39], donde se muestra que las métricas calculadas sobre un conjunto reducido de negativos pueden no reflejar el orden de los modelos sobre el catálogo completo. En consecuencia, las conclusiones que dependen de diferencias pequeñas entre modelos deben contrastarse en ambos protocolos, mientras que la ventaja del híbrido conmutado sobre ALS se mantiene en los dos.

## 4.9. Más allá de la precisión

En esta sección se analiza la composición de las listas recomendadas por cada modelo. Como se mencionó en la sección 3.9, un sistema puede obtener buenos valores de precisión recomendando siempre los mismos libros populares, por lo que las métricas de precisión no alcanzan para describir la utilidad de sus recomendaciones. Estas métricas se calculan en el protocolo de catálogo completo, ya que un conjunto reducido de candidatos limita artificialmente la variedad de libros que un modelo puede recomendar.

En la Tabla 4.14 se presentan la cobertura del catálogo, el índice de Gini, la novedad, la diversidad intra-lista y la serendipia de los diecisiete modelos. En la cobertura, la novedad y la diversidad, un valor más alto indica listas más variadas, mientras que en el índice de Gini indica una mayor concentración de las recomendaciones. La serendipia, por su parte, combina la variedad con la precisión, ya que solo considera los libros relevantes.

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

Se puede observar que todos los modelos concentran sus recomendaciones en una pequeña porción del catálogo. Con excepción del modelo aleatorio, ninguno recomienda más del 5,2% de los libros del universo, y el índice de Gini supera 0.98 en todos ellos. El caso extremo es el de la popularidad, que recomienda a todos los lectores los mismos libros y cubre apenas el 0,12% del catálogo.

Entre los modelos con mayor precisión, el Two-Tower presenta la mayor cobertura, cuatro veces superior a la de ALS, y una novedad también mayor, lo que indica que recomienda una mayor variedad de libros y de menor popularidad. BPR-MF muestra un comportamiento similar, mientras que ALS, EASE y los métodos de vecindad concentran sus listas en los libros más leídos, con valores de novedad cercanos a los de la popularidad. El híbrido conmutado, por su parte, se ubica mucho más cerca de ALS que del Two-Tower en ambas métricas, lo que indica que la mayor parte de sus recomendaciones proviene de ALS.

En el otro extremo, el modelo aleatorio, PMF y NMF obtienen los mayores valores de novedad, ya que recomiendan libros poco conocidos, aunque sin ninguna precisión (Tabla 4.12). El modelo *content-based* presenta, además, la menor diversidad de la tabla, dado que construye sus listas a partir de la similitud con el perfil del lector, lo que reúne libros de contenido parecido. En el resto de los modelos la diversidad intra-lista varía poco, por lo que no permite distinguirlos.

Por último, la serendipia ubica a BPR-MF en primer lugar, seguido por el Two-Tower y el híbrido conmutado, y luego por EASE y ALS. En consecuencia, el contenido no solo permite al Two-Tower recomendar libros nuevos, sino que también amplía la porción del catálogo que recomienda y la proporción de sus aciertos que no coinciden con lo que recomendaría la popularidad.

## 4.10. Robustez temporal

En esta sección se verifica si los resultados anteriores dependen de la fecha de corte elegida. Para ello, ALS, el Two-Tower y el híbrido conmutado se evalúan sobre la ventana temporal independiente descrita en la sección 3.3, que utiliza las interacciones hasta 2023 como entrenamiento y las de 2024 como evaluación. Los modelos conservan las configuraciones seleccionadas para la ventana original, sin reajustar sus hiperparámetros, por lo que la prueba mide también si esas configuraciones se trasladan a otro período.

Esta ventana comprende 14.194 interacciones de evaluación de 1.153 lectores. A diferencia del conjunto de test, el 21,0% de esos lectores no tiene historial en el entrenamiento, una situación similar a la de la partición de validación (sección 4.2), mientras que la proporción de interacciones sobre libros sin historial, del 21,1%, resulta cercana a la de las demás particiones. En la Tabla 4.15 se presentan los resultados obtenidos.

::tabla Tabla 4.15. ALS, el Two-Tower y el híbrido conmutado en la ventana temporal independiente, con entrenamiento hasta 2023 y evaluación sobre 2024 (negativos muestreados, promedio de tres semillas). En negrita, el mejor valor de cada columna. Elaboración propia.
| Modelo | NDCG@10 | Recall@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| ALS | 0.4647 | 0.4091 | 0.0060 | **0.3531** |
| Two-Tower | 0.4904 | 0.4528 | **0.2427** | 0.3181 |
| Híbrido conmutado | **0.4952** | **0.4536** | 0.1980 | 0.3291 |

Se puede observar que el patrón de la ventana original se repite. El Two-Tower supera a ALS en NDCG@10, con una diferencia significativa en las tres semillas, y el híbrido conmutado lo supera también en las tres, mientras que la diferencia entre el híbrido y el Two-Tower resulta significativa en solo una de ellas. La complementariedad entre los modelos también se mantiene, ya que el Two-Tower obtiene un acierto muy superior en los libros sin historial y ALS, el mayor acierto en los libros con historial, con el híbrido en una posición intermedia en ambos segmentos.

Los valores absolutos, en cambio, resultan menores que en test. Como se analizó en la sección 4.2, los modelos personalizados dejan en orden aleatorio los candidatos de los lectores sin historial, que en esta ventana representan más de la quinta parte del total. Por el mismo motivo, la ventaja del Two-Tower sobre ALS, de 0.026, resulta menor que en test, ya que esos lectores reciben la misma lista de todos los modelos personalizados y atenúan las diferencias entre ellos. En consecuencia, las conclusiones principales no dependen de la ventana temporal elegida, y las configuraciones seleccionadas se trasladan a otro período sin necesidad de reajuste.

## 4.11. Costo computacional

Por último, en esta sección se compara el costo computacional de los modelos, un aspecto relevante para su eventual implementación en un sistema real. En la Tabla 4.16 se presentan el tiempo de entrenamiento sobre el conjunto de entrenamiento completo, el tiempo de inferencia por lector sobre el catálogo completo, promediado sobre cincuenta lectores, y la cantidad de parámetros de cada modelo. Las mediciones se realizaron en la computadora descrita en la sección 3.11, sin GPU, y con implementaciones que no están optimizadas para producción, por lo que permiten comparar órdenes de magnitud y no constituyen valores de referencia.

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

En cuanto al entrenamiento, el Two-Tower es el modelo más costoso, con cerca de cinco minutos, seguido por EASE, mientras que ALS se entrena en menos de un segundo. El híbrido conmutado requiere entrenar ambos componentes, por lo que su costo es prácticamente el del Two-Tower. La variante de regresión del Two-Tower, en cambio, se entrena en menos de un minuto, ya que no utiliza negativos muestreados.

La inferencia, por su parte, resulta comparable entre los modelos. El Two-Tower ordena el catálogo completo para un lector en 33 milisegundos, ya que solo requiere multiplicar el *embedding* del lector por la matriz precalculada de los libros (sección 3.6), mientras que el híbrido conmutado, que debe ordenar el catálogo con ambos modelos y convertir sus posiciones en percentiles, demora unos 156 milisegundos, un valor similar al de EASE.

Respecto de la memoria, EASE es por lejos el modelo más pesado, ya que almacena una matriz densa de pesos entre todos los pares de libros, con más de dos mil millones de valores. El Two-Tower aprende 12,8 millones de parámetros, a los que se suman los *embeddings* precalculados de los resúmenes, que el modelo utiliza pero no aprende. El cálculo de estos *embeddings* con Sentence Transformers se realiza una única vez para todo el catálogo y no se incluye en la tabla.

En síntesis, el Two-Tower requiere un entrenamiento más costoso que los modelos de referencia, aunque del mismo orden que EASE y compatible con un reentrenamiento periódico, mientras que su costo de inferencia no representa una limitación para su uso en un sistema real.

# Capítulo 5 - Discusión

## 5.1. Verificación de la hipótesis

En este capítulo se discuten los resultados presentados en el Capítulo 4 a partir de la hipótesis planteada en la sección 1.6. Según ella, en un escenario de alta dispersión y con incorporación continua de novedades, un modelo Two-Tower que aprende conjuntamente de las interacciones y del contenido de los libros compite con los enfoques clásicos en la precisión global y los supera ampliamente en los libros sin historial de interacciones. Ambas partes de la hipótesis se analizan por separado, ya que su validez depende de aspectos distintos.

En cuanto a la precisión global, la primera parte de la hipótesis se confirma. Con negativos muestreados, el Two-Tower obtiene el mayor NDCG@10 entre los modelos individuales y supera a ALS, el mejor modelo de referencia, en las diez semillas evaluadas, con un intervalo de confianza que excluye el cero (sección 4.3). Esta ventaja se mantiene en la ventana temporal independiente (sección 4.10) y en los lectores con historial de la partición de validación (sección 4.2). En el catálogo completo, en cambio, el Two-Tower no se distingue estadísticamente de ALS y queda por debajo de BPR-MF y del híbrido conmutado (sección 4.8). Por lo tanto, el modelo compite con los enfoques clásicos en ambos protocolos, aunque solo los supera en el de negativos muestreados.

En los libros sin historial, la hipótesis se verifica con claridad. Los modelos que solo aprenden de las interacciones no pueden recomendar estos libros, mientras que el Two-Tower obtiene el mayor acierto de todos los modelos evaluados, dos veces y media superior al del modelo *content-based*, que no usa más que el resumen (sección 4.1). Lo mismo ocurre en la ventana temporal independiente y en el catálogo completo. En este último, los valores absolutos son mucho menores, pero el Two-Tower y el híbrido conmutado son los únicos de los cinco modelos evaluados que recomiendan libros nuevos.

Sin embargo, esta conclusión tiene dos matices. En primer lugar, la ventaja en los libros sin historial no proviene principalmente del texto del resumen, sino del autor y de la editorial, que vinculan a cada libro nuevo con los libros conocidos del mismo autor o de la misma editorial (sección 4.6). En segundo lugar, el modelo resigna parte del acierto en los libros con historial, lo que explica que su ventaja global dependa del protocolo y que, en el catálogo completo, haga falta combinarlo con ALS. Ambos se analizan en las secciones siguientes.

## 5.2. Complementariedad entre la señal colaborativa y el contenido

Dentro del Two-Tower, la señal colaborativa y el contenido cumplen funciones distintas. La ablación indica que el identificador del libro sostiene el desempeño en los libros con historial, mientras que el contenido es la única fuente de información para los libros nuevos (sección 4.6). Ambas partes son necesarias, ya que sin el contenido el Two-Tower queda por debajo de ALS, y sin el identificador tiene el menor acierto en los libros con historial de todas las variantes evaluadas.

Esta división de funciones tiene, además, un costo. Al incorporar el contenido, el modelo gana acierto en los libros sin historial, pero lo pierde en los libros con mucho historial, donde la señal colaborativa es más precisa, como se anticipó en la sección 2.7. El mismo compromiso se observa entre el Two-Tower y ALS, cuyas curvas de acierto se cruzan alrededor de las veinte interacciones por libro (sección 4.4). Por eso, ningún modelo individual tiene el mejor resultado en todos los segmentos del catálogo, lo que motiva la combinación de ambos enfoques.

Sin embargo, la forma de combinarlos es decisiva. El híbrido ponderado y la fusión de percentiles, que promedian las señales de ambos modelos, no aprovechan la complementariedad, ya que el modelo colaborativo asigna a los libros nuevos el puntaje más bajo y el promedio les impide alcanzar las primeras posiciones (secciones 3.7 y 4.7). El híbrido conmutado, en cambio, asigna cada libro al modelo adecuado según su historial, en línea con la clasificación de Burke [35], y es el único modelo cuya ventaja sobre ALS es significativa en los dos protocolos. En otras palabras, cuando cada modelo se especializa en una parte distinta del catálogo, es mejor repartir los libros entre ellos que promediar sus señales.

Por otro lado, no todas las fuentes de contenido son igualmente útiles. El resumen aporta información sobre los libros nuevos, pero esa información se superpone en gran parte con la del autor y la editorial, de modo que quitarlo no cambia el desempeño de la configuración final (sección 4.6). Distinto es el caso del autor, que beneficia mucho a los libros nuevos de autores conocidos, ya que les transfiere la representación aprendida con los demás libros del mismo autor, aunque perjudica a los de autores desconocidos. Así, el valor del contenido está, sobre todo, en conectar a cada libro nuevo con lo que el modelo ya aprendió de otros libros.

Las críticas de los lectores ilustran el caso opuesto. Ningún libro sin interacciones tiene críticas, por lo que esta fuente solo está disponible donde el modelo menos la necesita: mejora el acierto en los libros con historial, pero lo reduce en los libros nuevos (sección 4.5). Esto es coherente con las revisiones que cuestionan el aporte de las reseñas a la recomendación [34], y agrega un argumento estructural, ya que una fuente de contenido generada por los propios usuarios no puede, por construcción, resolver el *cold-start* de ítem.

## 5.3. Predicción de *rating* frente a *ranking*

Otro hallazgo del trabajo es la distancia entre la capacidad de predecir puntuaciones y la de ordenar los libros. Los modelos entrenados para predecir la puntuación quedan, en la tarea de *ranking*, por debajo del modelo de popularidad, que recomienda la misma lista a todos los lectores (sección 4.1). BaselineOnly, por ejemplo, tiene el menor error de predicción de todos los modelos, pero ocupa el undécimo lugar en NDCG@10, mientras que PMF y NMF ordenan los libros casi como el modelo aleatorio.

La causa está en la forma en que estos modelos arman sus listas. Al ordenar los candidatos según la puntuación estimada, los libros con muy pocas interacciones, cuyas estimaciones son poco confiables, pueden recibir predicciones extremas y ocupar las primeras posiciones, en especial en los modelos sin sesgos, como PMF. A esto se suma que el entrenamiento solo considera los pares observados, por lo que el modelo no aprende a distinguir los libros que el lector realmente leería de los que nunca consideró, tal como se advierte en la literatura [10].

La comparación entre las variantes del Two-Tower y de Neural CF refuerza esta conclusión. En el Two-Tower, con la misma arquitectura y la misma información, la variante entrenada para predecir la puntuación alcanza menos de la mitad del NDCG@10 de la entrenada para ordenar, y en Neural CF la brecha es menor pero va en el mismo sentido (sección 4.3). Además, el error de la variante de *ranking* se debe sobre todo a la escala de su salida, ya que una transformación lineal que no modifica el orden de los libros lo ubica dentro del rango de los modelos de regresión (Anexo B). Por lo tanto, para la recomendación *top-N*, el objetivo de entrenamiento pesa más que la arquitectura, y la evaluación debe hacerse con métricas de *ranking* antes que con métricas de error.

## 5.4. Dependencia del protocolo de evaluación

El protocolo de evaluación cambia las conclusiones sobre los modelos. Con negativos muestreados, el Two-Tower ocupa el segundo lugar y BPR-MF el octavo, mientras que en el catálogo completo BPR-MF pasa al primer lugar y el Two-Tower baja al sexto (sección 4.8 y Figura 4.3). Este cambio de orden es el que advierte la literatura: las métricas calculadas sobre un conjunto reducido de negativos no necesariamente reflejan el orden de los modelos sobre el catálogo completo [39].

En el caso del Two-Tower, la diferencia entre ambos protocolos se concentra en los libros sin historial. Con negativos muestreados, cada libro nuevo compite con un centenar de libros elegidos al azar, que en su mayoría pertenecen a la cola larga del catálogo, por lo que un libro reciente de un autor conocido se destaca con facilidad. En el catálogo completo, en cambio, compite con todos los libros del universo, incluidos los demás libros nuevos, y su acierto cae mucho. Por lo tanto, el protocolo de negativos muestreados tiende a sobrestimar el beneficio práctico del contenido en los libros nuevos, aunque la ventaja frente a los modelos que no pueden recomendarlos se mantiene en ambos casos.

Por otro lado, la composición de las particiones también condiciona la lectura de los resultados. En validación, más de un tercio de los lectores no tiene historial, lo que reduce los valores absolutos de todos los modelos personalizados y ubica a la popularidad en el primer lugar (sección 4.2). Esta composición no altera la selección de configuraciones, ya que afecta por igual a todas las variantes de un mismo modelo, pero muestra que comparar valores absolutos entre particiones sin considerar su composición puede conducir a conclusiones equivocadas.

Por eso, este trabajo refuerza la recomendación de evaluar los modelos con más de un protocolo y de contrastar sus diferencias con tests estadísticos. Entre las comparaciones que involucran al modelo propuesto y a ALS, la ventaja del híbrido conmutado sobre ALS es la única que se sostiene en ambos protocolos, en la ventana temporal independiente y en todas las semillas evaluadas, por lo que es la conclusión más robusta del trabajo desde el punto de vista práctico.

## 5.5. Limitaciones

Lo discutido hasta aquí tiene algunas limitaciones que conviene precisar. En primer lugar, el universo de evaluación se define como el conjunto de libros con resumen y al menos una interacción en todo el período observado (sección 3.4). Esta condición utiliza información posterior al corte temporal, ya que los libros sin interacciones en el entrenamiento forman parte del universo justamente porque alguien los leyó durante el período de evaluación. Además, el detalle de los libros, incluido el resumen, solo se extrajo para los libros con al menos una puntuación, así que los libros del catálogo que nadie puntuó tampoco están en el universo. Ambas condiciones se aplican por igual a todos los modelos, pero favorecen a los que recomiendan libros nuevos, que no deben competir con las novedades que nadie leyó. Sin embargo, el catálogo resultante no reproduce exactamente el de un sistema desplegado, en el que las novedades se suman de a poco, por lo que el acierto en los libros sin historial debe leerse como una estimación obtenida bajo estas condiciones.

En segundo lugar, ninguno de los modelos personalizados resuelve el *cold-start* de lector. Como la torre del lector del Two-Tower solo usa su identificador, un lector sin historial recibe sus candidatos en orden aleatorio, mientras que el modelo de popularidad logra con esos lectores un desempeño muy superior (sección 4.4). En un sistema real, este caso puede resolverse recurriendo a la popularidad hasta que el lector registre sus primeras lecturas, aunque este trabajo no incorpora atributos del lector que permitan personalizar esas primeras recomendaciones, ya que la información personal se elimina durante la seudonimización (sección 3.2).

En tercer lugar, los datos provienen de una única comunidad de lectura en español, y la generalización de los resultados a otras plataformas, idiomas o dominios no está garantizada. Por otro lado, la fecha de cada interacción corresponde a su registro en la plataforma y no al momento de la lectura, y una parte importante de las puntuaciones se carga en lotes, al reconstruir lecturas pasadas (sección 3.1). Por eso, la separación temporal ordena las interacciones según su registro. Algo parecido ocurre con las críticas, que no tienen una fecha absoluta: su filtrado se basa en el par (lector, libro) del entrenamiento y no en la fecha en que fueron escritas. Esta aproximación puede incluir críticas escritas después del corte sobre lecturas anteriores, lo que, en todo caso, favorecería a las variantes con críticas, que de todos modos no mejoran al modelo propuesto.

Por último, algunas decisiones metodológicas limitan el alcance de las comparaciones. El ajuste de hiperparámetros sigue un barrido por coordenadas y no una búsqueda exhaustiva, aunque se aplica con el mismo procedimiento a todos los modelos (sección 3.8). El resultado del Two-Tower con una misma semilla varía levemente según los modelos entrenados antes en la misma ejecución, y las comparaciones en el catálogo completo se realizan con una única semilla, por lo que las diferencias cercanas al umbral de significancia, como la del híbrido conmutado frente al Two-Tower en ese protocolo, deben interpretarse con cautela. A esto se suma que el Two-Tower trata toda puntuación como una señal positiva, de modo que aprende qué libros leerá cada lector más que cuáles valorará mejor. De hecho, si solo se consideran relevantes los libros puntuados con 7 o más (semilla 42), el modelo conserva su ventaja sobre ALS en Recall@10 y en los libros sin historial, pero su diferencia en NDCG@10 deja de ser significativa, mientras que el híbrido conmutado sigue superando a ALS en ambas métricas. Del mismo modo, la robustez temporal solo se verifica en una ventana adicional, y el costo computacional se mide en una sola computadora, con implementaciones que no están optimizadas para producción.

# Capítulo 6 - Conclusiones

## 6.1. Conclusiones

En este capítulo se presentan las conclusiones del trabajo a partir del objetivo y de la hipótesis planteados en el Capítulo 1, junto con las líneas de trabajo futuro que surgen de sus resultados. El objetivo general de esta tesis es comparar un modelo Two-Tower, que integra señales colaborativas y de contenido, con los principales enfoques de recomendación sobre un conjunto de datos propio de lectura en español, con especial atención a los libros sin historial de interacciones. Para ello, el modelo se compara con catorce modelos de referencia, en igualdad de condiciones y bajo dos protocolos de evaluación.

El primer aporte del trabajo es el propio conjunto de datos, construido a partir de quelibroleo.com, que reúne las puntuaciones y las críticas de más de diez mil lectores junto con los metadatos y los resúmenes de los libros, seudonimizado conforme a la normativa de protección de datos personales. Sobre este conjunto se define un protocolo común, en el que todos los modelos se entrenan y evalúan sobre los mismos libros, respetan la misma separación temporal y se ajustan con el mismo procedimiento. De este modo, las diferencias observadas pueden atribuirse a los modelos y no a las condiciones de la comparación, algo que muchas evaluaciones del área no garantizan, por ejemplo, cuando el modelo propuesto se ajusta con más esfuerzo que los modelos de referencia [7].

En cuanto a la hipótesis, los resultados la confirman en sus dos partes. En la precisión global, el Two-Tower compite con los enfoques clásicos, ya que con negativos muestreados supera a ALS, el mejor modelo de referencia, en las diez semillas evaluadas y en la ventana temporal independiente, mientras que en el catálogo completo no se distingue estadísticamente de él. En los libros sin historial, la ventaja es clara, ya que los modelos basados en identificadores no pueden recomendarlos y el Two-Tower obtiene el mayor acierto de todos los modelos, dos veces y media superior al del modelo *content-based*. Esta ventaja se repite en la ventana temporal independiente y, aunque con valores mucho menores, también en el catálogo completo.

Sin embargo, las ablaciones muestran que la capacidad de recomendar libros nuevos no proviene principalmente del texto del resumen, sino del autor y de la editorial, que vinculan cada libro nuevo con libros ya conocidos. El resumen contiene información útil sobre estos libros, pero en la configuración final esa información se superpone con la de ambos atributos, por lo que su aporte adicional queda dentro del margen de ruido.

El autor, en particular, mejora mucho el acierto en los libros nuevos de autores conocidos, pero lo empeora en los de autores que no aparecen en el entrenamiento, por lo que no beneficia a todos los libros nuevos por igual. Por lo tanto, el contenido es útil, sobre todo, en la medida en que conecta a un libro nuevo con la información colaborativa que ya existe.

Las críticas de los lectores, en cambio, dependen del mismo historial que el modelo busca reemplazar. Si bien contienen información útil y mejoran el acierto en los libros con historial, ningún libro sin interacciones en el entrenamiento tiene críticas utilizables, por lo que no ayudan justamente en el segmento donde haría falta más información. Esta conclusión no depende de la forma de representarlas, ya que todas las variantes evaluadas repiten el mismo patrón, sino de su disponibilidad, por lo que alcanza a cualquier fuente de contenido generada por los propios usuarios.

Por otro lado, la señal colaborativa y el contenido son complementarios según el historial de cada libro. El Two-Tower supera a ALS en los libros con hasta veinte interacciones y ALS lo supera a partir de ese punto, por lo que ningún modelo individual obtiene el mejor resultado en todo el catálogo. El híbrido conmutado, que asigna cada libro a uno de los dos modelos según su historial, es el único modelo que supera a ALS de forma significativa en ambos protocolos, mientras que las combinaciones que promedian los puntajes o los percentiles de ambos enfoques pierden la capacidad de recomendar libros nuevos. Así, cuando dos modelos se especializan en segmentos distintos del catálogo, conviene elegir entre ellos antes que promediarlos.

Desde el punto de vista metodológico, el trabajo muestra que el orden de los modelos depende del protocolo de evaluación. BPR-MF pasa del octavo lugar con negativos muestreados al primero en el catálogo completo, mientras que el Two-Tower desciende del segundo al sexto, en línea con lo reportado en la literatura [39].

De la misma forma, predecir bien la puntuación no garantiza un buen ordenamiento, ya que los modelos con menor error de predicción quedan por debajo de la popularidad en las métricas de *ranking*, y el propio Two-Tower, entrenado para predecir la puntuación, obtiene menos de la mitad del NDCG@10 de su versión de *ranking*. Por eso, las conclusiones sobre un sistema de recomendación deben contrastarse con más de un protocolo y con métricas de *ranking*.

Además, el contenido tiene efectos que las métricas de precisión no reflejan. El Two-Tower recomienda una porción del catálogo cuatro veces mayor que la de ALS, con libros menos populares, y es el segundo modelo con mayor serendipia. Su entrenamiento es el más lento de la comparación, aunque del mismo orden que el de EASE y compatible con un reentrenamiento periódico, mientras que su inferencia sobre el catálogo completo demora unos 33 milisegundos por lector, por lo que no representa una limitación para su uso en un sistema real.

En resumen, en un dominio con alta dispersión y novedades constantes como el de los libros, un modelo que combina la señal colaborativa con el contenido permite llegar a los libros que los métodos clásicos no pueden recomendar, sin resignar precisión global frente a ALS. Aun así, su ventaja en el protocolo más exigente depende de combinarlo con un modelo colaborativo, por lo que, para un sistema real, la alternativa más robusta de las evaluadas es el híbrido conmutado, cuya ventaja sobre ALS se mantiene en ambos protocolos, en la ventana temporal independiente y en todas las semillas evaluadas.

## 6.2. Trabajo futuro

Los resultados y las limitaciones de este trabajo abren distintas líneas de trabajo futuro. En primer lugar, ninguno de los modelos personalizados resuelve el *cold-start* de lector, ya que un lector sin historial recibe sus candidatos en un orden aleatorio, mientras que el modelo de popularidad obtiene con esos lectores un desempeño muy superior (sección 4.4). Una extensión directa es que el híbrido conmutado considere también el historial del lector y utilice la popularidad hasta que el lector registre sus primeras lecturas. Para personalizar esas primeras recomendaciones, la torre del lector podría incorporar información que el propio lector aporte al registrarse, como sus géneros o autores preferidos.

En segundo lugar, el autor perjudica a los libros nuevos de autores que no aparecen en el entrenamiento, que reciben un vector nulo y quedan más abajo en el ordenamiento (sección 4.6). Como aplicar *dropout* a los atributos durante el entrenamiento no mejora el resultado (Anexo B), una alternativa es construir una representación para esos autores a partir de la información disponible, por ejemplo, con el contenido de sus libros o con los demás autores de la misma editorial, en lugar de utilizar un vector nulo.

En tercer lugar, las críticas contienen información útil, pero su disponibilidad depende del historial del libro (sección 4.5). En lugar de incorporarlas a la representación del libro, podrían utilizarse solo durante el entrenamiento, por ejemplo, para que la representación del resumen aprenda a anticipar la opinión de los lectores. De esta forma, un libro nuevo podría aprovechar lo que el modelo aprende de las críticas sin necesidad de tenerlas.

Por otro lado, el modelo utiliza los *embeddings* del resumen calculados con un modelo de Sentence Transformers que no se ajusta durante el entrenamiento, y en la configuración final el aporte adicional del resumen queda dentro del margen de ruido. Ajustar el codificador de texto a la tarea, o utilizar modelos de lenguaje de mayor tamaño, podría extraer del resumen información que hoy no aportan el autor ni la editorial. Del mismo modo, otros atributos del libro, como el año de edición, podrían ayudar a distinguir las novedades de los libros más antiguos de la cola larga, cuyo comportamiento es muy distinto (sección 4.4).

En cuanto al híbrido conmutado, su criterio utiliza un umbral fijo sobre el historial del libro y combina los dos ordenamientos en una única lista mediante percentiles, por lo que pierde parte del acierto de cada componente en su propio segmento (sección 4.4). Aprender este criterio a partir de los datos, o combinar ambos modelos dentro de una misma arquitectura que pondere cada fuente según el historial del libro, podría reducir esa pérdida.

Por último, los resultados provienen de una única comunidad de lectura en español, con una sola ventana temporal adicional y una única semilla en el catálogo completo (sección 5.5). Repetir el análisis en otras plataformas, idiomas o dominios que suman novedades todo el tiempo, y con más ventanas temporales y semillas, permitiría verificar en qué medida las conclusiones se generalizan. Además, una evaluación en línea con usuarios reales, en la que las novedades se incorporen al catálogo de forma progresiva, permitiría medir el beneficio práctico de recomendar libros nuevos, que el protocolo de negativos muestreados tiende a sobrestimar (sección 5.4).

# Capítulo 7 - Bibliografía

[1] C. C. Aggarwal, Recommender Systems: The Textbook. Cham, Suiza: Springer, 2016.

[2] C.-N. Ziegler, S. M. McNee, J. A. Konstan, y G. Lausen, “Improving recommendation lists through topic diversification,” en Proc. 14th Int. Conf. World Wide Web (WWW), Chiba, Japón, 2005, pp. 22–32.

[3] M. Wan y J. McAuley, “Item recommendation on monotonic behavior chains,” en Proc. 12th ACM Conf. Recommender Systems (RecSys), Vancouver, Canadá, 2018, pp. 86–94.

[4] A. I. Schein, A. Popescul, L. H. Ungar, y D. M. Pennock, “Methods and metrics for cold-start recommendations,” en Proc. 25th Annual Int. ACM SIGIR Conf. Research and Development in Information Retrieval, Tampere, Finlandia, 2002, pp. 253–260.

[5] P. Covington, J. Adams, y E. Sargin, “Deep neural networks for YouTube recommendations,” en Proc. 10th ACM Conf. Recommender Systems (RecSys), Boston, MA, EE. UU., 2016, pp. 191–198.

[6] X. Yi, J. Yang, L. Hong, D. Z. Cheng, L. Heldt, A. Kumthekar, Z. Zhao, L. Wei, y E. Chi, “Sampling-bias-corrected neural modeling for large corpus item recommendations,” en Proc. 13th ACM Conf. Recommender Systems (RecSys), Copenhague, Dinamarca, 2019, pp. 269–277.

[7] M. Ferrari Dacrema, P. Cremonesi, y D. Jannach, “Are we really making much progress? A worrying analysis of recent neural recommendation approaches,” en Proc. 13th ACM Conf. Recommender Systems (RecSys), Copenhague, Dinamarca, 2019, pp. 101–109.

[8] G. Adomavicius y A. Tuzhilin, “Toward the next generation of recommender systems: A survey of the state-of-the-art and possible extensions,” IEEE Transactions on Knowledge and Data Engineering, vol. 17, no. 6, pp. 734–749, 2005.

[9] Y. Hu, Y. Koren, y C. Volinsky, “Collaborative filtering for implicit feedback datasets,” en Proc. 8th IEEE Int. Conf. Data Mining (ICDM), Pisa, Italia, 2008, pp. 263–272.

[10] P. Cremonesi, Y. Koren, y R. Turrin, “Performance of recommender algorithms on top-N recommendation tasks,” en Proc. 4th ACM Conf. Recommender Systems (RecSys), Barcelona, España, 2010, pp. 39–46.

[11] Y.-J. Park y A. Tuzhilin, “The long tail of recommender systems and how to leverage it,” en Proc. 2nd ACM Conf. Recommender Systems (RecSys), Lausana, Suiza, 2008, pp. 11–18.

[12] D. Goldberg, D. Nichols, B. M. Oki, y D. Terry, “Using collaborative filtering to weave an information tapestry,” Communications of the ACM, vol. 35, no. 12, pp. 61–70, 1992.

[13] P. Resnick, N. Iacovou, M. Suchak, P. Bergstrom, y J. Riedl, “GroupLens: An open architecture for collaborative filtering of netnews,” en Proc. 1994 ACM Conf. Computer Supported Cooperative Work (CSCW), Chapel Hill, NC, EE. UU., 1994, pp. 175–186.

[14] J. L. Herlocker, J. A. Konstan, A. Borchers, y J. Riedl, “An algorithmic framework for performing collaborative filtering,” en Proc. 22nd Annual Int. ACM SIGIR Conf. Research and Development in Information Retrieval, Berkeley, CA, EE. UU., 1999, pp. 230–237.

[15] B. Sarwar, G. Karypis, J. Konstan, y J. Riedl, “Item-based collaborative filtering recommendation algorithms,” en Proc. 10th Int. Conf. World Wide Web (WWW), Hong Kong, China, 2001, pp. 285–295.

[16] Y. Koren, “Factor in the neighbors: Scalable and accurate collaborative filtering,” ACM Transactions on Knowledge Discovery from Data, vol. 4, no. 1, pp. 1–24, 2010.

[17] Y. Koren, R. Bell, y C. Volinsky, “Matrix factorization techniques for recommender systems,” Computer, vol. 42, no. 8, pp. 30–37, 2009.

[18] R. Salakhutdinov y A. Mnih, “Probabilistic matrix factorization,” en Advances in Neural Information Processing Systems 20 (NIPS), Vancouver, Canadá, 2008, pp. 1257–1264.

[19] X. Luo, M. Zhou, Y. Xia, y Q. Zhu, “An efficient non-negative matrix-factorization-based approach to collaborative filtering for recommender systems,” IEEE Transactions on Industrial Informatics, vol. 10, no. 2, pp. 1273–1284, 2014.

[20] S. Rendle, C. Freudenthaler, Z. Gantner, y L. Schmidt-Thieme, “BPR: Bayesian personalized ranking from implicit feedback,” en Proc. 25th Conf. Uncertainty in Artificial Intelligence (UAI), Montreal, Canadá, 2009, pp. 452–461.

[21] H. Steck, “Embarrassingly shallow autoencoders for sparse data,” en Proc. World Wide Web Conf. (WWW), San Francisco, CA, EE. UU., 2019, pp. 3251–3257.

[22] S. Zhang, L. Yao, A. Sun, y Y. Tay, “Deep learning based recommender system: A survey and new perspectives,” ACM Computing Surveys, vol. 52, no. 1, pp. 1–38, 2019.

[23] X. He, L. Liao, H. Zhang, L. Nie, X. Hu, y T.-S. Chua, “Neural collaborative filtering,” en Proc. 26th Int. Conf. World Wide Web (WWW), Perth, Australia, 2017, pp. 173–182.

[24] S. Rendle, W. Krichene, L. Zhang, y J. Anderson, “Neural collaborative filtering vs. matrix factorization revisited,” en Proc. 14th ACM Conf. Recommender Systems (RecSys), 2020, pp. 240–248.

[25] P.-S. Huang, X. He, J. Gao, L. Deng, A. Acero, y L. Heck, “Learning deep structured semantic models for web search using clickthrough data,” en Proc. 22nd ACM Int. Conf. Information and Knowledge Management (CIKM), San Francisco, CA, EE. UU., 2013, pp. 2333–2338.

[26] M. Volkovs, G. Yu, y T. Poutanen, “DropoutNet: Addressing cold start in recommender systems,” en Advances in Neural Information Processing Systems 30 (NIPS), Long Beach, CA, EE. UU., 2017.

[27] P. Lops, M. de Gemmis, y G. Semeraro, “Content-based recommender systems: State of the art and trends,” en Recommender Systems Handbook, F. Ricci, L. Rokach, B. Shapira, y P. B. Kantor, Eds. Boston, MA, EE. UU.: Springer, 2011, pp. 73–105.

[28] K. Spärck Jones, “A statistical interpretation of term specificity and its application in retrieval,” Journal of Documentation, vol. 28, no. 1, pp. 11–21, 1972.

[29] J. Devlin, M.-W. Chang, K. Lee, y K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” en Proc. 2019 Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT), Minneapolis, MN, EE. UU., 2019, pp. 4171–4186.

[30] N. Reimers e I. Gurevych, “Sentence-BERT: Sentence embeddings using siamese BERT-networks,” en Proc. 2019 Conf. Empirical Methods in Natural Language Processing (EMNLP), Hong Kong, China, 2019, pp. 3982–3992.

[31] N. Reimers e I. Gurevych, “Making monolingual sentence embeddings multilingual using knowledge distillation,” en Proc. 2020 Conf. Empirical Methods in Natural Language Processing (EMNLP), 2020, pp. 4512–4525.

[32] J. McAuley y J. Leskovec, “Hidden factors and hidden topics: Understanding rating dimensions with review text,” en Proc. 7th ACM Conf. Recommender Systems (RecSys), Hong Kong, China, 2013, pp. 165–172.

[33] L. Zheng, V. Noroozi, y P. S. Yu, “Joint deep modeling of users and items using reviews for recommendation,” en Proc. 10th ACM Int. Conf. Web Search and Data Mining (WSDM), Cambridge, Reino Unido, 2017, pp. 425–434.

[34] N. Sachdeva y J. McAuley, “How useful are reviews for recommendation? A critical review and potential improvements,” en Proc. 43rd Int. ACM SIGIR Conf. Research and Development in Information Retrieval, 2020, pp. 1845–1848.

[35] R. Burke, “Hybrid recommender systems: Survey and experiments,” User Modeling and User-Adapted Interaction, vol. 12, no. 4, pp. 331–370, 2002.

[36] M. Kula, “Metadata embeddings for user and item cold-start recommendations,” en Proc. 2nd Workshop on New Trends on Content-Based Recommender Systems (CBRecSys), Viena, Austria, 2015, pp. 14–21.

[37] J. L. Herlocker, J. A. Konstan, L. G. Terveen, y J. T. Riedl, “Evaluating collaborative filtering recommender systems,” ACM Transactions on Information Systems, vol. 22, no. 1, pp. 5–53, 2004.

[38] P. G. Campos, F. Díez, y I. Cantador, “Time-aware recommender systems: A comprehensive survey and analysis of existing evaluation protocols,” User Modeling and User-Adapted Interaction, vol. 24, no. 1–2, pp. 67–119, 2014.

[39] W. Krichene y S. Rendle, “On sampled metrics for item recommendation,” en Proc. 26th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining (KDD), 2020, pp. 1748–1757.

[40] K. Järvelin y J. Kekäläinen, “Cumulated gain-based evaluation of IR techniques,” ACM Transactions on Information Systems, vol. 20, no. 4, pp. 422–446, 2002.

[41] M. Ge, C. Delgado-Battenfeld, y D. Jannach, “Beyond accuracy: Evaluating recommender systems by coverage and serendipity,” en Proc. 4th ACM Conf. Recommender Systems (RecSys), Barcelona, España, 2010, pp. 257–260.

[42] T. Zhou, Z. Kuscsik, J.-G. Liu, M. Medo, J. R. Wakeling, y Y.-C. Zhang, “Solving the apparent diversity-accuracy dilemma of recommender systems,” Proceedings of the National Academy of Sciences, vol. 107, no. 10, pp. 4511–4515, 2010.

[43] Ley N.º 25.326 de Protección de los Datos Personales, Boletín Oficial de la República Argentina, 2 nov. 2000.

[44] A. Narayanan y V. Shmatikov, “Robust de-anonymization of large sparse datasets,” en Proc. 2008 IEEE Symp. Security and Privacy (SP), Oakland, CA, EE. UU., 2008, pp. 111–125.

[45] D. P. Kingma y J. Ba, “Adam: A method for stochastic optimization,” en Proc. 3rd Int. Conf. Learning Representations (ICLR), San Diego, CA, EE. UU., 2015.

[46] F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.

[47] B. Efron y R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, EE. UU.: Chapman & Hall, 1993.

[48] W. McKinney, “Data structures for statistical computing in Python,” en Proc. 9th Python in Science Conf. (SciPy), Austin, TX, EE. UU., 2010, pp. 56–61.

[49] C. R. Harris, K. J. Millman, S. J. van der Walt et al., “Array programming with NumPy,” Nature, vol. 585, no. 7825, pp. 357–362, 2020.

[50] P. Virtanen, R. Gommers, T. E. Oliphant et al., “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” Nature Methods, vol. 17, pp. 261–272, 2020.

[51] N. Hug, “Surprise: A Python library for recommender systems,” Journal of Open Source Software, vol. 5, no. 52, p. 2174, 2020.

[52] B. Frederickson, “Implicit: Fast Python collaborative filtering for implicit datasets,” 2017. [En línea]. Disponible: https://github.com/benfred/implicit

[53] F. Chollet et al., “Keras,” 2015. [En línea]. Disponible: https://keras.io

[54] A. Paszke, S. Gross, F. Massa et al., “PyTorch: An imperative style, high-performance deep learning library,” en Advances in Neural Information Processing Systems 32 (NeurIPS), Vancouver, Canadá, 2019, pp. 8024–8035.

[55] Keras Team, “Keras Recommenders,” 2025. [En línea]. Disponible: https://github.com/keras-team/keras-rs

[56] J. M. Pérez, M. Rajngewerc, J. C. Giudici, D. A. Furman, F. Luque, L. Alonso Alemany, y M. V. Martínez, “pysentimiento: A Python toolkit for opinion mining and social NLP tasks,” arXiv:2106.09462, 2021.

# Apéndices o Anexos

## Anexo A. Ajuste de hiperparámetros

En este anexo se presenta la configuración final de cada modelo y el detalle del ajuste de hiperparámetros de los modelos de referencia, que se resume en la Tabla 3.7. Todas las pruebas siguen el procedimiento descrito en la sección 3.8, por lo que se realizan sobre la partición de validación, con la semilla 42, y las configuraciones se seleccionan según el NDCG@10 en los modelos que ordenan y según el RMSE en los que predicen la puntuación.

En la Tabla A.1 se presenta la configuración final de cada modelo, incluidos los valores que no forman parte del ajuste, como la arquitectura de los modelos neuronales o los valores por defecto de las bibliotecas utilizadas. Los valores de los modelos de referencia provienen del ajuste que se detalla a continuación, mientras que los del Two-Tower se definen a partir de las pruebas del Anexo B. En el caso del híbrido conmutado, el umbral se selecciona en validación (Tabla 3.5), y sus componentes conservan las configuraciones finales de ALS y del Two-Tower.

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
| *Content-based* | Resumen codificado con paraphrase-multilingual-mpnet-base-v2; perfil del lector como suma de los *embeddings* de sus libros, ponderados por la puntuación; orden por similitud con el perfil |
| Two-Tower (regresión) | Misma arquitectura que el Two-Tower (*ranking*); error cuadrático medio, sin negativos; 10 épocas; sin regularización |
| Two-Tower (*ranking*) | Espacio común de 128 dimensiones; resumen y género procesados por una red densa de 128, 64 y 64 unidades; autor y editorial de 32 dimensiones; identificador de 64 dimensiones; *dropout* de *cold-start* 0,3; pérdida BPR con 8 negativos por positivo; Adam con tasa de aprendizaje 0,001; lotes de 8.192; 10 épocas; regularización L2 10⁻⁵ |
| Híbrido conmutado | Two-Tower en los libros con hasta 10 interacciones y ALS en el resto, con sus configuraciones finales; combinación por percentiles; SVD para la predicción de puntuaciones |

Las Tablas A.2 y A.3 presentan los resultados de cada prueba, separados según la métrica de selección. En cada modelo, la primera fila corresponde al punto de partida, y las siguientes, a las variaciones de un hiperparámetro por vez, junto con su diferencia respecto de ese punto de partida. Cuando un modelo necesita más de una ronda, cada una parte de la mejor configuración de la anterior, que se indica en una nueva fila de punto de partida.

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

En los modelos que se seleccionan por NDCG@10, el cambio más importante se da en Popularidad, ya que aumentar el peso del prior de 20 a 2.000 mejora el NDCG@10 en 0.059, y a partir de ese valor la curva se aplana, por lo que se adopta el menor de los valores equivalentes. EASE también mejora con una regularización más fuerte, mientras que utilizar las puntuaciones como valores de la matriz lo empeora en 0.038, algo coherente con un modelo pensado para *feedback* implícito. Además, en el modelo *content-based*, ordenar los candidatos según su similitud con el perfil del lector mejora el NDCG@10 en 0.049, una diferencia que se confirma en las tres semillas.

En el resto de los modelos, las variaciones exploradas modifican poco el resultado. En User-kNN y BPR-MF se adoptan una contracción de 1.000 y una tasa de aprendizaje de 0,005, con mejoras de 0.002 y 0.003, respectivamente. En Item-kNN y ALS, en cambio, las mejores variaciones superan a la configuración inicial por menos de 0.002, por lo que se conserva esta última, mientras que en Neural CF ninguna de las variaciones la mejora.

En el caso de ALS, la segunda ronda explora el peso de la confianza, que la primera no incluye, combinado con la cantidad de factores, y tampoco encuentra una mejora mayor. En todos los casos, estas diferencias son muy menores que la ventaja del Two-Tower sobre ALS en validación (sección 4.2), por lo que no modifican las conclusiones del trabajo.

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

En los modelos que se seleccionan por RMSE, el ajuste tiene un efecto mayor. PMF y NMF parten de un error alto, ya que con pocas épocas no llegan a converger, y necesitan tres rondas, con más épocas y una regularización más fuerte, para reducirlo. PMF baja su RMSE de 2.10 a 1.89, mientras que NMF obtiene su mejor resultado, de 1.82, al incorporar los sesgos del lector y del libro.

Sin embargo, esta variante es inestable al evaluarla con tres semillas, ya que una de las ejecuciones diverge, por lo que se adopta la variante sin sesgos, que obtiene un RMSE de 1.88 con muy poca variación entre semillas. SVD y Neural CF de regresión, por otro lado, cambian poco con el ajuste, ya que la única mejora es la reducción de los factores de SVD de 50 a 20.

Por último, el modelo aleatorio no tiene hiperparámetros, y BaselineOnly se utiliza con los valores por defecto de surprise, ya que su función es medir cuánto de la puntuación se explica sin modelar la interacción entre lector y libro (sección 3.5). Aun sin ajuste, BaselineOnly obtiene en validación el menor RMSE de todos los modelos, con 1.80, al igual que en test (Tabla 4.2).

## Anexo B. Pruebas realizadas sobre el Two-Tower

En este anexo se presentan los resultados de todas las pruebas realizadas sobre el Two-Tower, que se resumen en la Tabla 3.8, junto con la calibración de la salida de los modelos de *ranking*. Como se describió en la sección 3.8, las pruebas se realizan en validación y de forma secuencial, por lo que cada grupo se compara con la configuración vigente al momento de realizarlo, que incorpora los cambios adoptados hasta ese momento.

Los cambios adoptados son, en orden, entrenar durante diez épocas en lugar de cinco, incorporar la editorial y aplicar una regularización L2 de 10⁻⁵, por lo que el valor de la configuración vigente difiere entre grupos y las diferencias deben leerse dentro de cada uno de ellos. Las pruebas con una semilla sirven para descartar variantes, mientras que los cambios que superan el margen de ruido se confirman con tres semillas antes de adoptarse. Las pruebas del híbrido conmutado se presentan en la sección 3.7 (Tablas 3.5 y 3.6), y la ablación sobre la configuración final, en la sección 4.6 (Tabla 4.9).

En la Tabla B.1 se presentan las variantes que modifican la composición de las torres.

::tabla Tabla B.1. Variantes de la composición de las torres del Two-Tower (validación, promedio de tres semillas). Elaboración propia.
| Prueba | Variante | NDCG@10 | *Hit*@10 frío | *Hit*@10 cálido |
|---|---|---|---|---|
| Referencia | Configuración vigente | 0.4190 | 0.1689 | 0.2063 |
| Torre del libro | Solo identificador (sin contenido ni atributos) | 0.3652 | 0.0114 | 0.2242 |
|  | Solo resumen y género (sin identificador, autor ni editorial) | 0.3104 | 0.1160 | 0.1672 |
| Torre del lector | Identificador + perfil de contenido de los libros leídos | 0.3922 | 0.1479 | 0.2010 |
|  | Identificador + perfil de las críticas escritas | 0.3900 | 0.1450 | 0.2003 |

Las dos partes de la torre del libro aportan información distinta. Sin el contenido ni los atributos, el modelo obtiene el mayor acierto en los libros con historial, pero no puede recomendar los libros nuevos, mientras que la torre que solo utiliza el resumen y el género recomienda libros nuevos, aunque pierde precisión en los libros con historial. La combinación de ambas partes supera a cada una por separado, y su acierto en los libros sin historial es mayor incluso que el de la torre sin identificador, una diferencia que, como muestra la ablación de la sección 4.6, se debe al autor y a la editorial.

En la torre del lector, en cambio, agregar un perfil de contenido al identificador reduce el NDCG@10 y el acierto en ambos segmentos, tanto con los libros leídos como con las críticas escritas. Por este motivo, la configuración final representa al lector solo por su identificador, como se analiza en la sección 4.6.

En la Tabla B.2 se presentan las pruebas sobre el contenido textual del libro. Los tres primeros grupos incorporan las críticas de los lectores, ya sea como promedio, separadas según su polaridad o mediante su sentimiento medio, mientras que el último compara dos longitudes del resumen que procesa el modelo de Sentence Transformers.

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

Ninguna de las formas de incorporar las críticas mejora el NDCG@10 de la configuración vigente, y en todas las que se evalúan por segmento las críticas aumentan el acierto en los libros con historial y lo reducen en los libros sin historial. Como se analizó en la sección 4.5, este comportamiento se explica por la disponibilidad de las críticas, ya que ningún libro sin interacciones en el entrenamiento tiene críticas utilizables. Por otro lado, procesar el resumen completo, de hasta 512 *tokens*, en lugar de los primeros 128, mejora el NDCG@10 por debajo del margen de ruido, por lo que se conserva la versión más corta, que además es más económica de calcular.

La Tabla B.3 reúne las pruebas sobre los atributos categóricos del libro.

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

El autor es el atributo con mayor aporte, ya que eliminarlo reduce el NDCG@10 en 0.017, mientras que eliminar el género lo reduce apenas por encima del margen de ruido. Reemplazar el autor por la editorial empeora el resultado, pero incorporar la editorial junto con el autor lo mejora en las tres semillas, aunque por un margen pequeño, ya que ambos atributos están muy relacionados. Cuando falta el autor, la editorial conserva parte de la información sobre el libro, en particular en los libros nuevos, cuya editorial se conoce con mayor frecuencia que su autor (sección 4.4).

Además, aplicar *dropout* a los atributos durante el entrenamiento, de la misma forma que al identificador, no mejora el NDCG@10 por encima del margen de ruido, y el acierto en los libros sin historial cae a medida que aumenta su probabilidad. Por lo tanto, apagar los atributos durante el entrenamiento no crea una vía de respaldo para los libros de autor desconocido, sino que le quita información al modelo. En cuanto a la dimensión de autor y editorial, la mejora que se observa con 64 dimensiones en la semilla del barrido no se confirma con tres semillas, por lo que se conservan 32.

En la Tabla B.4 se presentan las pruebas sobre los hiperparámetros de entrenamiento.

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

De todas las pruebas, solo dos cambios superan el margen de ruido y se confirman con tres semillas: entrenar durante diez épocas en lugar de cinco y aplicar una regularización L2 de 10⁻⁵. Este último cambio mejora el NDCG@10 a costa de una parte del acierto en los libros sin historial, que se compensa con un mayor acierto en los libros con historial.

El resto de las variantes no mejora a la configuración vigente o lo hace por debajo del margen de ruido, como ocurre con los dieciséis negativos por positivo, el *dropout* de *cold-start* de 0,5 o la minería de negativos difíciles. La tasa de aprendizaje de 0,001, en particular, es la mejor de las probadas, mientras que una regularización de 10⁻³ reduce el NDCG@10 en más de 0.05.

La Tabla B.5 presenta las pruebas sobre la variante de regresión, que se selecciona según su RMSE.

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

Incorporar a esta variante los atributos categóricos del libro mejora su NDCG@10 y más que duplica su acierto en los libros sin historial, sin modificar su error de predicción, por lo que se adoptan. Aun así, la variante de regresión queda muy por debajo de la de *ranking* con los mismos atributos, lo que muestra que la diferencia entre ambas variantes se debe al objetivo de entrenamiento (sección 4.3). En cuanto al resto de los hiperparámetros, diez épocas y la ausencia de regularización dan el menor RMSE. Una regularización de 10⁻⁴ iguala ese error, pero reduce el NDCG@10, y los valores mayores lo empeoran.

Por último, la Tabla B.6 presenta el error de predicción de las variantes de *ranking* del Two-Tower y de Neural CF, antes y después de calibrar su salida. La calibración ajusta sobre el conjunto de entrenamiento una transformación creciente que lleva el puntaje de cada modelo a la escala de las puntuaciones, ya sea afín, que conserva exactamente el orden de los libros, o isotónica, que busca la mejor transformación creciente posible sobre esos datos.

::tabla Tabla B.6. Error de predicción de las variantes de *ranking* del Two-Tower y de Neural CF, sin calibrar y con su salida calibrada sobre el conjunto de entrenamiento (test, semilla 42). Elaboración propia.
| Modelo | Calibración | RMSE | MAE | NDCG@10 |
|---|---|---|---|---|
| Two-Tower (*ranking*) | Sin calibrar | 5.2051 | 4.5138 | 0.6097 |
|  | Afín | 2.3066 | 1.6526 | 0.6097 |
|  | Isotónica | 2.3291 | 1.6916 | 0.6097 |
| Neural CF (*ranking*) | Sin calibrar | 6.5031 | 5.5448 | 0.5194 |
|  | Afín | 2.3084 | 1.6510 | 0.5194 |
|  | Isotónica | 2.3090 | 1.6445 | 0.5194 |

En ambos modelos, la calibración afín reduce el RMSE de más de 5 a 2.31 sin modificar el NDCG@10, ya que no cambia ninguna posición del *ranking*. Así, la mayor parte del error original se debe a la escala de la salida y no a la calidad del ordenamiento. La calibración isotónica no mejora el RMSE de la afín, lo que sugiere que la relación entre el puntaje y la puntuación es prácticamente lineal. Aun calibrado, el error del Two-Tower queda por encima del de SVD y cerca del modelo aleatorio (Tabla 4.2), lo que confirma que ordenar bien los libros no implica estimar con precisión su puntuación (sección 5.3).
