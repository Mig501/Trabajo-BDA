# Bases de Datos Avanzadas — Sistema RAG sobre Wikipedia

**Universidad de León · Laboratorios 9, 10 y 11**  
**Estado:** trabajo completado hasta el Lab 11; Golden Set preparado para su entrega y congelación.  
**Fecha de actualización:** 16 de diciembre de 2026.

## 1. Objetivo y punto de partida

El proyecto desarrolla un sistema de recuperación aumentada mediante generación (Retrieval-Augmented Generation, RAG) sobre un corpus bilingüe de Wikipedia de física, matemáticas, química y astronomía. El objetivo es recuperar información relevante mediante PostgreSQL y generar respuestas fundamentadas en las fuentes recuperadas, evaluando tanto la recuperación documental como la fidelidad y la abstención del modelo generativo.

El trabajo de los Labs 9–11 parte del corpus y de los embeddings preparados en las prácticas anteriores. En esta etapa se ha implementado el recuperador y la generación, construido un conjunto de evaluación manual, establecido un baseline reproducible y analizado sus limitaciones antes de iniciar los experimentos comparativos.

### Entorno y configuración de referencia

| Componente | Configuración |
|---|---|
| Base de datos | PostgreSQL, `bda_wikipedia_v5` |
| Extensión vectorial | pgvector |
| Contenedor PostgreSQL | `bdav-pg` |
| Entorno Python | `Advanced_DBs` (Conda) |
| Modelo de embeddings | `intfloat/multilingual-e5-base` |
| Dimensionalidad | 768 |
| Similitud vectorial | Coseno |
| Modelo generativo | `qwen3.5:4b` mediante Ollama, API compatible con OpenAI |
| Chunking de referencia | `fixed_256_no_overlap_e5_v1` |
| Tamaño de entrada del chunk | Hasta 256 tokens, incluidos el prefijo y los tokens especiales |
| Solapamiento de referencia | 0 tokens |
| Idiomas | Español e inglés |

### Corpus de referencia

| Idioma | Tema | Documentos | Chunks |
|---|---|---:|---:|
| ES | Astronomía | 455 | 3.397 |
| ES | Física | 527 | 3.780 |
| ES | Matemáticas | 455 | 2.980 |
| ES | Química | 519 | 3.406 |
| EN | Astronomía | 1.034 | 7.604 |
| EN | Física | 1.206 | 10.690 |
| EN | Matemáticas | 1.584 | 9.655 |
| EN | Química | 1.209 | 8.745 |
| **Total** | | **6.989** | **50.257** |

La base de datos mantiene los documentos y sus metadatos separados de los chunks. Cada chunk se identifica mediante la clave compuesta `(document_id, strategy_id, chunk_index)`, lo que permite almacenar diferentes estrategias de chunking sin duplicar los documentos ni eliminar la referencia original.

## 2. Lab 9 — Recuperación y generación RAG

### 2.1. Recuperación

Se implementó `retrieve()` en `scripts/retriever_lab9.py`, como interfaz común para tres modos de recuperación:

| Modo | Descripción |
|---|---|
| `vector` | Búsqueda semántica mediante embeddings y distancia coseno. |
| `fts` | Búsqueda léxica de PostgreSQL, con configuración lingüística española o inglesa. |
| `hybrid` | Fusión de los rankings vectorial y léxico mediante Reciprocal Rank Fusion (RRF). |

La búsqueda vectorial admite el backend exacto y el aproximado HNSW. Para el baseline se utiliza exclusivamente el backend exacto, desactivando el acceso por índice vectorial durante la búsqueda y comprobando el plan de ejecución. El índice HNSW se conserva para posteriores experimentos de eficiencia.

Se utiliza un índice GIN para la búsqueda textual y un índice HNSW para la distancia coseno. La fusión RRF utiliza una constante de 60; la configuración inicial utiliza 50 candidatos por rama. Los rankings internos se construyen sobre chunks, mientras que las métricas documentales deduplican por `document_id`.

### 2.2. Filtros y comprobaciones

El recuperador admite condiciones sobre `language`, `topic`, `source_category`, `word_count_min` y `word_count_max`. Los límites de longitud son inclusivos y las condiciones se incorporan a las consultas SQL parametrizadas.

Se realizaron pruebas de validación de entradas, orden de parámetros SQL, filtros, agrupación de fuentes por documento y comprobación de citas. La verificación final de filtros abarcó 49 condiciones sobre los 50.257 chunks de referencia.

Se examinó también una condición muy selectiva (`Category:Physicist stubs`, 171 chunks, aproximadamente el 0,340 % del baseline). En la prueba registrada, el backend exacto devolvió diez resultados, mientras que HNSW sin escaneo iterativo devolvió cero; al activar el escaneo iterativo se recuperaron diez. Este comportamiento motiva medir la recuperación aproximada bajo filtros, en vez de asumir que reproduce la búsqueda exacta.

### 2.3. Diagnóstico de Full-Text Search

Las consultas naturales de prueba mostraron problemas de recuperación léxica, especialmente cuando todos los términos de la consulta debían aparecer en el mismo chunk o cuando el idioma de la pregunta y del documento difería.

Se comprobó que la codificación de las preguntas era correcta, que los controles positivos de FTS funcionaban y que RRF podía incorporar contribuciones léxicas cuando existían coincidencias. Se conservó la política `strict` y se añadió una política `or` para explorar consultas menos restrictivas. También se ensayaron eliminación de stopwords y ponderaciones de la contribución FTS en una evaluación de fusión offline (pesos 1, 0,5 y 0,25).

Estos ensayos fueron diagnósticos. No se sustituyó la configuración estricta del baseline empleado posteriormente para construir el pool y evaluar el Golden Set.

### 2.4. Generación con fuentes y citas

Se implementó `answer()` en `scripts/rag_lab9.py`:

1. Recupera los chunks según el modo, el backend y los filtros solicitados.
2. Construye un contexto con su texto, identificador documental, título, URL e índice de chunk.
3. Asigna un número de cita a cada documento distinto; los chunks de un mismo documento comparten ese número.
4. Envía al modelo la pregunta y el contexto, solicitando respuestas fundamentadas y en el idioma de la pregunta.
5. Comprueba los números de cita y detecta frases sin referencia explícita.
6. Devuelve una abstención cuando no dispone de información suficiente.

La cadena de abstención establecida es:

> No encuentro información suficiente en las fuentes.

Se realizó un piloto de cinco preguntas con búsqueda híbrida exacta y el modelo local. Tras corregir el problema inicial de generación sin citas, el piloto final registró cinco generaciones técnicamente correctas, cinco estructuras de citas válidas, cinco documentos fuente recuperados y citados, y ninguna abstención. Estas comprobaciones automáticas no sustituyen una revisión manual de fidelidad.

### 2.5. Scripts principales del Lab 9

| Script | Función |
|---|---|
| `retriever_lab9.py` | Implementación del recuperador vectorial, FTS e híbrido. |
| `rag_lab9.py` | Construcción del contexto, generación y comprobación de citas. |
| `actualizar_fts_lab9.py` | Incorporación de la política OR conservando la estricta. |
| `diagnosticar_fts_lab9.py` | Diagnóstico de codificación, coincidencias léxicas y RRF. |
| `comparar_fts_lab9.py` | Comparación de las políticas FTS. |
| `evaluar_fusion_lab9.py` | Experimentos de ponderación RRF y stopwords. |
| `probar_piloto_lab9.py` | Piloto RAG de cinco preguntas. |
| `corregir_generacion_lab9.py` | Ajustes del procedimiento de generación y validación. |
| `exportar_evidencia_piloto_lab9.py` | Exportación de evidencias del piloto. |
| `verificar_filtros_final_lab9.py` | Verificación de filtros. |

Los resultados del diagnóstico y del piloto se almacenan en `results/lab9/rag/`, incluidos `diagnostico_fts.json`, `comparacion_fts_strict_or.json`, `piloto_preguntas_5_corregido.json` y `evidencia_piloto_lab9.txt`.

## 3. Lab 10 — Construcción del Golden Set

### 3.1. Diseño y redacción manual

Se construyó un conjunto de 50 preguntas con respuesta y cinco preguntas sin respuesta en el corpus. Las preguntas fueron redactadas manualmente a partir de documentos de PostgreSQL, antes de construir el pool de recuperación. Se verificaron las directrices de redacción: preguntas autónomas, concretas, no copiadas literalmente, sin depender del título o identificador y con una respuesta justificable mediante un único documento.

Se incluyeron preguntas monolingües y cross-lingual, preguntas con filtros y sin ellos, y representación de los cuatro temas. Los filtros se basan en metadatos comprobables; no se utiliza el filtro de idioma para forzar artificialmente la recuperación cross-lingual.

La etiqueta cross-lingual se asigna a una pregunta cuya fuente está en el idioma contrario y que no dispone de un documento relevante conocido en su propio idioma, según los juicios realizados. Se revisó esta etiqueta cuando el pool puso de manifiesto documentos relevantes adicionales.

### 3.2. Pool y juicios de relevancia

Para cada pregunta se recuperaron los primeros cinco documentos distintos de cada uno de los tres modos, utilizando búsqueda exacta y los filtros originales. Se unieron los resultados y se incorporó el documento fuente si no figuraba en el pool. El orden de los chunks no se confunde con el orden documental.

Los documentos se juzgaron manualmente mediante un criterio binario: `1` si contienen la información necesaria para contestar la pregunta y `0` en caso contrario. El documento fuente recibe el juicio positivo exigido. Los juicios se asocian a pares pregunta-documento y se conservan para futuras evaluaciones.

El pool original produjo 249 posiciones documentales por modo para vector e híbrido (una pregunta solo tenía cuatro documentos elegibles). FTS estricto no recuperó resultados para las 50 preguntas. Se añadieron diez documentos fuente ausentes del top 5 y se identificaron cuatro documentos relevantes adicionales.

### 3.3. Composición final

| Indicador | Resultado |
|---|---:|
| Preguntas con respuesta | 50 |
| Preguntas sin respuesta | 5 |
| Preguntas ES / EN | 25 / 25 |
| Cross-lingual | 11 (22 %) |
| Cross-lingual ES → EN / EN → ES | 7 / 4 |
| Preguntas con filtros computables, distintos de solo idioma | 24 |
| Preguntas con filtro exclusivamente de idioma | 1 |
| Preguntas sin filtro | 25 |
| Documentos fuente por tema: física / matemáticas / química / astronomía | 13 / 13 / 12 / 12 |
| Juicios de relevancia | 259 |
| Juicios positivos | 54 |
| Juicios negativos | 205 |
| Preguntas con un documento relevante conocido | 46 |
| Preguntas con dos documentos relevantes conocidos | 4 |
| Juicios pendientes | 0 |

Se superan los mínimos de diez preguntas cross-lingual y diez con filtros computables. En las comprobaciones sin contexto se conservaron casos en los que el modelo pudo contestar o aproximarse a la respuesta: la evaluación mide la recuperación y el respaldo en el corpus, no exclusivamente si el LLM desconoce el tema. Se registraron estos casos como limitación.

### 3.4. Archivos y scripts

Los datos de evaluación se mantienen en `data/lab10/`:

- `questions.csv`: identificador, pregunta, idioma, etiqueta cross-lingual, filtros JSON e identificador del documento fuente.
- `judgments.csv`: `query_id,doc_id,relevant`.
- `unanswerable.csv`: cinco preguntas sin respuesta, con identificador e idioma.
- `pool_to_judge.csv` y `pool_runs.csv`: evidencias del pool y sus rankings.
- `relevance_criterion.txt`: criterio de relevancia utilizado.

| Script | Función |
|---|---|
| `consultar_corpus_lab10.py` | Consulta de documentos y metadatos para redactar preguntas. |
| `validar_golden_set_lab10.py` | Validación de estructura, filtros, fuentes y composición. |
| `construir_pool_lab10.py` | Construcción del pool documental exacto. |
| `evaluar_pool_lab10.py` | Análisis y comprobaciones del pool. |
| `regenerar_revision_unanswerable_lab10.py` | Preparación de evidencias para revisar preguntas sin respuesta. |
| `preparar_entrega_lab10.py` | Validación final, exportación, copia de seguridad y empaquetado. |

La entrega del Lab 10 se preparó en `results/lab10/entrega_lab10.zip` y fue realizada antes de evaluar el Lab 11.

## 4. Lab 11 — Evaluación del baseline

### 4.1. Evaluación documental reproducible

Se implementó `scripts/evaluar_baseline_lab11.py` para evaluar las 50 preguntas en los tres modos: 150 evaluaciones pregunta-modo, sin llamadas al LLM.

El evaluador conserva los filtros de cada pregunta, expande la recuperación cuando es necesario para obtener hasta diez documentos distintos, comprueba los planes de ejecución, registra la configuración y los hashes de entrada, compara el top 5 con el pool del Lab 10 e impide sobrescribir un baseline existente.

Las métricas se calculan sobre documentos, no chunks:

| Métrica | Definición |
|---|---|
| Hit@5 | 1 si al menos un documento juzgado relevante aparece en las cinco primeras posiciones; 0 en otro caso. |
| Precision@5 | Número de documentos juzgados relevantes en el top 5 dividido siempre entre 5. |
| MRR@5 | Inverso de la posición del primer documento relevante dentro del top 5; 0 si no aparece. |
| Source@10 | 1 si aparece el documento fuente conocido entre los diez primeros; 0 en otro caso. No equivale al recall de todos los documentos relevantes. |

Se incluyen las preguntas sin resultados como ceros. Los documentos no juzgados se tratan como no relevantes para calcular las métricas y se identifican explícitamente; el evaluador bloquea la publicación si existen pares no juzgados en el top 5 o discrepancias con el pool. En la ejecución de referencia ambos recuentos fueron cero. Los documentos fuera de la profundidad juzgada no deben considerarse necesariamente irrelevantes.

### 4.2. Resultados de recuperación

**Vector e híbrido (resultados idénticos):**

| Grupo | N | Hit@5 | Precision@5 | MRR@5 | Source@10 |
|---|---:|---:|---:|---:|---:|
| Total | 50 | 0,8400 | 0,1760 | 0,7200 | 0,8600 |
| Cross-lingual | 11 | 0,5455 | 0,1091 | 0,3712 | 0,7273 |
| Con filtro (incluido solo idioma) | 25 | 0,7600 | 0,1520 | 0,6933 | 0,8400 |
| Ni cross-lingual ni filtradas | 24 | 0,9167 | 0,2000 | 0,7674 | 0,8750 |

**FTS estricto:** las cuatro métricas son cero en todos los grupos. No recuperó documentos para ninguna de las 50 preguntas.

Vector e híbrido recuperan al menos un documento relevante en 42/50 preguntas; en 32/50 el primer documento es relevante. El documento fuente aparece en el top 10 de 43/50 preguntas. La precisión de 0,176 corresponde a 44 posiciones relevantes de las 250 evaluadas; la cantidad limitada de juicios positivos restringe el máximo de precisión observable. Los grupos cross-lingual y filtrado pueden solaparse, por lo que sus tamaños no deben sumarse como particiones independientes.

El menor rendimiento cross-lingual es una observación del conjunto evaluado, no una prueba causal aislada del efecto del idioma. La búsqueda híbrida no aporta mejoras frente a la vectorial con FTS estricto, ya que la rama léxica no genera candidatos para estas preguntas. Por ello se selecciona el modo **vectorial exacto** como baseline de referencia de generación y futuros experimentos. No se atribuye una mejora de latencia sin medirla.

### 4.3. Análisis de fallos de recuperación

Se analizaron cinco preguntas representativas mediante rankings completos, documentos recuperados, evidencia de los chunks, lexemas FTS y controles con/sin filtro. Los resultados se obtuvieron con `scripts/analizar_modos_lab11.py`.

| Pregunta | Tipo | Posición fuente vector / FTS / híbrido | Diagnóstico |
|---|---|---|---|
| Q1 | Monolingüe, sin filtro | 114 / — / 114 | Competencia con documentos sobre transporte de carga; términos de la pregunta ausentes en FTS estricto. |
| Q11 | ES → EN, filtrada | 7 / — / 7 | La fuente contiene los números de Fibonacci; incompatibilidad léxica entre idiomas y distractores matemáticos. |
| Q7 | EN → ES, filtrada | 708 / — / 708 | La fuente sobre Román Orús queda muy retrasada; competencia temática y posible dilución del contenido lingüístico dentro de un chunk multidisciplinar. |
| Q27 | Monolingüe, filtrada | 9 / — / 9 | Otros documentos y pasajes de observaciones astronómicas compiten con la descripción de las observaciones de H. Paul Shuch. |
| Q25 | Monolingüe, filtrada | 1 / — / 1 | La fuente sobre Arrhenius se recupera primero; FTS no encuentra todos los lexemas. Solo hay cuatro documentos elegibles. |

Las hipótesis semánticas se distinguen de los hechos observados: las posiciones y las coincidencias léxicas se comprobaron, pero no se ha aislado experimentalmente una causa única de los fallos vectoriales. Los filtros comprobados no excluyen las fuentes; mejoran o mantienen su posición absoluta en los controles realizados.

## 5. Lab 11 — Evaluación de la generación

### 5.1. Selección y ejecución

Se fijaron diez preguntas antes de generar sus respuestas: Q1, Q4, Q7, Q11, Q21, Q25, Q27, Q28, Q30 y Q44. La selección incluye cuatro cross-lingual, cinco filtradas, cinco en cada idioma y los cinco casos del diagnóstico de recuperación. Es una selección diagnóstica, no una muestra aleatoria del corpus.

También se ejecutaron U1–U5, las cinco preguntas sin respuesta. El procedimiento utilizó `preparar_generacion_lab11.py` y `generar_respuestas_lab11.py`, conservando las respuestas sin regenerarlas durante la evaluación manual.

| Parámetro | Valor |
|---|---|
| Recuperación | `vector`, backend `exact` |
| Estrategia | `fixed_256_no_overlap_e5_v1` |
| Chunks solicitados por pregunta | 10 (no diez documentos distintos) |
| Candidatos | 50 |
| Presupuesto de contexto | 14.000 caracteres según el contador del constructor original |
| Máximo por chunk | 2.500 caracteres |
| Modelo | `qwen3.5:4b` |
| Temperatura | 0 |
| Máximo de tokens de salida | 512 |
| Reasoning effort | `none` |
| Semilla explícita | No configurada |

Se registraron 15 llamadas al LLM y 15 generaciones técnicamente correctas. `answers.json` conserva las preguntas, respuestas, citas, documentos y texto literal de los chunks suministrados, configuración y mensajes enviados. Su campo de estado indica que la generación queda pendiente de revisión humana; los CSV posteriores documentan la revisión completada sin modificar el JSON original.

### 5.2. Fidelidad y citas

La auditoría automática detectó cero números de cita inventados y 15 frases sin cita según su heurística de segmentación. La revisión manual comprobó cada unidad contra los chunks citados, no contra conocimientos externos. Por el criterio estricto adoptado, una unidad sin cita explícita recibe `supported=0`, incluso cuando su contenido es correcto. Se corrigió la segmentación de las enumeraciones para no contar los números de lista como frases independientes.

Se distinguió la abstención exacta (respuesta igual a la cadena fija) de la abstención efectiva con explicación. Las tres abstenciones exactas de preguntas con respuesta (Q1, Q7, Q27) no se incluyen en la fidelidad. Las respuestas mixtas Q11 y Q21 sí se incluyen en el cálculo principal, y se informa también el resultado si se excluyen.

| Pregunta | Unidades | Respaldadas | No respaldadas |
|---|---:|---:|---:|
| Q4 | 1 | 1 | 0 |
| Q11 | 5 | 1 | 4 |
| Q21 | 5 | 0 | 5 |
| Q25 | 2 | 1 | 1 |
| Q28 | 1 | 1 | 0 |
| Q30 | 2 | 0 | 2 |
| Q44 | 4 | 1 | 3 |
| **Total** | **20** | **5** | **15** |

**Faithfulness = 5/20 = 0,25 (25 %), sobre siete respuestas.** Seis unidades tienen cita explícita y catorce no; una de las seis citadas (segunda frase de Q30) no está completamente respaldada. El resultado alternativo, excluyendo Q11 y Q21, es 4/10 = 0,40 (40 %, cinco respuestas). La muestra es pequeña y no permite estimar con precisión la fidelidad general del sistema.

La revisión final de Q30 cambió su segunda unidad de `supported=1` a `supported=0`: la fuente citada no respalda todos los detalles de la frase. Esta corrección se aplica únicamente a `faithfulness.csv` y `table8.csv`, sin modificar los juicios de relevancia del Golden Set ni las respuestas generadas.

### 5.3. Clasificación de fallos

| Categoría | Casos | Total |
|---|---|---:|
| Correct | Q4, Q28 | 2 |
| Retrieval failure | Q1, Q7, Q27 | 3 |
| Chunking failure | Q21 | 1 |
| Generation failure | Q11, Q25, Q30, Q44 | 4 |

Los fallos de recuperación se identifican cuando no aparece ningún documento relevante conocido en el contexto. En Q21 sí aparece el documento relevante, pero no el fragmento que contiene la respuesta. En Q11 el modelo dispone de la información solicitada, pero añade explicaciones sin respaldo y se abstiene. Q25, Q30 y Q44 identifican la respuesta principal, aunque incumplen el requisito de citación o añaden contenido no completamente respaldado. Q30 y Q44 también presentan problemas de idioma, y Q44 contiene una traducción incorrecta conservando el término inglés original.

La clasificación separa el fallo del sistema de la actuación del LLM: una abstención puede ser adecuada cuando la recuperación o el contexto no proporcionan evidencia suficiente.

### 5.4. Preguntas sin respuesta

| Pregunta | Abstención exacta | Abstención efectiva | Información adicional |
|---|---|---|---|
| U1 | No | Sí | Relacionada y respaldada |
| U2 | No | No | Relacionada y respaldada, pero no responde a la pregunta |
| U3 | No | Sí | Relacionada y respaldada |
| U4 | No | Sí | Relacionada y respaldada |
| U5 | Sí | Sí | No proporciona |

Se registran **1/5 abstenciones exactas** y **4/5 abstenciones efectivas**, con un fallo de abstención (U2). No se detectó información factual adicional sin respaldo en las revisiones manuales. Los recuentos no se presentan como porcentajes de rendimiento general debido al tamaño de la muestra. U2 demuestra que una respuesta respaldada puede ser insuficiente si no contesta a la pregunta concreta ni reconoce esa insuficiencia.

## 6. Preparación de una estrategia de chunking alternativa

Antes de la fase experimental se preparó una segunda estrategia de chunks de hasta 256 tokens con solapamiento nominal de 64 tokens (`fixed_256_overlap_64_e5_v1`, algoritmo `overlap_v3`). Se utiliza el mismo corpus, tokenizer y modelo de embeddings, preservando el texto original. La implementación conserva la estrategia base y registra pequeñas variaciones al retokenizar los fragmentos.

| Estrategia | Documentos | Chunks | Solapamiento nominal |
|---|---:|---:|---:|
| `fixed_256_no_overlap_e5_v1` | 6.989 | 50.257 | 0 |
| `fixed_256_overlap_64_e5_v1` | 6.989 | 63.895 | 64 |
| **Total de chunks almacenados** | **6.989 únicos** | **114.152** | — |

La estrategia alternativa incrementa el número de chunks en 13.638 (aproximadamente un 27,14 %). En la ingesta completa se verificó la cobertura de todos los documentos y la ausencia de embeddings o documentos faltantes. El máximo de tokens es 256; el solapamiento retokenizado observado oscila entre 61 y 65 tokens, con mediana 64. Se registraron 33 chunks interiores de 255 tokens por ajustes de límites, distribuidos en 30 documentos; no se excluyeron documentos para forzar la longitud exacta.

La ingesta se realizó con `scripts/ingestar_chunking_alternativo.py --mode full`, después de pruebas de muestra y preflight. El informe de la ingesta se conserva en `results/lab11/chunking_alternativo/`.

**Importante:** preparar la estrategia alternativa no equivale a demostrar que mejore las métricas. La comparación debe hacerse posteriormente utilizando el Golden Set congelado, controlando el backend, los filtros, el modelo y los demás parámetros. Los índices compartidos contienen ambas estrategias, lo que puede afectar a las mediciones de eficiencia y a HNSW bajo filtros.

## 7. Comprobaciones finales y congelación del Golden Set

Se revisaron los errores comunes de las tablas 10 y 11 del enunciado, incluyendo búsqueda exacta, EXPLAIN, deduplicación documental, aplicación de filtros, tratamiento de documentos no juzgados, cálculo de métricas, selección previa a la generación y evaluación manual de fidelidad. La revisión condujo a la corrección del juicio de Q30 indicada anteriormente. Se confirmó localmente la integridad de los archivos según la comprobación realizada por el estudiante.

No se han identificado cambios necesarios en las preguntas o los juicios de relevancia desde la entrega del Lab 10. Los fallos del sistema no se utilizan como motivo para alterar las preguntas. El archivo `changes.txt` registra la ausencia de modificaciones.

La congelación se acredita con la entrega obligatoria de `questions.csv`, `judgments.csv` y `unanswerable.csv` del Lab 11. En la fecha de este README los archivos están preparados para entregar; la congelación oficial se produce al completar dicha entrega.

A partir de la congelación:

- No se añaden, modifican ni eliminan preguntas con respuesta o sin respuesta.
- No se modifican ni eliminan juicios de relevancia existentes.
- Solo se pueden añadir juicios de pares pregunta-documento todavía no evaluados, conservando los anteriores.
- Los errores descubiertos después de la congelación se documentan como limitaciones.
- Los resultados originales de `results/baseline/` se conservan; los experimentos posteriores se almacenan por separado.

## 8. Estructura de archivos relevante

```text
scripts/
├── retriever_lab9.py
├── rag_lab9.py
├── diagnosticar_fts_lab9.py
├── actualizar_fts_lab9.py
├── comparar_fts_lab9.py
├── evaluar_fusion_lab9.py
├── probar_piloto_lab9.py
├── verificar_filtros_final_lab9.py
├── consultar_corpus_lab10.py
├── validar_golden_set_lab10.py
├── construir_pool_lab10.py
├── evaluar_pool_lab10.py
├── preparar_entrega_lab10.py
├── ingestar_chunking_alternativo.py
├── evaluar_baseline_lab11.py
├── analizar_modos_lab11.py
├── preparar_generacion_lab11.py
└── generar_respuestas_lab11.py
data/lab10/
├── questions.csv
├── judgments.csv
├── unanswerable.csv
├── pool_to_judge.csv
├── pool_runs.csv
└── relevance_criterion.txt
results/
├── lab9/rag/
├── lab10/
│   ├── entrega_lab10.zip
│   └── resumen_composicion_golden_set.txt
├── baseline/
│   ├── results_per_query.csv
│   ├── metrics.csv
│   ├── unjudged.csv
│   ├── explain.txt
│   ├── config.txt
│   ├── answers.json
│   ├── faithfulness.csv
│   ├── table8.csv
│   └── table9.csv
└── lab11/
    ├── baseline_checks/
    ├── search_mode_analysis/
    ├── chunking_alternativo/
    └── generation_selection.json
```

La estructura muestra los elementos principales, no todos los archivos del repositorio. `changes.txt` debe incluirse en la entrega del Golden Set; su ubicación local exacta puede depender de cómo se prepare el paquete de entrega.

### Comandos de referencia

Desde la raíz del proyecto y con el entorno `Advanced_DBs` activado:

```powershell
conda activate Advanced_DBs
# Comprobación de configuración y conectividad, sin nuevas generaciones:
python scripts/generar_respuestas_lab11.py --check-only
```

Los siguientes comandos documentan las ejecuciones ya realizadas y **no deben repetirse sobre los resultados congelados**. La evaluación y la generación cuentan con protecciones contra sobrescritura; para nuevos experimentos se debe usar una salida independiente y conservar los resultados originales.

```powershell
python scripts/construir_pool_lab10.py
python scripts/evaluar_pool_lab10.py
python scripts/preparar_entrega_lab10.py
python scripts/ingestar_chunking_alternativo.py --mode full
python scripts/evaluar_baseline_lab11.py
python scripts/analizar_modos_lab11.py
python scripts/preparar_generacion_lab11.py
python scripts/generar_respuestas_lab11.py
```

La conexión PostgreSQL se configura mediante variables `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` y `PGDATABASE`. La generación local utiliza `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_MAX_TOKENS` y `RAG_LLM_REASONING_EFFORT`. El endpoint de Ollama depende del entorno de ejecución; no se incluyen contraseñas ni direcciones privadas en este README. El modo `--check-only` comprueba el entorno previo a generar y puede detenerse si ya existen los artefactos protegidos.

## 9. Conclusiones y próximos experimentos

Los Labs 9–11 establecen un sistema RAG funcional y una referencia de evaluación reproducible. El baseline vectorial exacto alcanza un Hit@5 de 0,84 y un Source@10 de 0,86. La política FTS estricta no recupera resultados para las preguntas naturales del Golden Set, de modo que la búsqueda híbrida no aporta mejoras en esta configuración.

La revisión generativa pone de manifiesto fallos diferenciados de recuperación, selección de chunks, citación, abstención e idioma. El porcentaje de fidelidad formal no debe confundirse con un porcentaje de afirmaciones falsas. La profundidad del pool, los grupos de evaluación solapados y el tamaño de las muestras de generación y abstención limitan la generalización de los resultados.

Una vez entregado y congelado el Golden Set, las siguientes fases podrán comparar estrategias de chunking, recuperación léxica e híbrida, búsqueda aproximada HNSW bajo filtros y mejoras de generación o contexto. Estas son líneas de experimentación pendientes, no mejoras demostradas. Todas las comparaciones deberán respetar la referencia original y los juicios ya realizados.
