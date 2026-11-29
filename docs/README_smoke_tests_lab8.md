# Lab 8 — Sección 4, smoke tests

Este paquete completa **4.1 Self-retrieval**, **4.2 Prefix test** y **4.3 SQL sanity checks**. Está diseñado para las tablas de `sql/schema.sql` y `scripts/ingestar_lab8.py` de este proyecto.

## Ejecutar

Trabajar en la raíz del repositorio y activar el entorno con `sentence-transformers`, `numpy` y `psycopg[binary]`. Conectar al contenedor `bdav-pg` mediante variables `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD` como en la ingesta anterior (no incluir la contraseña en scripts).

```powershell
python scripts/smoke_tests_lab8.py --per-language 10 --seed 42 --out results/lab8/smoke_tests
```

La prueba es de **solo lectura**, y no crea índices ni inserta registros. Regenera **20 embeddings** `passage: <chunk_text>` y realiza búsquedas exactas coseno globales sobre los chunks almacenados, sin filtrar idioma, tema ni estrategia. Comprueba que el chunk de origen se recupere en primer lugar con distancia casi cero (`<=1e-4`), permitiendo solo empates de texto **idéntico** con distancia casi igual. Se verifica también que el recuento retokenizado de cada fragmento coincide con el registrado.

Para la prueba de prefijos, calcula de nuevo con `query: ` y `passage: ` para **un ejemplo por idioma** y exige distancia coseno `>1e-6`. Comprueba además que el fragmento —o un duplicado con texto idéntico— sigue entre los diez primeros resultados al buscar con `query: `. Si falla cualquiera de las dos condiciones, el test informa `FAIL`.

Salida:
- `results/lab8/smoke_tests/resumen_smoke_semantico.txt`
- `results/lab8/smoke_tests/informe_smoke_semantico.json`

Después ejecutar:

```powershell
docker cp .\sql\sanity_smoke_tests_lab8.sql bdav-pg:/tmp/sanity_smoke_tests_lab8.sql
docker exec bdav-pg psql -v ON_ERROR_STOP=1 -U postgres -d bda_wikipedia -f /tmp/sanity_smoke_tests_lab8.sql
```

Si no existe `PGPASSWORD` en las variables del terminal, establécela con `Read-Host` como se hizo en la ingesta anterior. La ejecución del SQL en Docker aprovecha la autenticación del contenedor.

El SQL imprime distribución de idiomas, contadores de fallos (deben ser todos cero), casos informativos de FTS vacío (como `.`), valores nulos opcionales justificados, y termina con una aserción SQL que falla si se incumple algún criterio obligatorio. Se reutiliza tras la ingesta completa.

**Importante:** el `search_vector` vacío para un chunk de puntuación (`.`) no invalida el self-retrieval, pero debe documentarse como límite del baseline fijo. El contenido científico se revisa antes de la ingesta completa; estos smoke tests no evalúan calidad semántica ni sustituyen la evaluación del laboratorio 11.
