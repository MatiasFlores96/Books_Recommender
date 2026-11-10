# Resultados de versiones anteriores

Los resultados vigentes son los de `resultados/` (versión 10, 2026-11-09). Esta
carpeta guarda los que reemplazó cada versión, para que la bitácora
(`resultados.md`) se pueda seguir con sus números y para comparar versiones
(`experimentos/21_comparar_candidata.py`).

| Carpeta | Qué guarda | Qué la reemplazó |
|---|---|---|
| `v7/` | Tabla v7, hasta el 2026-09-21 (`CONFIG_VARIANTE=previa` la reproduce) | v8: Two-Tower con `l2=1e-5` y *content-based* que ordena por similitud al perfil (experimento 20) |
| `v8_cb_resumen/` | Tabla v8, hasta el 2026-11-06, con el *content-based* de solo resumen | v9: *content-based* con autor, editorial y género (experimento 36) |
| `v9_tt_sin_ponderar/` | Tabla v9, hasta el 2026-11-08 (`CONFIG_VARIANTE=v9_tt_sin_ponderar`) | v10: Two-Tower ponderado por la nota e híbrido nuevo (experimentos 40 a 43) |
| archivos sueltos | Corridas de septiembre que quedaron superadas: semillas del Two-Tower contra ALS con distintas configuraciones y las primeras pruebas del híbrido | — |

`v8_cb_resumen/` y `v9_tt_sin_ponderar/` guardan solo los archivos que cambiaron
en la versión siguiente, y cada una tiene su propio `LEEME.md`. Si un archivo no
está, es igual al de la versión siguiente: el de la v8 se busca en
`v9_tt_sin_ponderar/` y, si tampoco está ahí, en `resultados/` (o en `informes/`,
las figuras y tablas). `v7/` no se recortó: la usan un test y el experimento 21.
