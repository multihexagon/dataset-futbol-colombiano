# Dataset del fútbol profesional colombiano (Liga BetPlay 2015–2026) + Elo

Resultados de la primera división de Colombia desde 2015-I hasta 2026-II (4.972 partidos, 23 torneos),
un Elo validado por tiempo, simulaciones de campeón y probabilidades de clasificar a los 8, fecha a fecha.
Todo el código es Python (librería estándar, más numpy/pandas/scipy en los análisis).

## Contenido y licencias por carpeta

| Ruta | Qué es | Origen | Licencia / condición |
|---|---|---|---|
| `raw_rsssf/*.txt` | Transcripción de las páginas "Colombia AAAA" de RSSSF, 2015–2024 | rsssf.org | Copia permitida citando a los autores (ver Créditos). **No** se relicencia: el copyright es de los autores y de RSSSF |
| `data/partidos_rsssf.csv`, `data/torneos.csv`, `data/equipos.csv` | Tablas limpias armadas desde RSSSF | RSSSF + trabajo propio | Mismo aviso de RSSSF; el trabajo propio de limpieza, CC BY 4.0 |
| `raw_dimayor/partidos.csv` | Calendario y marcadores 2024–2026 (fecha, equipos, goles, estadio) | dimayor.com.co | Hechos públicos (resultados). Se citan como fuente; ver "Qué no está incluido" |
| `data/partidos_dimayor.csv`, `data/partidos.csv`, `data/validacion_2024.txt` | Resultados normalizados y la tabla principal unida | RSSSF + Dimayor | Igual que sus fuentes; el trabajo propio, CC BY 4.0 |
| `raw_tecnicos/*.csv`, `data/tecnicos_periodos.csv`, `data/tecnicos_variables.csv`, `data/tecnicos_resultado.txt` | Cambios de técnico 2016–2026 | Wikipedia en inglés (páginas de temporada de la Categoría Primera A) | **CC BY-SA 4.0** (obra derivada de Wikipedia) |
| `data/elo_*`, `data/campeon_*`, `data/clasificacion_*`, `data/alineaciones_*`, `data/comparacion_cuaderno.txt` | Ratings, predicciones, simulaciones y pruebas de variables | Calculado aquí | CC BY 4.0 |
| `code/*.py` | Todo el código | Propio | MIT (ver `LICENSE`) |

El detalle de licencias está en `DATOS_LICENCIAS.md`.

## Créditos

- **RSSSF** (The Rec.Sport.Soccer Statistics Foundation), páginas "Colombia 2015" a "Colombia 2024",
  por Hans Schöggl y Karel Stokkermans (2024: Karel Stokkermans). https://www.rsssf.org/tablesc/
  Aviso de las páginas: "You are free to copy this document in whole or part provided that proper
  acknowledgement is given to the authors. All rights reserved."
- **Dimayor** (División Mayor del Fútbol Colombiano), resultados 2024–2026 publicados en dimayor.com.co,
  consultados el 17/12/2026.
- **Wikipedia** en inglés, artículos de temporada de la Categoría Primera A 2017–2026 (tablas de cambios
  de técnico), autores de Wikipedia, CC BY-SA 4.0.
- Resultado de la final 2026-II (penales 3-4): Canal Trece, Infobae y Minuto30 (17/12/2026), solo el hecho.

## Qué no está incluido y por qué

- **Eventos, alineaciones, cuerpo técnico y árbitros por partido de la Dimayor (2024–2026).** La Dimayor
  vende el derecho exclusivo de capturar y distribuir sus datos oficiales de partido (contrato con Genius
  Sports, 2021). Además el sitio no publica términos que permitan reutilizarlos, y esos archivos traen
  identificadores internos de personas. Por eso solo se publican los marcadores (hechos) y variables
  agregadas derivadas (`data/alineaciones_variables.csv`, sin nombres).
- **El scraper de la Dimayor.** Usa una API no documentada del sitio y suplanta la huella de un navegador
  para pasar la protección antibots. No se publica.
- **El cuaderno `prediccion_partidos.ipynb`.** `code/comparar_cuaderno.py` reproduce sus variables.

Consecuencia práctica: `code/dimayor.py`, `code/alineaciones.py`, la validación de `code/tecnicos.py` y el
último paso de `code/build_dataset.py` (escribe `data/equipos.csv`) necesitan esos archivos de la Dimayor y no corren solo con este repositorio. Sus salidas ya vienen en `data/`.

## Cómo correrlo
    python3 code/build_dataset.py   # raw_rsssf/*.txt -> data/partidos_rsssf.csv, torneos.csv, equipos.csv
    python3 code/validar_2024.py    # cruza 2024 entre RSSSF y la Dimayor
    python3 code/unir.py            # -> data/partidos.csv (2015–2026)
    python3 code/elo.py             # Elo, búsqueda de parámetros, validación (~40 s)
    python3 code/simular_campeon.py # Monte Carlo de campeón con el Elo (numpy; ~20 s)
    python3 code/simular_clasificacion.py  # P(clasificar a los 8) fecha a fecha (numpy; ~2 min)

## Columnas de la tabla principal (`data/partidos.csv`)
2015–2024 vienen de RSSSF; 2025-I en adelante, de la Dimayor. Adjudicados por mesa: `adjudicado=1`,
marcador oficial en `goles_*`, lo de la cancha (si se jugó) en `goles_*_cancha`. Penales en
`penales_local`/`penales_visitante`. `fuente` = página de origen de cada fila.
Identidad de equipos en `data/equipos.csv` (Águilas Doradas = Rionegro Águilas; Tuluá = Cortuluá;
La Equidad = Internacional de Bogotá desde 2025; Alianza FC tomó el cupo de Alianza Petrolera en 2024).

## Lo que falta o hay que vigilar
- 2026-II no trae la fase intermedia (cuadrangulares): el catálogo de la Dimayor la lista con 0
  partidos. Están la fase regular (190) y la final (2). Los grupos salen de prensa (Cablenoticias):
  A = Nacional, Once Caldas, Santa Fe, Medellín; B = América, Bucaramanga, Millonarios, Cali.
- La vuelta de la final 2026-II (16/12/2026) no tiene eventos cargados todavía; su marcador viene del
  calendario.
- Adjudicados detectados en la Dimayor (marcador 3-0/0-3 que no cuadra con los eventos): Cali–Pasto y
  Nacional–Junior 2024-II, Nacional–Bucaramanga 2025-II, Inter de Bogotá–América 2026-II.

## El Elo, en corto
- Todos arrancan en 1500. Tras cada partido: R += K · m · (resultado − esperado), con
  esperado = 1/(1+10^(−(R_local + H − R_visitante)/400)) y m un multiplicador por diferencia de gol
  (1 si gana por 1, 1,5 por 2, (11+d)/8 por 3 o más).
- Penales = empate. Adjudicados: el Elo usa el marcador de cancha si se jugó; no entran a la evaluación.
- Entre torneos (I -> II) cada rating se encoge hacia 1500 una fracción c, porque los planteles cambian
  mucho. Los ascendidos entran con 1500 + nuevo.
- Para pasar de "resultado esperado" a tres probabilidades se usa un logit ordenado sobre la diferencia
  Elo. La localía queda en sus interceptos; por eso el H óptimo dentro del Elo sale 0 (no aporta).
- Validación por tiempo: 2015 calentamiento; 2016–2018 ajuste del logit; 2019–2020 elección de
  K, H, c, nuevo; 2021–2026 prueba con todo fijo. Elo gana a las tasas base en cada año de prueba.
- Resultado (17/12/2026), 2.586 partidos de prueba: log-loss 1,0219 vs 1,0610 de tasas base
  (mejora 0,039, IC 95% 0,029–0,049); acierto 47,4% vs 46,1%. Desde el 01/07/2025 (el corte del
  cuaderno prediccion_partidos): log-loss 1,0125, acierto 49,0%.

## Comparación con un modelo de regresión logística previo (prediccion_partidos) (17/12/2026)

`code/comparar_cuaderno.py` corre las features del cuaderno prediccion_partidos (no incluido) tal cual (Elo K=20, forma, goles,
localía específica, descanso, burn-in de 3) con su mismo corte del 01/07/2025, y lo compara con
el Elo base en los mismos 575 partidos de fase regular. Salida en `data/comparacion_cuaderno.txt`.
La logística se reimplementó con numpy porque scikit-learn no está instalado aquí (problema
convexo: mismos coeficientes salvo tolerancia). El gradient boosting no se corrió.

| Modelo | Log-loss | Acierto |
|---|---|---|
| Siempre local | — | 46,8% |
| Frecuencias base | 1,0588 | — |
| Logística del cuaderno con 2024–2026 | 1,0470 | 47,8% |
| Logística del cuaderno con 2015–2026 | 1,0195 | 49,4% |
| Elo base | 1,0122 | 49,2% |

Lectura: con 9 años más de historia ese modelo mejora 0,0275 (significativo) y queda empatado con
el Elo base (diferencia +0,007, IC 95% −0,003 a +0,018). Sus 13 features no le agregan nada
medible a un solo número de Elo bien ajustado: lo que pesa es el Elo.

## ¿Las alineaciones le suman al Elo? (17/12/2026)

`code/alineaciones.py` arma, con las alineaciones y los cambios de la Dimayor 2024–2026, estas
variables por equipo (solo con partidos anteriores, más el once del propio partido, que se publica
antes del pitazo): continuidad del once, regularidad de los titulares (minutos en los últimos 8),
bajas de habituales, titulares nuevos, arquero suplente y un plus-minus por jugador con ridge
(reajustado cada semana con el pasado). Salidas: `data/alineaciones_resultado.txt` y
`data/alineaciones_variables.csv`. Mismos 575 partidos de prueba que la comparación anterior.

| Modelo | Log-loss | Dif. vs Elo base (IC 95%) |
|---|---|---|
| Elo base | 1,0122 | — |
| Elo fijo + plus-minus (la mejor) | 1,0110 | −0,0012 (−0,008 a +0,006) |
| Elo fijo + las 6 variables | 1,0117 | −0,0005 (−0,012 a +0,011) |
| Logística libre Elo + las 6 (entrenada solo 2024–jun 2025) | 1,0174 | +0,0052 (−0,012 a +0,023) |

Lectura: ninguna variable mejora al Elo de forma distinguible del ruido. Hay algo de señal
(bajas, titulares nuevos, arquero suplente y plus-minus van en la dirección esperada y las
variables reales le ganan a las mismas barajadas), pero es del orden de 0,001–0,002 por partido,
más chica de lo que 575 partidos permiten medir. Con 480 partidos de entrenamiento, dejar que la
logística reajuste todo empeora (sobreajuste); lo que mejor funciona es dejar el Elo fijo y
solo correr la balanza.

## ¿Los técnicos le suman al Elo? (17/12/2026)

`raw_tecnicos/wiki_2017.csv` a `wiki_2026.csv`: los cambios de técnico de las páginas de temporada
de Wikipedia en inglés (licencia CC BY-SA), 340 cambios de noviembre de 2016 a diciembre de 2026
(2014–2016 no tienen esa tabla). Se transcribieron con un lector de páginas, no byte a byte: las
fechas y nombres son confiables (ver validación), `forma_salida` y `posicion` no tanto (celdas
combinadas rellenadas con la fila de arriba). Interino = marcado en la página o salió después con
"End of caretaker spell". FBref no se usó (prohíbe modelos predictivos).

`code/tecnicos.py` arma `data/tecnicos_periodos.csv` (equipo, técnico, inicio, fin, interino;
inicio = la fecha más tardía entre la vacante y el nombramiento) y, para cada partido,
`data/tecnicos_variables.csv` con datos anteriores al pitazo: partidos en el cargo, técnico nuevo
(<3 y <8 partidos), interino, cambios en el torneo, rendimiento previo del técnico y de la etapa
(puntos reales menos esperados por el Elo, encogido) y, como control de regresión a la media, la
racha de los últimos 5 partidos. Salida en `data/tecnicos_resultado.txt`.

Validación: en 2024–2026 el técnico de Wikipedia coincide con el "Head Coach" de la Dimayor en el
97,3% de los lados de partido (2.337 de 2.401); parte de los desacuerdos son el mismo técnico
escrito distinto (Depablos/De Ablos) o interinos que Wikipedia no registra.

| Prueba | Partidos | Elo base | Mejor variable de técnico | Todas juntas |
|---|---|---|---|---|
| Corte del cuaderno (desde 01/07/2025) | 575 | 1,0122 | nuevo8: 1,0121 (−0,0002; IC −0,0006 a +0,0003) | 1,0155 (+0,0033) |
| Fase regular 2021–2026 | 2.322 | 1,0204 | interino: 1,0203 (−0,0001) | 1,0236 (+0,0032; IC +0,0007 a +0,0059) |

Lectura: nada mejora al Elo. El "efecto técnico nuevo" no aparece: los equipos llegan al cambio
con una racha muy mala (−0,32 puntos por partido frente a lo esperado), pero en los primeros 3
partidos del técnico nuevo rinden lo que el Elo ya esperaba (−0,03 ± 0,08). El rebote que se ve a
ojo es regresión a la media, y el Elo (con su encogimiento entre torneos) ya lo descuenta. Meter
todas las variables empeora, sobre todo en la prueba larga (sobreajuste).

## Del Elo a la probabilidad de campeón (17/12/2026)

`code/simular_campeon.py` simula cada uno de los 23 torneos 20.000 veces con el Elo base (resultado
L/E/V del logit ordenado, así el empate sale con la probabilidad del modelo; el marcador se sortea
de los marcadores reales 2015–2020 con ese mismo resultado; el Elo se actualiza dentro de cada
simulación). Formatos reconstruidos de los datos y la prensa: llaves de 8 (2015–2018, 2020, 2021-I,
2026-I: los 4 primeros son cabeza y sus rivales del 5.º al 8.º salen por sorteo; semis
ganador(1)–ganador(4) y ganador(2)–ganador(3)) y cuadrangulares (2019–2025 y 2026-II: 1.º al A, 2.º
al B, parejas 3-4, 5-6, 7-8 por sorteo; ganadores a la final). Global empatado = 50/50.
Tres versiones: desde la fecha 1 con el Elo previo al torneo; desde el arranque de los playoffs con
la tabla, las llaves o grupos y el Elo reales a esa fecha; y solo la final. Salidas:
`data/campeon_probabilidades.csv` (por torneo y equipo) y `data/campeon_resultado.txt`.

| Versión | Log-loss del campeón (modelo / ingenuo) | Prob. media al campeón | Puesto del campeón (mediana) |
|---|---|---|---|
| Desde la fecha 1 (ingenuo: 1/20) | 2,65 / 2,99 (IC de la dif. −0,61 a −0,04) | 8,6% (vs 5%) | 5.º; favorito 2 de 23, top 3 en 8 |
| Desde playoffs (ingenuo: 1/8) | 2,05 / 2,08 (IC −0,21 a +0,14) | 14,2% (vs 12,5%) | 3.º; favorito 3 de 23 |
| Solo la final (ingenuo: 50/50) | 0,74 / 0,69 (IC −0,02 a +0,11) | 48,5% | el favorito ganó 10 de 23 |

Lectura:
- Antes del torneo el Elo sí sirve, y casi todo lo que aporta es saber quién entra a los 8
  (Brier 0,193 vs 0,240 de darle 8/20 a todos; esa parte está bien calibrada).
- Calibración del título desde la fecha 1: dentro del ruido de 23 torneos, con algo de exceso de
  confianza en los favoritos: los equipos con 10% o más sumaban 11,0 títulos esperados y ganaron 8;
  los de 5–10% esperaban 6,8 y ganaron 9.
- Desde los playoffs el Elo no le gana a "los 8 iguales", y en la prueba 2021–2026 queda peor
  (2,19 vs 2,08). En las 12 finales de 2021–2026 el favorito del Elo ganó 3. Con 12 finales puede ser
  azar, pero la conclusión práctica es que los playoffs colombianos se comportan casi como una lotería
  para este modelo.
- 2015-I no dice nada (todos arrancan en 1500) y 2015–2020 se usaron para ajustar el logit; la prueba
  limpia es 2021–2026 (12 torneos).
- 2026-II: Santa Fe tenía 9,1% antes del torneo (4.º; Nacional 25,4%), 10,4% al empezar los
  cuadrangulares (5.º; Nacional 31,6%, América 17,9%) y 51,3% antes de la final (contra 48,7% de
  Bucaramanga). Ese último Elo no incluye los 12 partidos de cuadrangulares, que no están en los datos.
- El sorteo de grupos de 2026-II no calza con la regla de parejas 3-4, 5-6, 7-8 si se usa la tabla
  recalculada aquí; en la versión desde la fecha 1 se usa la regla general (efecto mínimo).

## ¿Quién entra a los 8? Pronóstico fecha a fecha (17/12/2026)

`code/simular_clasificacion.py` toma, para cada torneo y cada fecha k, la foto de ese momento (tabla
real, Elo real hasta ese día) y simula 10.000 veces lo que falta de la fase regular con el mismo Elo
y logit de la simulación de campeón. Salidas: `data/clasificacion_probabilidades.csv` (una fila por
torneo-fecha-equipo: corte, pj, pts, puesto, Elo, P(clasificar) del Elo y de "iguales", si está hoy
en los 8 de la tabla y si clasificó; 9.041 filas, 448 fotos) y `data/clasificacion_resultado.txt`.

Decisiones:
- **Fecha k** = el día del partido número (k−1)·M+1 en orden cronológico (M = partidos por fecha);
  jugado = partido con día anterior. Las rondas de RSSSF se cruzan mucho en el calendario
  (aplazados) y la Dimayor no trae número de fecha, así que se usa esta definición en los 23 torneos.
- **Regla de clasificación**: en los 23 torneos los 8 que jugaron cuartos o cuadrangulares son
  exactamente los 8 primeros de la tabla recalculada (el script lo verifica). No hubo descuentos de
  puntos ni reglas especiales que reconstruir. Desempate simulado: pts, DG, GF, goles de visitante, sorteo.
- **Referencias**: "tabla" = los 8 de arriba hoy (0 o 1; en la fecha 1, azar); "iguales" = la tabla
  real más el resto simulado con todos los equipos igual de fuertes (solo localía). Elo − iguales
  mide lo que aporta el Elo encima de la tabla.
- Sin fuga: solo lo jugado antes del corte. La prueba limpia es 2021–2026 (el logit y los marcadores
  simulados salen de 2015–2020).

| Momento (23 torneos) | Acierto de los 8: Elo / tabla | Elo − tabla (IC 95%) | Brier Elo / iguales |
|---|---|---|---|
| Fecha 1 | 5,2 / 3,2 (azar) | +2,0 (+1,5 a +2,5) | 0,193 / 0,240 |
| Fecha 5 | 5,7 / 4,9 | +0,8 (+0,4 a +1,1) | 0,159 / 0,188 |
| Fecha 10 | 6,3 / 5,9 | +0,4 (+0,1 a +0,7) | 0,119 / 0,133 |
| Fecha 15 | 6,9 / 6,8 | +0,0 (−0,3 a +0,4) | 0,077 / 0,081 |
| Última fecha | 7,5 / 7,4 | +0,0 (−0,1 a +0,2) | 0,039 / 0,039 |

En la prueba 2021–2026 la ventaja es algo mayor (fecha 1: 5,7 de 8; fecha 5: +1,1; fecha 10: +0,5).

Lectura:
- El Elo es útil desde el arranque y hasta la fecha ~10–11: en esa franja acierta entre 2 y 0,4
  clasificados más que la tabla del momento, y en probabilidades le gana con claridad a "iguales".
  Desde la fecha 12 la tabla ya dice casi todo: el acierto empata y la mejora en Brier sobre
  "iguales" baja a 0,004–0,007 (en el límite del ruido).
- Calibración (prueba 2021–2026, 4.681 equipo-fecha): bien calibrado en el medio (40–60% → 49%
  clasificó). En los extremos es algo tímido: 2–10% → 3,6% clasificó; 90–98% → 98,7%. Hay margen
  para afinar (p. ej. menos encogimiento entre torneos o más peso a la tabla), pero el sesgo es chico.
- 2026-II (clasificaron Nacional, América, Bucaramanga, Cali, Medellín, Millonarios, Once Caldas,
  Santa Fe): en la fecha 1 el Elo acertó 6 de 8 (falló con Tolima 73% y Junior 72%; Once Caldas
  47% y Cali 24% quedaron afuera de su top 8). En la fecha 5: 6 de 8 vs 4 de 8 de la tabla. En la
  fecha 15: 8 de 8 vs 7 de 8. La tabla tenía 8.º a Cúcuta (21 pts) y 10.º a Once Caldas (20 pts); el
  Elo ya ponía a Once Caldas por encima (37% vs 27%), y Once Caldas fue el que entró.
