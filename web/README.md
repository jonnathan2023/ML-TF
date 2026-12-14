# Web del MVP · Semáforo inteligente Javier Prado × Aviación

Página estática (HTML + JS, sin backend ni librerías) que muestra la simulación de SUMO del cruce y compara
el **semáforo de tiempo fijo** con el **semáforo adaptativo con ML**. El nombre del modelo del controlador
se lee de `metadata.modelo_ganador` del JSON (hoy `Random Forest`, el ganador en SUMO); no está escrito a mano en la web.

Los datos salen de `data/datos_simulacion_web.json` (versionado en el repo). Lo genera `web/tools/exportar_web_rf.py`, que reutiliza
`src/exportar_web_json.py` sin modificarlo: KPIs = promedio de las 3 semillas de `data/evaluacion_pareada_15min.csv`,
clips de fijo, sin ML y con ML (Random Forest, `models/modelo_rf_15m.joblib`) para los 6 escenarios, semilla 301.
Regenerarlo (necesita SUMO, ~3 min): `python web/tools/exportar_web_rf.py` y luego `python web/tools/json_a_js.py`.
La web **no modifica** ese JSON: solo lo lee.

## Cómo abrirla

- **Doble clic en `web/index.html`.** Funciona sin servidor y sin internet (las fuentes de Google se cargan
  si hay conexión; si no, usa Georgia y la fuente del sistema).
- **Servidor local** (opcional): `python -m http.server 8000` dentro de `web/` → http://localhost:8000
- **GitHub Pages:** publicar la carpeta `web/`.

## Cuando cambie el JSON (paso obligatorio)

Al abrir con doble clic, el navegador bloquea `fetch()` de archivos locales (CORS en `file://`), pero sí
carga `<script src>`. Por eso el JSON se envuelve en un `.js`:

```
python web/tools/json_a_js.py
```

Busca `datos_simulacion_web.json` en `data/`, en la raíz del repo o en `web/` (o pásalo con `--json ruta`)
y escribe `web/data/datos_simulacion.js` con el mismo contenido precedido de `window.DATOS_SIM = `.
Si ese `.js` no existe, la web intenta leer el `.json` con `fetch` (funciona con servidor o en GitHub Pages).

Si cambian los CSV del repo que usan las secciones *El cruce* (aforos), *¿Cómo decide?* (predicciones) y
*Modelos*: `python web/tools/csv_a_web.py` → `web/data/resultados.js`.

## Qué parte del JSON usa cada sección

| Sección | Del JSON | Notas |
|---|---|---|
| Portada | `escenarios.*.clip_vivo.con_ml` (primer escenario con clip) | animación de fondo |
| El cruce | `geometria.calles`, `geometria.semaforos`, `geometria.hitos_san_borja` | demanda del día y datos por acceso: CSV `aforo_dia_continuo_15min.csv` (si falta, usa `curva_diurna_base_15min`) |
| Simulador | `escenarios.*.clip_vivo.{fijo,con_ml}`, `escenarios.*.kpis` | ver abajo |
| ¿Cómo decide? | `metadata.ventana_control_min`, `metadata.modelo_ganador`, un reparto real del clip | gráfico de predicción: CSV `predicciones_test_ml.csv` (rotulado con el mejor modelo de `resultados_modelos_ml.csv`) |
| Resultados | `escenarios.*.kpis` (fijo, sin_ml, con_ml, hgb, svr), `resumen_anual`; CSV `descomposicion_anual_15min.csv` (reparto del beneficio) | el reparto de días del año está copiado de `src/exportar_web_json.py` (`pesos`) en `js/secciones.js` (`DIAS`) |
| Modelos | — | CSV `resultados_modelos_ml.csv` |

### Simulador

- **Vista lado a lado** (tiempo fijo vs con ML) o **individual** (fijo / sin ML / con ML). Un modo sin clip
  en el JSON sale desactivado. Hoy los 6 escenarios traen clips de los tres modos (mañana para los cotidianos
  y el túnel; 17:30 para buses y 18:00 para el evento, cuando ocurren esas contingencias).
- La línea de tiempo cubre el clip (181 cuadros = 3 min a 1 FPS) y se repite. Velocidades x1, x2, x4, x10.
- El JSON trae las posiciones `[x, y, ángulo, tipo, id]` cada 1 s; la web empareja cada vehículo por su `id`
  entre segundos y lo interpola. Un vehículo que entra o sale del cuadro aparece o desaparece con un fundido.
  (Con un JSON viejo sin `id` usa el vecino más cercano del mismo tipo, que a veces cruzaba vehículos.)
- Colores: autos y camionetas en grises (gris oscuro = detenido, o sea en cola), motos como puntos,
  **Corredor Rojo** en rojo, **buses de Aviación** en azul, camiones en gris medio.
- Semáforos: `luz_avi` y `luz_jp` (G/Y/R) pintan la línea de parada de cada eje y el indicador junto a cada
  cruce. Carriles por eje (en `js/nucleo.js`, `EJES`): Aviación = `avi_izq_in`, `avi_der_in`,
  `puente_a_izq`, `puente_a_der`; Javier Prado = `jp_baja_norte_2`, `jp_sube_sur`, `rampa_bnp`.
- Contadores por panel: cola ahora (`cola_veh`), cola acumulada en el clip (suma de `cola_veh`, en veh·min),
  vehículos en pantalla y espera media del día (`kpis.<modo>.espera_media_s`).
- Barra de reparto: `verde_avi_s` / `verde_jp_s` del cuadro actual.

## Estructura

```
web/
├── index.html
├── css/estilo.css            # blanco, grises y un acento (--acc, verde); cambiar el acento ahí
├── js/
│   ├── nucleo.js             # carga del JSON, emparejamiento de cuadros, dibujo del cruce
│   ├── simulador.js          # paneles, controles, línea de tiempo, KPIs del escenario
│   └── secciones.js          # fondo, portada, mapa, demanda diurna, resultados, modelos
├── data/
│   ├── datos_simulacion.js   # ← generado por tools/json_a_js.py (no editar)
│   └── resultados.js         # ← generado por tools/csv_a_web.py (no editar)
└── tools/
    ├── exportar_web_rf.py   # SUMO → data/datos_simulacion_web.json
    ├── json_a_js.py
    └── csv_a_web.py
```

## Qué significa cada modo (según `src/`)

| Clave JSON | En la web | Qué es en el código |
|---|---|---|
| `fijo` | Tiempo fijo | 42 s de verde por eje + 3 s de amarillo, ciclo de 90 s |
| `sin_ml` | Adaptativo sin ML (persistencia) | misma regla de reparto, pero supone que en la próxima ventana llega la misma carga que en la actual (`controlador_adaptativo.py`, modo `adaptativo_reactivo`) |
| `con_ml` | Con ML (Random Forest) | la regla de reparto con la carga predicha por `models/modelo_rf_15m.joblib` (protocolo `ml_rf`) |
| `hgb` (alias `lgbm`) | Con HistGradientBoosting | lo mismo con `HistGradientBoostingRegressor` de scikit-learn (el repo lo llama "LightGBM", pero no usa esa librería) |
| `svr` | Con SVR | lo mismo con `models/modelo_svr_15m.joblib` |

Regla de reparto (`calcular_tiempos_semaforo`): demanda por eje = el acceso más cargado del eje; ciclo de
52–72 s si la carga total esperada es ≤ 580 UCP por 5 min y de 72–94 s si es mayor; verde útil = ciclo − 6 s,
repartido en proporción a la demanda de cada eje con mínimo de 18 s. Los dos semáforos del puente usan los
mismos tiempos y cambian al empezar el ciclo siguiente.

Pendientes: ver `web/ESTADO_Y_PENDIENTES.md`.
