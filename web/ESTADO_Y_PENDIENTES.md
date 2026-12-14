# Estado y pendientes · Web del semáforo inteligente

*Traspaso para el equipo (actualizado el 13/12/2026, alineado con el commit `ba54e01` de causita: día continuo en bloques de 15 min, 5 protocolos × 6 escenarios × 3 semillas). Detalle técnico en `web/README.md`.*

## 1. Qué es y cómo usarla

Es una página estática (HTML + JS, sin servidor) que muestra la simulación de SUMO del cruce Javier Prado × Aviación y compara el semáforo de tiempo fijo con el adaptativo sin ML (persistencia) y con ML (Random Forest en el controlador; HistGradientBoosting y SVR como alternativas).

- **Abrir:** doble clic en `web/index.html`. Funciona sin internet.
- **Para traer cambios de causita:** `git fetch upstream` y `git merge upstream/main`, y luego:
  ```
  python web/tools/exportar_web_rf.py   # solo si cambió evaluacion_pareada_15min.csv o un modelo (necesita SUMO, ~3 min)
  python web/tools/json_a_js.py         # envuelve el JSON en web/data/datos_simulacion.js
  python web/tools/csv_a_web.py         # CSV de data/ → web/data/resultados.js
  ```
  `src/exportar_web_json.py` apunta a una carpeta de la PC de causita; por eso el JSON se genera con `web/tools/exportar_web_rf.py`, que reutiliza sus funciones sin modificar `src/`.

## 2. Archivos

```
web/
├── index.html                 página única con 7 secciones
├── css/estilo.css             estilo (el color de acento está en --acc)
├── js/nucleo.js               carga de datos y dibujo del cruce
├── js/simulador.js            simulador lado a lado / individual y KPIs
├── js/secciones.js            portada, mapa, gráficos, resultados, modelos
├── data/datos_simulacion.js   generado desde el JSON (no editar)
├── data/resultados.js         generado desde los CSV (no editar)
├── tools/exportar_web_rf.py
├── tools/json_a_js.py
└── tools/csv_a_web.py
```

## 3. Lo que falta en el JSON

- **Espera por modo en `curva_diurna_base_15min`:** hoy solo trae demanda (`ucp_mov1`, `veh_mov1`). Con la espera de fijo, sin ML y ML se podría graficar la comparación a lo largo del día.

## 4. Pendientes de la web

- [ ] Nombres del equipo (sección Metodología, hoy "Integrante 1…4").
- [ ] Nombre del producto (hoy "Semáforo inteligente").
- [ ] Color de acento definitivo (`--acc` y `--acc2` en `css/estilo.css`).
- [ ] Publicar en GitHub Pages desde una rama `mvp`, con la carpeta `web/`.
- [ ] Confirmar la cifra de la portada: 195 h, TomTom Traffic Index 2025 ("más de 8 días al año" en Lima). Falta el enlace a la fuente.
- [ ] Borrar la carpeta `Semaforo-TF_respaldo_web_2026-12-10` (al lado del repo): tiene los datos de ejemplo viejos y un JSON duplicado. Ya no se usa.

## 4b. Qué modelo usa el controlador

- **Random Forest** (`models/modelo_rf_15m.joblib`): es el ganador dentro de SUMO y el único ML que supera al adaptativo sin ML en los 6 escenarios (-12.3% de espera anual ponderada vs tiempo fijo).
- **El mejor en predicción sigue siendo HistGradientBoosting** (MAE 18.79 UCP, R² 0.937 en bloques de 15 min). Es el de `predicciones_test_ml.csv` y `models/mejor_modelo_ucp.joblib`. La web lo explica: predecir mejor no garantiza esperar menos.
- Los KPIs de la web son el promedio de 3 semillas (301–303) y coinciden con `data/resumen_estadistico_15min.csv`. Los clips animados son de la semilla 301.
- Las horas de la proyección anual de la web son horas-vehículo (20 162 h); el README de causita reporta horas-persona (30 190 h), que aplican ocupación por vehículo. CO₂ y combustible coinciden.

## 5. Observaciones del análisis

- **No hay data leakage:** la validación es agrupada por semilla.
- **Con 3 semillas, el Wilcoxon no puede dar p < 0,25.** El t-test pareado sí sale significativo en 5 de 6 escenarios vs tiempo fijo (Buses: p = 0,053).
- **Lo que el repo llama "LightGBM" es HistGradientBoosting** de scikit-learn. La web ya lo rotula bien; en el JSON la clave `lgbm` se mantiene como alias de `hgb`.
- **El modelo se entrenó con datos del semáforo fijo y se usa en el adaptativo.** Está en las limitaciones de la web.

## 6. Decisiones ya tomadas

- No usamos APIs ni datos en vivo. Eso queda como trabajo futuro.
- El foco es la simulación de este único cruce en SUMO. Otros cruces y Google Maps quedan fuera del alcance.
