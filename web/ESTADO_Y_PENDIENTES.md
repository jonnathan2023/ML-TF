# Estado y pendientes · Web del semáforo inteligente

*Traspaso para el equipo (actualizado el 10/12/2026, alineado con el commit `73de9f9` de causita). Detalle técnico en `web/README.md`.*

## 1. Qué es y cómo usarla

Es una página estática (HTML + JS, sin servidor) que muestra la simulación de SUMO del cruce Javier Prado × Aviación y compara el semáforo de tiempo fijo con el adaptativo sin ML (persistencia) y con ML (SVR en el controlador; HistGradientBoosting como alternativa).

- **Abrir:** doble clic en `web/index.html`. Funciona sin internet.
- **Actualizar los datos:** el JSON vive en `data/datos_simulacion_web.json` (lo regenera `src/exportar_web_json.py` y viene con el repo de causita); después de cada `git merge upstream/main` correr:
  ```
  python web/tools/json_a_js.py
  ```
  El script envuelve el JSON en `web/data/datos_simulacion.js`, porque el navegador no deja leer un `.json` local con doble clic. El JSON no se modifica.
- **Si cambian los CSV de `data/`** (aforos del día continuo, predicciones, modelos): `python web/tools/csv_a_web.py`.
- **Para traer cambios de causita:** `git fetch upstream` y `git merge upstream/main`, luego los dos scripts de arriba.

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
├── tools/json_a_js.py
└── tools/csv_a_web.py
```

## 3. Lo que falta en el JSON

La web toma estos datos sola cuando aparezcan:

- **Clip `sin_ml`:** hoy la opción "sin ML" de la vista individual sale desactivada.
- **Clips de *Sobrecarga de buses* y *Evento San Borja*:** hoy esos escenarios muestran solo los KPIs.
- **Espera por modo en `curva_diurna_base_15min`:** hoy solo trae demanda (`ucp_mov1`, `veh_mov1`). Con la espera de fijo, sin ML y ML se puede graficar la comparación a lo largo del día.

## 4. Pendientes de la web

- [ ] Nombres del equipo (sección Metodología, hoy "Integrante 1…4").
- [ ] Nombre del producto (hoy "Semáforo inteligente").
- [ ] Color de acento definitivo (`--acc` y `--acc2` en `css/estilo.css`).
- [ ] Publicar en GitHub Pages desde una rama `mvp`, con la carpeta `web/`.
- [ ] Confirmar la cifra de la portada: 195 h, TomTom Traffic Index 2025 ("más de 8 días al año" en Lima). Falta el enlace a la fuente.
- [ ] Cuando llegue el JSON con varias semillas, volver a correr `json_a_js.py` y quitar "una sola semilla (301)" de *Resultados* y *Limitaciones* en `index.html`.
- [ ] Borrar la carpeta `Semaforo-TF_respaldo_web_2026-12-10` (al lado del repo): tiene los datos de ejemplo viejos y un JSON duplicado. Ya no se usa.

## 4b. Qué modelo usa el controlador (revisado en el código)

- **En los datos de la web, el controlador usa el SVR.** `src/exportar_web_json.py` toma `con_ml` de la corrida `SVR_15m` y escribe `metadata.modelo_ganador = "SVR (RBF)"`. La web lee ese nombre, así que si cambia en el JSON cambia sola.
- **El mejor en predicción es HistGradientBoosting** (MAE 11.31 vs 11.64 del SVR). Es el que se guarda en `models/mejor_modelo_ucp.joblib` y el de `predicciones_test_ml.csv`.
- **Dentro del semáforo el SVR deja menos espera que HGB en 5 de 6 escenarios**, por eso la web dice que predecir mejor no garantiza esperar menos.
- **A confirmar con causita:**
  - El SVR del JSON se carga de una ruta local de su PC (`svr_15m_dia.joblib` en una carpeta scratch), no de `models/`. Para que otro pueda reproducir el JSON, ese modelo y los CSV `res_15m_*.csv` deberían estar en el repo.
  - `src/controlador_adaptativo.py` carga `models/mejor_modelo_ucp.joblib`, que ahora es HGB, pero su documentación y el capítulo 6 del informe dicen SVR. El informe dice "ganador SVR" en la portada y en las conclusiones y "ganador HGB" en la sección 5.3.
  - Ventana: el modelo se entrena prediciendo 5 min (`predicciones_test_ml.csv`) y el control del día completo usa ventanas de 15 min (`ventana_control_min: 15`). Conviene explicarlo en el informe.

## 5. Recomendaciones del análisis del modelo

- **No hay data leakage:** la validación es agrupada por semilla.
- **Los modelos casi empatan en métricas** (HGB 11.31, SVR 11.64, RF 11.80 de MAE). Nos quedamos con el SVR por su desempeño dentro del semáforo, no por su MAE.
- **Falta validar la tabla final** con 5 a 10 semillas nuevas y la prueba de Wilcoxon pareada. La semilla 301 ya se usó en la exploración, así que no sirve como prueba independiente.
- **"Destaca en congestión alta" sale de un solo escenario** (Demanda alta). En *Sobrecarga de buses* gana el LGBM. Hay que matizar esa frase.
- **Los umbrales del controlador se validaron con la misma semilla de evaluación.** Conviene separarlas.
- **El modelo se entrenó con datos del semáforo fijo y se usa en el adaptativo.** Ya está en las limitaciones de la web; falta en el informe.
- **Lo que el repo llama "LightGBM" es HistGradientBoosting** de scikit-learn. La web ya lo rotula bien; falta corregirlo en el informe, en `resultados_modelos_ml.csv` y en la clave `lgbm` del JSON.
- **En el README del repo, los escenarios 4 y 5 están invertidos.**
- **La portada del informe no tiene los nombres** del equipo.

## 6. Decisiones ya tomadas

- No usamos APIs ni datos en vivo. Eso queda como trabajo futuro.
- El foco es la simulación de este único cruce en SUMO. Otros cruces y Google Maps quedan fuera del alcance.
