# Estado y pendientes · Web del semáforo inteligente

*Traspaso para el equipo (10/12/2026). Detalle técnico en `web/README.md`.*

## 1. Qué es y cómo usarla

Es una página estática (HTML + JS, sin servidor) que muestra la simulación de SUMO del cruce Javier Prado × Aviación y compara el semáforo de tiempo fijo con el adaptativo con ML (SVR).

- **Abrir:** doble clic en `web/index.html`. Funciona sin internet.
- **Actualizar los datos:** el JSON vive en `data/datos_simulacion_web.json` (lo regenera `src/exportar_web_json.py` y viene con el repo de causita); después de cada `git merge upstream/main` correr:
  ```
  python web/tools/json_a_js.py
  ```
  El script envuelve el JSON en `web/data/datos_simulacion.js`, porque el navegador no deja leer un `.json` local con doble clic. El JSON no se modifica.
- **Si cambian los CSV de `data/`** (aforos, predicciones, modelos): `python web/tools/csv_a_web.py`.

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
- [ ] Confirmar con causita qué modelo usa el controlador final (HistGradientBoosting ya es el de menor error en predicción) y ajustar los textos de la web.
- [ ] Publicar en GitHub Pages desde una rama `mvp`, con la carpeta `web/`.
- [ ] Confirmar la cifra de la portada: 195 h, TomTom Traffic Index 2025 ("más de 8 días al año" en Lima). Falta el enlace a la fuente.

## 5. Recomendaciones del análisis del modelo

- **No hay data leakage:** la validación es agrupada por semilla.
- **Los modelos empatan en métricas.** Nos quedamos con el SVR por su desempeño dentro del semáforo, no por su MAE.
- **Falta validar la tabla final** con 5 a 10 semillas nuevas y la prueba de Wilcoxon pareada. La semilla 301 ya se usó en la exploración, así que no sirve como prueba independiente.
- **"Destaca en congestión alta" sale de un solo escenario** (Demanda alta). En *Sobrecarga de buses* gana el LGBM. Hay que matizar esa frase.
- **Los umbrales del controlador se validaron con la misma semilla de evaluación.** Conviene separarlas.
- **El modelo se entrenó con datos del semáforo fijo y se usa en el adaptativo.** Esto va en las limitaciones.
- **Lo que hoy se llama "LightGBM" es HistGradientBoosting.** Hay que corregirlo en el informe y en el JSON (clave `lgbm`). La web también lo rotula "LightGBM": en `js/secciones.js` (`SERIES`) y en `js/simulador.js` (`kpis`).
- **En el README del repo, los escenarios 4 y 5 están invertidos.**
- **La portada del informe no tiene los nombres** del equipo.

## 6. Decisiones ya tomadas

- No usamos APIs ni datos en vivo. Eso queda como trabajo futuro.
- El foco es la simulación de este único cruce en SUMO. Otros cruces y Google Maps quedan fuera del alcance.
