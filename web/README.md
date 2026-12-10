# Web del MVP · Semáforo inteligente Javier Prado × Aviación

Página estática (HTML + JS, sin backend ni librerías) que muestra la simulación de SUMO del cruce y compara
el **semáforo de tiempo fijo** con el **semáforo adaptativo con ML (SVR)**.

Los datos salen de `data/datos_simulacion_web.json` (versionado en el repo), que exporta `exportar_web_json.py` directamente desde SUMO.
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
| El cruce | `geometria.calles`, `geometria.semaforos`, `geometria.hitos_san_borja`, `curva_diurna_base_15min` | datos por acceso: CSV de aforos |
| Simulador | `escenarios.*.clip_vivo.{fijo,con_ml}`, `escenarios.*.kpis` | ver abajo |
| ¿Cómo decide? | `metadata.ventana_control_min`, un reparto real del clip | gráfico de predicción: CSV |
| Resultados | `escenarios.*.kpis` (fijo, sin_ml, con_ml, lgbm), `resumen_anual` | |
| Modelos | — | CSV `resultados_modelos_ml.csv` |

### Simulador

- **Vista lado a lado** (tiempo fijo vs con ML) o **individual** (fijo / sin ML / con ML). Un modo sin clip
  en el JSON sale desactivado: hoy no hay clip `sin_ml`, y *Sobrecarga de buses* y *Evento San Borja* no
  traen `clip_vivo` (`tiene_clip_vivo: false`), así que muestran solo los KPIs del día.
- La línea de tiempo cubre el clip (181 cuadros = 3 min a 1 FPS) y se repite. Velocidades x1, x2, x4, x10.
- El JSON trae las posiciones `[x, y, ángulo, tipo]` cada 1 s **sin id de vehículo**; para animar suave
  entre segundos la web empareja cada vehículo con el más cercano del mismo tipo en el cuadro siguiente
  (≤ 22 m, sin retroceder). Un vehículo sin pareja aparece o desaparece con un fundido.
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
    ├── json_a_js.py
    └── csv_a_web.py
```

## Pendientes

- [ ] JSON final con las 3 semillas oficiales → volver a correr `json_a_js.py`.
- [ ] (Opcional) clip `sin_ml` y clips de *Sobrecarga de buses* y *Evento San Borja*: la web los toma sola.
- [ ] (Opcional) curva diurna de espera por modo (fijo / sin ML / ML): hoy `curva_diurna_base_15min` solo
      trae la demanda (`ucp_mov1`, `veh_mov1`); si se agrega, se puede graficar en *Resultados*.
- [ ] Confirmar la cifra de portada (TomTom Traffic Index 2025, "más de 8 días al año" en Lima) y enlazarla.
- [ ] Nombres del equipo (sección Metodología) y nombre final del producto.
