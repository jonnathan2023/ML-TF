# Predicción de Congestión y Control Semafórico Adaptativo con Machine Learning

**Intersección Av. Javier Prado Este × Av. Aviación (San Borja, Lima, Perú)**  
*Nodo Estación La Cultura · C.C. La Rambla · Gran Teatro Nacional · Biblioteca Nacional*

> **🌐 Página web (simulador interactivo):** https://jonnathan2023.github.io/Semaforo-TF/web/  
> **🎤 Presentación:** https://jonnathan2023.github.io/Semaforo-TF/presentacion/presentacion.html

Proyecto de investigación aplicada bajo enfoque **CRISP-DM** que integra **aforos vehiculares oficiales de San Borja (diciembre 2025)**, **microsimulación continua de jornada completa (`13.5 h`, `06:30 a 20:00`) en Eclipse SUMO**, **predicción a 15 minutos en Unidades de Coche Patrón (UCP)** con **6 modelos de *Machine Learning*** y **validación en lazo cerrado vía TraCI** comparando **5 protocolos** (`Tiempo Fijo`, `Adaptativo sin ML` y el **Top 3 ML**).

---

## Principales Resultados

### 1. Modelado Predictivo de Carga UCP ($t + 15\text{ min}$)
Entrenado sobre `4,896` bloques supervisados de `15 minutos` (`24` jornadas completas = `324 horas` simuladas) con validación agrupada por semilla y evaluación en **3 días cotidianos** más **3 contingencias atípicas nunca vistas**:

| Modelo | MAE Estándar (UCP) | R² Estándar | MAPE (%) | MAE Estrés (UCP) | R² Estrés |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (LightGBM) (Top 1 offline)** | **18.79** | **0.9366** | **6.54%** | **23.39** | **0.8433** |
| **Random Forest (Top 2 offline)** | 20.59 | 0.9242 | 7.21% | 23.89 | 0.8364 |
| **SVR (RBF) (Top 3 offline)** | 20.90 | 0.9226 | 7.36% | 29.26 | 0.7796 |
| MLP (Red Neuronal) | 22.10 | 0.9141 | 7.80% | 27.36 | 0.8045 |
| KNN | 22.17 | 0.9130 | 7.83% | 26.93 | 0.8065 |
| Árbol de Decisión | 22.71 | 0.9094 | 8.05% | 26.93 | 0.8056 |
| *Referencia: Persistencia ($t+1 = t$)* | *24.83* | *0.8906* | *8.72%* | *26.56* | *0.8087* |

### 2. Competencia de los 5 Protocolos en SUMO (Lazo Cerrado)
**90 simulaciones continuas de jornada completa (`13.5 h`) = `1,215 horas` simuladas** (`5 protocolos × 6 escenarios × 3 semillas nuevas 301 a 303`).  
Se confirma que el líder offline (`LightGBM`) no necesariamente gana dentro del semáforo: **`Adaptativo + Random Forest`** resulta ser el **ganador global en SUMO** y el **único modelo ML que supera a `Adaptativo sin ML` en los 6 escenarios (`6/6`, `16/18` jornadas ganadas, `p = 0.0006`)**:

| Protocolo | Espera anual pond. (s) | Prom. cotidianos (s) | Prom. atípicos (s) | Red. vs. Fijo | CO₂ anual (t) | *p* vs. Sin ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adaptativo + Random Forest (Ganador SUMO)** | **25.73** | **24.74** | **31.85** | **-12.33%** | **9,950.0** | **`< 0.001`** |
| Adaptativo + LightGBM | 25.80 | 24.76 | 32.22 | -12.10% | 9,975.0 | `0.019` |
| Adaptativo + SVR (RBF) | 25.90 | 24.87 | 32.67 | -11.75% | 9,984.9 | `0.300` |
| Adaptativo sin ML (reactivo) | 26.60 | 25.58 | 32.55 | -9.37% | 10,045.6 | `-` |
| Tiempo Fijo actual (`42/42 s`) | 29.35 | 28.85 | 35.28 | 0.00% | 10,145.8 | `-` |

### 3. Impacto Ambiental y Económico Anual (`365 días`: Regla sola vs. Aporte puro del ML)

| Componente | Horas-persona / año | CO₂ evitado (t / año) | Combustible (L / año) | Beneficio económico (S/ / año) | Participación |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Regla adaptativa sola (`Sin ML` vs. `Fijo`) | 22,118 | 100.2 t | 42,469 L | S/ 412,398 | 61.1% |
| **2. Aporte adicional puro del ML (`Random Forest` vs. `Sin ML`)** | **8,072** | **95.6 t (48.8%)** | **40,549 L (48.8%)** | **S/ 263,103** | **38.9%** |
| **TOTAL SISTEMA (`Random Forest` vs. `Tiempo Fijo`)** | **30,190** | **195.8 t** | **83,018 L** | **S/ 675,501** | **100.0%** |

> El *Machine Learning* aporta el **38.9% del beneficio económico anual** y casi la mitad (**48.8%**) de todo el ahorro de combustible y $\text{CO}_2$ con **`S/ 0` en sensores adicionales**.

---

## Estructura del Repositorio

```text
.
├── notebooks/
│   └── Informe_Final_Proyecto_ML_Trafico.ipynb   # Informe final completo y ejecutable (10 tablas, 10 figuras)
├── src/
│   ├── aforo_oficial.py                          # Datos oficiales San Borja (Anexo 2), PCHIP continuo y factores UCP
│   ├── simulador_sumo.py                         # Red SUMO, demanda continua Poisson (13.5 h) y escenarios atípicos
│   ├── modelos_ml.py                             # Pipeline CRISP-DM y entrenamiento de los 6 modelos ML (15 min)
│   ├── controlador_adaptativo.py                 # Regla proporcional UCP + TraCI y evaluación de los 5 protocolos
│   ├── analisis_impacto.py                       # Pruebas pareadas, descomposición anual y valorización en S/
│   └── exportar_web_json.py                      # Exportador JSON para visualización web interactiva
├── web/                                          # Aplicativo web estático interactivo (simulador SUMO + resultados)
├── presentacion/                                 # Diapositivas de la presentación final (HTML)
├── data/                                         # Datasets de 15 min y resultados consolidados (CSV / JSON)
├── models/
│   ├── modelo_rf_15m.joblib                      # Random Forest (Ganador en SUMO)
│   ├── modelo_hgb_15m.joblib                     # HistGradientBoosting / LightGBM (Top 1 offline)
│   ├── modelo_svr_15m.joblib                     # SVR (RBF) (Top 3 offline)
│   └── mejor_modelo_ucp.joblib                   # Modelo líder offline exportado por modelos_ml.py
├── sumo/                                         # Red vial (.net.xml), paraderos, rutas base y .sumocfg
├── requirements.txt
└── README.md
```

---

## Inicio Rápido

### 1. Instalar dependencias
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Ver o re-ejecutar el Informe Final
El informe completo está listo con todas sus salidas en [`notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb`](notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb).  
Para re-ejecutarlo desde cero usando los resultados cacheados en `data/`:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb
```

### 3. Visualizar la simulación en SUMO GUI
Abre `sumo-gui` (incluido en `eclipse-sumo`) y carga la jornada continua base:
- `sumo/sim_base_jueves_dia_completo_s42.sumocfg` (Jueves continuo `06:30 a 20:00`, `13.5 horas`)

### 4. Reproducir el pipeline completo desde cero (opcional)
```bash
python src/aforo_oficial.py            # Genera aforos oficiales y curva continua PCHIP (15 min)
python src/modelos_ml.py               # Genera dataset (24 días = 324 h) y entrena los 6 modelos ML
python src/controlador_adaptativo.py   # Ejecuta la evaluación de los 5 protocolos (90 simulaciones)
python src/analisis_impacto.py         # Pruebas pareadas e impacto ambiental/económico anual
```
