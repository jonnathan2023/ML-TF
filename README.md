# Predicción de Congestión y Control Semafórico Adaptativo con Machine Learning

**Intersección Av. Javier Prado Este × Av. Aviación (San Borja, Lima — Perú)**  
*Nodo Estación La Cultura · C.C. La Rambla · Gran Teatro Nacional · Biblioteca Nacional*

Proyecto de investigación aplicada bajo enfoque **CRISP-DM** que combina **aforos vehiculares oficiales de San Borja (dic. 2025)**, **microsimulación estocástica en Eclipse SUMO (proceso de Poisson)**, **predicción a 5 minutos en Unidades de Coche Patrón (UCP)** con modelos de *Machine Learning* y **control semafórico adaptativo en tiempo real vía TraCI**.

---

## Principales Resultados

### 1. Modelado Predictivo de Carga UCP ($t + 5\text{ min}$)
Entrenado sobre `7,656` ventanas de 5 minutos (`58` simulaciones estocásticas) con validación cruzada agrupada por semilla (cero fuga de información):

| Modelo | MAE Prueba Estándar (UCP) | R² Prueba Estándar | MAE Prueba de Estrés (UCP) | R² Prueba de Estrés |
| :--- | :---: | :---: | :---: | :---: |
| **SVR (RBF) — Ganador** | **11.64** | **0.9024** | 13.52 | 0.7744 |
| Random Forest | 11.80 | 0.9000 | **12.87** | 0.7912 |
| MLP (Red Neuronal) | 12.01 | 0.8965 | 12.91 | **0.7949** |
| KNN | 12.06 | 0.8942 | 15.86 | 0.6958 |
| Árbol de Decisión | 12.73 | 0.8844 | 16.10 | 0.6721 |
| *Referencia: Persistencia ($t+1 = t$)* | *14.38* | *0.8550* | *14.91* | *0.7221* |

### 2. Evaluación Pareada: Tiempo Fijo (`42/42 s`) vs. Semáforo Adaptativo ML (SVR)
**120 simulaciones pareadas** (`6` escenarios × `10` semillas nuevas `301–310` × `2` controles = `360 horas` simuladas). El controlador adaptativo ganó en **58 de 60 corridas (`96.7%`)** y alcanzó significancia estadística ($p < 0.05$, *t-test* pareado) en los **6 escenarios**:

| Escenario | Espera Fijo (s) | Espera SVR (s) | Reducción Espera | *p* (*t-test*) | CO₂ evitado (3 h) | Beneficio (S/ / 3 h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Demanda Baja (Mediodía fluido)** | 15.5 ± 0.3 | 10.1 ± 0.1 | **-34.4%** | `< 0.001` | 102 kg (-3.5%) | S/ 360 |
| **2. Desvío del Túnel JP (Estrés asimétrico)** | 48.1 ± 2.1 | 38.6 ± 3.0 | **-19.9%** | `< 0.001` | **492 kg (-6.5%)** | **S/ 1,460** |
| **3. Día Hábil Base (Tarde–Noche, La Rambla)** | 24.9 ± 1.3 | 21.9 ± 1.3 | **-11.9%** | `< 0.001` | 105 kg (-1.7%) | S/ 376 |
| **4. Día Hábil Base (Mañana, hora punta)** | 36.0 ± 2.8 | 34.2 ± 2.8 | **-4.9%** | `0.010` | 7 kg (-0.1%) | S/ 112 |
| **5. Demanda Alta (Saturación generalizada)** | 62.2 ± 2.6 | 59.5 ± 1.8 | **-4.3%** | `< 0.001` | 222 kg (-2.1%) | S/ 589 |
| **6. Sobrecarga de Buses (Est. La Cultura)** | 69.9 ± 4.1 | 67.7 ± 2.9 | **-3.1%** | `0.034` | 155 kg (-1.5%) | S/ 409 |

> **Proyección anual conservadora** (`250 días hábiles × 3 franjas cotidianas` = 9 h/día): **10,950 horas-persona** recuperadas, **53.5 toneladas de CO₂** evitadas, **22,800 L** de combustible ahorrados y **~S/ 212,025 / año** en beneficio económico en una sola intersección.

---

## Estructura del Repositorio

```text
proyecto_san_borja/
├── notebooks/
│   └── Informe_Final_Proyecto_ML_Trafico.ipynb   # Informe final completo y ejecutable (8 tablas, 8 figuras)
├── src/
│   ├── aforo_oficial.py                          # Datos oficiales San Borja (Anexo 2) y calibración UCP
│   ├── simulador_sumo.py                         # Red SUMO (500 m), demanda Poisson y escenarios de estrés
│   ├── modelos_ml.py                             # Pipeline CRISP-DM y comparativa de los 5 modelos ML
│   ├── controlador_adaptativo.py                 # Controlador semafórico adaptativo (SVR + TraCI) y evaluación pareada
│   ├── analisis_impacto.py                       # Pruebas pareadas (t-test / Wilcoxon), CO2 y valorización en S/
│   └── construir_informe_notebook.py             # Generador reproducible del cuaderno maestro
├── data/                                         # Datasets procesados y resultados en caché (CSV)
├── models/
│   └── mejor_modelo_ucp.joblib                   # Modelo SVR (RBF) entrenado
├── sumo/                                         # Red vial (.net.xml), paraderos, rutas y configs (.sumocfg)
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
El informe completo está listo con todos sus resultados en [`notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb`](notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb).  
Para regenerarlo y re-ejecutarlo desde cero usando los resultados cacheados en `data/`:
```bash
python src/construir_informe_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb
```

### 3. Visualizar la simulación en SUMO GUI
Abre el ejecutable de `sumo-gui` (incluido en `eclipse-sumo`) y carga cualquiera de los escenarios base:
- `sumo/sim_jueves_manana_s42.sumocfg` (Hora punta mañana `06:30–09:30`)
- `sumo/sim_jueves_mediodia_s42.sumocfg` (Mediodía `12:00–15:00`)
- `sumo/sim_jueves_tarde_noche_s42.sumocfg` (Tarde–noche `17:00–20:00`)

### 4. Reproducir el pipeline completo desde cero (opcional)
```bash
python src/aforo_oficial.py            # Genera CSV oficial de aforos
python src/modelos_ml.py               # 58 simulaciones SUMO + entrena los 5 modelos ML
python src/controlador_adaptativo.py   # Ejecuta la evaluación pareada (120 simulaciones)
python src/analisis_impacto.py         # Pruebas estadísticas pareadas e impacto ambiental/económico
```
