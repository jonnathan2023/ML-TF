"""
Construye el Cuaderno Maestro con formato de Informe Final de Investigación:
proyecto_san_borja/notebooks/Informe_Final_Proyecto_ML_Trafico.ipynb

Sigue estrictamente la estructura oficial del curso (7 secciones + enfoque CRISP-DM)
y se irá actualizando incrementalmente conforme avancemos las fases del proyecto.
"""

from pathlib import Path
import nbformat as nbf


def construir_informe():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}

    celdas = []

    def md(texto: str):
        celdas.append(nbf.v4.new_markdown_cell(texto.strip()))

    def code(codigo: str):
        celdas.append(nbf.v4.new_code_cell(codigo.strip()))

    # =========================================================================
    # PORTADA Y SECCIÓN 1: TÍTULO DEL PROYECTO
    # =========================================================================
    md(r"""
# TRABAJO DE INVESTIGACIÓN: INFORME FINAL

## 1. Título del Proyecto

**Sistema Inteligente de Predicción de Congestión Vehicular y Optimización Adaptativa de Tiempos Semafóricos Ponderada por Tipo Vehicular en la Intersección Av. Javier Prado Este × Av. Aviación (San Borja) mediante Machine Learning**

---

| Campo | Detalle |
| :--- | :--- |
| **Ámbito geográfico** | Distrito de San Borja, Lima Metropolitana: Intersección Av. Javier Prado Este × Av. Aviación (nodo Estación La Cultura / La Rambla / Gran Teatro Nacional) |
| **Enfoque metodológico** | CRISP-DM (*Cross-Industry Standard Process for Data Mining*) con validación en lazo cerrado mediante microsimulación vehicular (Eclipse SUMO + TraCI) |
| **Alcance completado** | **Fases 1 a 4 completadas:** (1) Jornada continua calibrada de `13.5 h` (`06:30 a 20:00`) en SUMO a partir de los aforos oficiales de San Borja, (2) 6 modelos de *Machine Learning* en bloques de `15 min` (`4,896` registros; líder offline `HistGradientBoosting`, `R² = 0.937`), (3) Controlador semafórico adaptativo proporcional ponderado por UCP y (4) Competencia en SUMO de **5 protocolos** (`Tiempo Fijo`, `Adaptativo sin ML` y el **Top 3 ML**) en **6 escenarios × 3 semillas (`90` simulaciones = `1,215 horas`)**, confirmando a **Random Forest** como ganador en lazo cerrado (`-12.3%` de espera anual, `195.8 t CO₂` y `S/ 675,501/año`, con `38.9%` del beneficio atribuible puramente al ML). |
""")

    # =========================================================================
    # SECCIÓN 2: PLANTEAMIENTO DEL PROBLEMA Y JUSTIFICACIÓN
    # =========================================================================
    md(r"""
## 2. Planteamiento del Problema y Justificación

### ¿Cuál es el problema?
El tráfico en Lima es un problema diario que cuesta tiempo, combustible y calidad de vida: se estima que la congestión en la capital genera pérdidas cercanas a **S/ 20,000 millones al año** (alrededor del **2% del PBI nacional**), además de incrementar las emisiones contaminantes de miles de vehículos detenidos con el motor encendido.

Uno de los cruces más críticos de la ciudad está en **San Borja**, en la intersección de la **Av. Javier Prado Este con la Av. Aviación** (nodo de la Estación La Cultura, el Centro Comercial La Rambla, el Gran Teatro Nacional y la Biblioteca Nacional). En esta esquina confluyen la pista auxiliar de Javier Prado, las rampas del túnel de la Vía Expresa, los buses del Corredor Rojo y el transporte público de Av. Aviación. Estudios municipales recientes (2026) clasifican este punto en **Nivel de Servicio F** (saturado), con buses avanzando a **12.6 km/h** y autos particulares cayendo hasta **7.2 km/h** en hora punta.

El problema de fondo de los **semáforos tradicionales de tiempos fijos** es que repiten siempre la misma duración de luz verde para cada avenida, ignorando que el volumen de vehículos cambia continuamente y rara vez llega equilibrado entre ambos ejes:
- **Días de baja demanda (fines de semana o feriados):** El flujo vehicular cae con fuerza, pero un ciclo fijo largo (`90 s`) mantiene a los vehículos esperando innecesariamente frente a pistas prácticamente vacías.
- **Horas punta desbalanceadas (mañana vs. tarde–noche):** En la mañana la carga se concentra en Javier Prado hacia el oeste, mientras que en la tarde–noche el flujo dominante se invierte hacia el este y crece la presión desde Av. Aviación; un reparto inmóvil favorece al sentido equivocado durante buena parte de la jornada.
- **Días de alta congestión (viernes o quincenas):** El aumento de autos y la mayor lentitud de los buses en los paraderos saturan los accesos principales, pero el semáforo fijo no puede ampliar el ciclo ni reasignar segundos donde realmente crecen las colas.
- **Eventos atípicos en la zona:** Un desvío por incidente dentro del Túnel de Javier Prado, una sobrecarga de buses en Estación La Cultura o un evento masivo en el Gran Teatro Nacional / La Rambla recarga bruscamente un solo eje mientras la avenida transversal desperdicia luz verde.

En cualquiera de estos escenarios, mantener tiempos rígidos frente a demandas desbalanceadas hace que el semáforo fijo sea estructuralmente ineficiente: **regala segundos valiosos de verde al sentido despejado mientras el sentido crítico colapsa**.

### ¿Qué planteamos hacer?
La idea base para superar al semáforo fijo es un **semáforo adaptativo**: un sistema que cambia sus tiempos según cuántos vehículos están llegando. Cuando hay poco tráfico, hace los cambios de luz más rápidos para que nadie espere frente a calles vacías; cuando una avenida viene cargada, le entrega más segundos de luz verde. Además, no trata a todos los vehículos igual: como un bus ocupa mucho más espacio y lleva a decenas de personas, pesa más en el reparto que un auto o una moto, siempre respetando un tiempo mínimo de verde para que peatones y conductores crucen con seguridad.

El problema en la vida real es que instalar sensores que midan segundo a segundo cada detalle del tráfico en todo el cruce es caro y difícil de mantener. Lo que sí es práctico es recibir **conteos de vehículos cada 15 minutos**. Sin embargo, en 15 minutos el tránsito puede cambiar bastante: si el semáforo solo mira lo que acaba de pasar y reacciona tarde, cuando llega una oleada fuerte de vehículos el cruce ya se llenó de colas antes de que el sistema alcance a corregir.

Por eso proponemos combinar **predicción con Machine Learning** y una **regla matemática sencilla** en dos pasos:
1. **Anticiparse 15 minutos con Machine Learning:** Con el conteo recién cerrado, el comportamiento de la última media hora, la velocidad de los vehículos y la hora del día, un modelo predice cuánta carga vehicular va a llegar a cada avenida en los próximos 15 minutos.
2. **Repartir la luz verde antes del atasco:** Esa predicción pasa directo a una fórmula simple que calcula cuántos segundos de verde darle a Javier Prado y cuántos a Aviación, manteniendo sincronizados ambos lados del puente. Así el semáforo se prepara antes de que llegue el pico de tráfico.

Para construir y probar todo esto usamos el simulador vehicular **SUMO**, que cumple un rol mucho más importante que una simple animación visual: primero, a partir de los conteos reales de San Borja, **genera datos detallados de cómo se forman las colas, las paradas de buses y las velocidades** en varios días distintos para entrenar los modelos de *Machine Learning*; y segundo, funciona como un **laboratorio realista** donde podemos probar nuestro semáforo en vivo (viendo cómo cada cambio de luz afecta al tráfico de los minutos siguientes) y comparar bajo exactamente las mismas llegadas de vehículos al semáforo fijo, a un semáforo adaptativo sin ML y a nuestra propuesta con ML.

### ¿Por qué es útil este enfoque?
- **Es viable y de bajo costo adicional:** Aprovecha las pistas actuales sin obras ni cierres, y solo requiere conteos cada 15 minutos en los accesos del cruce. Una vez disponible esa información básica, correr el modelo predictivo toma milisegundos en una computadora común y no pide sensores extra.
- **Es claro y seguro para el tránsito:** En lugar de dejar las luces en manos de una *caja negra* difícil de explicar, el *Machine Learning* solo estima cuántos vehículos vienen, mientras que una fórmula matemática transparente decide los segundos de verde respetando siempre los mínimos peatonales y la coordinación del puente.
- **Demuestra con honestidad cuánto aporta el Machine Learning:** Al comparar en **SUMO** tres escenarios idénticos (*Tiempo Fijo*, *Adaptativo sin ML* y *Adaptativo con ML*), podemos medir con cifras exactas cuánto ahorro logra la regla adaptativa por sí sola y cuánto beneficio adicional aporta realmente la predicción.
- **Se valida en un entorno seguro y replicable:** Simular el cruce con sus paraderos del Corredor Rojo, las rampas del túnel y días atípicos permite medir ahorros reales en tiempo de espera, combustible y $\text{CO}_2$ sin afectar a los conductores, dejando una base replicable a otros cruces de Javier Prado.
""")

    # =========================================================================
    # SECCIÓN 3: OBJETIVOS
    # =========================================================================
    md(r"""
## 3. Objetivos

### 3.1. Objetivo General
Diseñar y probar en simulación un sistema basado en *Machine Learning* que prediga con **15 minutos de anticipación** la carga vehicular que llegará a cada acceso del cruce **Av. Javier Prado Este con Av. Aviación (San Borja)** y ajuste la luz verde mediante una regla proporcional, buscando reducir los tiempos de espera y las emisiones tanto frente al semáforo actual de tiempos fijos como frente a un semáforo adaptativo sin predicción.

### 3.2. Objetivos Específicos
1. **Reconstruir el comportamiento real del cruce en SUMO:** Procesar los conteos de vehículos levantados en San Borja y completar los tramos intermedios del día (`06:30–20:00`) para simular en **SUMO** una jornada continua realista del cruce *Javier Prado con Aviación* bajo el semáforo actual de tiempos fijos.
2. **Predecir la carga vehicular de los próximos 15 minutos:** Preparar el conjunto de datos siguiendo la metodología **CRISP-DM** y comparar distintos modelos de *Machine Learning* (**SVR, HistGradientBoosting/LightGBM, Random Forest, Redes Neuronales MLP, Árboles de Decisión y KNN**) para identificar cuáles predicen mejor la carga vehicular del siguiente bloque de 15 minutos.
3. **Definir una regla sencilla para repartir la luz verde:** Formular una regla matemática directa que convierta la carga predicha (ponderada por tipo de vehículo en UCP) en segundos de luz verde sincronizados para ambos lados del puente, respetando siempre tiempos mínimos de seguridad.
4. **Comparar el desempeño en días normales y escenarios atípicos:** Evaluar mediante simulaciones repetidas bajo el mismo tráfico exacto tres configuraciones (**Tiempo Fijo**, **Adaptativo sin ML** y **Adaptativo con ML**), tanto en días comunes como en contingencias reales (desvío del túnel, sobrecarga de buses y eventos masivos), cuantificando el ahorro en tiempo de espera, combustible y emisiones de $\text{CO}_2$.
""")

    # =========================================================================
    # SECCIÓN 4: MARCO TEÓRICO Y TÉCNICAS APLICABLES
    # =========================================================================
    md(r"""
## 4. Marco Teórico y Técnicas de Machine Learning Aplicables

En esta sección se presentan únicamente los conceptos necesarios para entender cómo funciona el proyecto y **para qué se usa cada uno** dentro de nuestra solución.

### 4.1. Conceptos de tráfico y simulación utilizados

- **Unidades de Coche Patrón (UCP):**  
  *¿Qué es?* Es una medida estándar en ingeniería de tránsito que convierte distintos tipos de vehículos a "autos equivalentes", ya que no ocupan el mismo espacio en la pista ni demoran igual al cruzar un semáforo.  
  *¿Para qué lo usamos?* Para resumir en un solo número la **carga real** de cada avenida:
  $$L_{i,t} = \sum_{k} \alpha_k \cdot N_{i,k,t}$$
  Por ejemplo, si en 15 minutos llegan 30 autos ($\alpha = 1.0$) y 10 buses ($\alpha = 3.0$), la carga es $30(1.0) + 10(3.0) = 60\text{ UCP}$. Así evitamos tratar igual a una avenida llena de buses que a una con solo autos o motos.

- **Reconstrucción de jornada continua (Interpolación PCHIP):**  
  *¿Qué es?* PCHIP (*Piecewise Cubic Hermite Interpolating Polynomial*) es un método clásico de interpolación para series temporales que une bloques medidos mediante curvas suaves y monótonas, sin generar picos ni rebotes artificiales.  
  *¿Para qué lo usamos?* Como los conteos de campo se levantaron en tres franjas de 3 horas (mañana, mediodía y tarde/noche), usamos PCHIP para estimar los dos tramos valle intermedios (`09:30–12:00` y `15:00–17:00`) manteniendo intactos los 72 registros originales, y así simular una jornada continua realista de `13.5 horas` (`06:30–20:00`).

- **Microsimulación vehicular en SUMO y llegadas aleatorias (Proceso de Poisson):**  
  *¿Qué es?* **SUMO** (*Simulation of Urban MObility*) es un simulador donde cada vehículo se modela de forma individual (acelera, frena en los semáforos, para en los paraderos y forma colas reales). Como en la vida real los carros no llegan con reloj cada $X$ segundos exactos, modelamos sus llegadas con un **proceso de Poisson**, donde el tiempo entre un vehículo y el siguiente varía al azar según una distribución exponencial.  
  *¿Para qué lo usamos?* Primero, para generar una base de datos rica y realista (con colas, velocidades y tiempos de parada) sobre varios días aleatorios que permita entrenar los modelos de *Machine Learning*. Segundo, para probar el semáforo en lazo cerrado y comparar cara a cara el rendimiento de cada estrategia bajo exactamente las mismas llegadas de vehículos.

- **Regla proporcional sincronizada de asignación de luz verde:**  
  *¿Qué es?* Es la fórmula matemática que convierte las predicciones de carga UCP de los próximos 15 minutos en segundos concretos de luz verde para **Av. Javier Prado** y **Av. Aviación**, manteniendo ambos semáforos del puente (`J_IZQ` y `J_DER`) exactamente con el mismo ciclo para evitar bloqueos en el tramo intermedio. Funciona en tres pasos simples:
  1. **Elegir el largo del ciclo ($C$, entre `52 s` y `94 s`):** según la carga total esperada en el cruce. Si hay poco tráfico, el ciclo es corto (`52 s` a `72 s`) para que nadie espere demasiado; si el cruce está congestionado, el ciclo se amplía (`72 s` a `94 s`) para aprovechar mejor cada fase verde y perder menos tiempo en cambios de luz.
  2. **Separar la luz amarilla y asegurar el mínimo peatonal:** al ciclo elegido se le restan `6 s` de luz amarilla (`3 s` por cada eje), quedando el tiempo útil de luz verde $G_{\text{útil}} = C - 6$. Además, cada avenida tiene garantizado un **mínimo de seguridad** de $g_{\min} = 18\text{ s}$ para proteger el cruce de peatones y evitar que algún sentido quede atrapado.
  3. **Repartir el verde en proporción a la carga crítica de cada eje:** tomamos el sentido más cargado de Javier Prado ($D_{\text{JP}} = \max(\hat{L}_{\text{JP baja}}, \hat{L}_{\text{JP sube}})$) y el sentido más cargado de Aviación ($D_{\text{Avi}} = \max(\hat{L}_{\text{Avi izq}}, \hat{L}_{\text{Avi der}})$), y repartimos $G_{\text{útil}}$ de forma proporcional respetando el piso y techo de seguridad:
  $$g_{\text{JP}} = \text{clip}\!\left(G_{\text{útil}} \cdot \frac{D_{\text{JP}}}{D_{\text{JP}} + D_{\text{Avi}}},\; g_{\min},\; G_{\text{útil}} - g_{\min}\right), \qquad g_{\text{Avi}} = G_{\text{útil}} - g_{\text{JP}}$$
  *Ejemplo práctico:* supongamos que por el volumen predicho el ciclo dura **80 segundos**. Al descontar `6 s` de amarillo quedan **74 segundos de verde útil** para repartir, con al menos `18 s` asegurados por avenida. Si el modelo predice que Javier Prado recibirá el doble de carga que Aviación (por ejemplo `240 UCP` frente a `120 UCP`), Javier Prado recibe dos tercios del verde útil (`49 s`) y Aviación el tercio restante (`25 s`). Si el desbalance fuera aún mayor (por ejemplo `5 a 1`), la proporción pura daría `12 s` a Aviación, pero la regla de seguridad automáticamente le reserva sus `18 s` mínimos y le entrega los `56 s` restantes a Javier Prado.  
  *¿Para qué lo usamos?* Porque conecta la predicción del modelo de *Machine Learning* con el semáforo mediante una regla limpia, transparente y sin constantes arbitrarias, permitiendo además evaluar exactamente la misma fórmula con y sin ML.

### 4.2. Metodología y técnicas de Machine Learning

- **Metodología CRISP-DM:**  
  Es el estándar de trabajo que ordena el proyecto en cuatro etapas claras: (1) comprender el problema y los datos reales, (2) limpiar y preparar las variables, (3) entrenar y evaluar los modelos predictivos, y (4) desplegar y validar el mejor enfoque en la simulación.

- **Modelos supervisados de Machine Learning (regresión):**  
  Como nuestro objetivo es predecir un valor numérico continuo (la carga vehicular en UCP del siguiente bloque de 15 minutos) a partir del horario, los conteos previos y el estado actual del cruce, entrenamos y comparamos seis algoritmos representativos:
  - **Máquinas de Vectores de Soporte para Regresión (SVR):** Busca una curva de predicción suave y estable que generaliza bien ante cambios fuertes de tráfico sin sobreajustarse.
  - **Gradient Boosting por Histogramas (`HistGradientBoosting`, familia LightGBM):** Construye árboles de forma secuencial corrigiendo los errores previos mediante histogramas de alta velocidad; es una referencia actual en datos tabulares por su precisión y rapidez.
  - **Red Neuronal Artificial (MLP, Perceptrón Multicapa):** Aprende relaciones no lineales entre el horario, el historial reciente y la carga que se aproxima.
  - **Árboles de Decisión y Random Forest:** Construyen reglas fáciles de interpretar; *Random Forest* promedia múltiples árboles en paralelo para reducir la varianza y ganar estabilidad.
  - **K-Vecinos Más Cercanos (KNN):** Estima la carga futura buscando en el historial los momentos más parecidos al estado actual del cruce.

- **Criterios de evaluación:**  
  - **Evaluación predictiva (offline):** Comparamos los seis modelos usando **MAE** (error promedio en UCP), **RMSE** (que penaliza más los errores grandes) y **$R^2$** (porcentaje de variación explicado), separando corridas completas de entrenamiento y prueba (`GroupKFold`) para evitar fugas de datos. Además, los modelos se entrenan únicamente con días normales y se prueban también en escenarios atípicos nunca vistos.
  - **Evaluación en simulación (online en SUMO):** Los mejores modelos compiten en corridas repetidas de jornada completa (`13.5 horas` por simulación) bajo exactamente las mismas llegadas aleatorias frente a dos líneas base: el **semáforo de Tiempo Fijo** y el **semáforo Adaptativo sin ML (reactivo)**. Sobre las diferencias pareadas se aplican pruebas estadísticas (*t-test* pareado y *Wilcoxon*) para comprobar que las mejoras en espera y emisiones son reales y no producto del azar.
""")

    # =========================================================================
    # SECCIÓN 5: METODOLOGÍA Y DATOS (CRISP-DM)
    # =========================================================================
    md(r"""
## 5. Metodología y Datos (Enfoque CRISP-DM)

### 5.1. Comprensión de los Datos: ¿De dónde salen los números reales?

Para evitar trabajar con volúmenes inventados o suposiciones genéricas, buscamos información pública real del cruce y encontramos el **Estudio de Movilidad Urbana del Plan Específico "Javier Prado - San Borja"** (Municipalidad de San Borja e Instituto Metropolitano de Planificación, 2026). Este documento incluye conteos vehiculares de campo levantados el **jueves 18 de diciembre de 2025**, registrados en bloques de **15 minutos** durante tres franjas representativas del día:
- **Mañana (`06:30 a 09:30`):** hora pico registrada de `07:00 a 08:00`.
- **Mediodía (`12:00 a 15:00`):** hora pico registrada de `12:00 a 13:00`.
- **Tarde y noche (`17:00 a 20:00`):** hora pico registrada de `18:15 a 19:15`.

Contar con este estudio técnico nos aporta dos ventajas clave que elevan mucho el realismo del proyecto:
1. **Geometría y operación real del cruce:** El documento no solo entrega cantidades de vehículos, sino que describe con precisión la infraestructura real de la esquina: una pista auxiliar en Av. Javier Prado con **2 carriles de uso mixto por sentido**, dos cruces semaforizados unidos por el puente de Av. Aviación, la ubicación de los paraderos del **Corredor Rojo** y de **Av. Aviación** (Estación La Cultura), y las rampas exclusivas hacia el túnel de la Vía Expresa, donde el propio aforo confirma que el **`99.7%`** son autos particulares (sin buses ni motos). Gracias a esto podemos modelar la intersección tal como funciona en la práctica, en lugar de usar un cruce genérico.
2. **Desglose completo por tipo de vehículo:** Cada intervalo de 15 minutos separa el flujo en autos y camionetas (`AU`), combis (`CR`), microbuses (`MI`), buses grandes (`OM`), camiones (`CA`), motocicletas (`MTL`), bicicletas (`BI`) y otros (`OTRO`). Este nivel de detalle nos permite convertir el conteo bruto a **Unidades de Coche Patrón (UCP)** usando los pesos oficiales del estudio (`auto = 1.00`, `bus = 3.00`, `camión = 2.50`, `moto = 0.75`, reproduciendo sus totales UCP con menos de `0.8%` de diferencia) y simular correctamente el efecto físico de los buses deteniéndose en paraderos y la aceleración más lenta de los camiones.

Además, fijamos una premisa central para todo el trabajo: **para efectos del proyecto asumimos que el sistema únicamente dispone de información vehicular en cortes cada 15 minutos**. Esta condición coincide exactamente con la resolución del estudio oficial de San Borja y refleja un escenario realista y económico para una municipalidad que no cuenta con sensores de alta densidad midiendo segundo a segundo cada carril.

#### Digitalización en CSV base y exploración inicial
Digitalizamos los **72 registros oficiales** de 15 minutos (36 bloques por cada uno de los dos movimientos medidos en Javier Prado sentido Este a Oeste: **Pista Auxiliar** e **Ingreso al Túnel**) en el archivo limpio [`data/aforo_oficial_san_borja_15min.csv`](../data/aforo_oficial_san_borja_15min.csv), verificando automáticamente cero valores faltantes y coincidencia exacta al 100% con los totales del informe original.
""")

    code(r"""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Rutas del proyecto
RAIZ = Path.cwd().resolve()
if RAIZ.name == "notebooks":
    RAIZ = RAIZ.parent
SRC_DIR = RAIZ / "src"
DATA_DIR = RAIZ / "data"
SUMO_DIR = RAIZ / "sumo"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aforo_oficial import exportar_csv, exportar_dia_continuo_csv
from simulador_sumo import compilar_red_sumo, ejecutar_simulacion_y_extraer

# Estilo visual limpio para los gráficos del informe
plt.rcParams.update({
    "figure.dpi": 115,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

# Generación y verificación del CSV oficial de aforos cada 15 minutos
csv_oficial = DATA_DIR / "aforo_oficial_san_borja_15min.csv"
df_aforo = exportar_csv(csv_oficial)

print(f"CSV oficial generado y verificado: {csv_oficial.relative_to(RAIZ)}")
print(f"Registros: {len(df_aforo)} intervalos de 15 min | Valores faltantes: {int(df_aforo.isna().sum().sum())}")
print("\nVista previa (primeras 8 filas de la pista auxiliar de Av. Javier Prado):")
cols_vista = ["fecha", "movimiento", "hora_inicio", "hora_fin", "periodo", "AU", "OM", "CA", "MTL", "total_15min", "ucp_15min"]
df_aforo[cols_vista].head(8)
""")

    code(r"""
# Tabla 1: Resumen de las 3 horas pico reales medidas en San Borja (jueves 18/12/2025)
horas_pico = [
    ("Mañana (07:00 a 08:00)",      ["07:00", "07:15", "07:30", "07:45"]),
    ("Mediodía (12:00 a 13:00)",    ["12:00", "12:15", "12:30", "12:45"]),
    ("Tarde y noche (18:15 a 19:15)", ["18:15", "18:30", "18:45", "19:00"]),
]

filas_t1 = []
for etiqueta, hrs in horas_pico:
    aux = df_aforo[(df_aforo["movimiento"] == "MOV1_AUXILIAR_JP_EO") & (df_aforo["hora_inicio"].isin(hrs))]
    tun = df_aforo[(df_aforo["movimiento"] == "MOV2_TUNEL_JP_EO") & (df_aforo["hora_inicio"].isin(hrs))]
    tot_aux = int(aux["total_15min"].sum())
    filas_t1.append({
        "Hora Pico Real": etiqueta,
        "Auxiliar JP (veh/h)": tot_aux,
        "Carga Auxiliar (UCP/h)": round(float(aux["ucp_15min"].sum()), 1),
        "Ingreso Túnel (veh/h)": int(tun["total_15min"].sum()),
        "Autos (%)": round(aux["AU"].sum() / tot_aux * 100, 1),
        "Motos (%)": round(aux["MTL"].sum() / tot_aux * 100, 1),
        "Buses Corredor (%)": round(aux["OM"].sum() / tot_aux * 100, 1),
        "Camiones (%)": round(aux["CA"].sum() / tot_aux * 100, 1),
    })

df_t1 = pd.DataFrame(filas_t1)
print("Tabla 1. Volúmenes y composición vehicular real en las horas pico de Av. Javier Prado (San Borja)")
df_t1
""")

    code(r"""
# Figura 1: Comparación de volúmenes horarios y composición vehicular en las 3 horas pico reales
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3))
etiquetas = ["Mañana\n(07:00 a 08:00)", "Mediodía\n(12:00 a 13:00)", "Tarde y noche\n(18:15 a 19:15)"]
x = np.arange(3)
w = 0.26

# Panel izquierdo: Vehículos/h vs Carga UCP/h vs Túnel
b1 = axes[0].bar(x - w, df_t1["Auxiliar JP (veh/h)"], width=w, label="Auxiliar JP (veh/h)", color="#4e79a7")
b2 = axes[0].bar(x,     df_t1["Carga Auxiliar (UCP/h)"], width=w, label="Carga Auxiliar (UCP/h)", color="#e15759")
b3 = axes[0].bar(x + w, df_t1["Ingreso Túnel (veh/h)"], width=w, label="Ingreso Túnel (veh/h)", color="#59a14f")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 25, f"{h:.0f}", ha="center", fontsize=8, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(etiquetas)
axes[0].set_ylim(0, 2000)
axes[0].set_ylabel("Unidades por hora")
axes[0].set_title("A. Demanda medida en hora pico", fontweight="bold")
axes[0].legend(fontsize=8.5, frameon=True)

# Panel derecho: Composición vehicular en pista auxiliar
bottom = np.zeros(3)
for col, nombre, color in [
    ("Autos (%)", "Autos y camionetas", "#4e79a7"),
    ("Motos (%)", "Motocicletas", "#f28e2b"),
    ("Buses Corredor (%)", "Buses Corredor Rojo", "#e15759"),
    ("Camiones (%)", "Camiones carga local", "#76b7b2"),
]:
    vals = df_t1[col].values
    axes[1].bar(etiquetas, vals, bottom=bottom, label=nombre, color=color, width=0.52)
    for i, v in enumerate(vals):
        if v >= 3.0:
            axes[1].text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center",
                         color="white", fontweight="bold", fontsize=8.5)
    bottom += vals

axes[1].set_ylim(0, 105)
axes[1].set_ylabel("Participación vehicular (%)")
axes[1].set_title("B. Composición vehicular en Auxiliar Javier Prado", fontweight="bold")
axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, frameon=True)

fig.suptitle("Figura 1. Resumen de los datos reales de campo en San Borja (jueves 18/12/2025)",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Qué nos dicen estos datos reales (Tabla 1 y Figura 1):**
- La **carga en UCP** siempre supera al conteo simple de vehículos debido al peso de los buses del Corredor Rojo y los camiones.
- La mezcla vehicular cambia claramente a lo largo del día: en la **mañana** ocurre la mayor carga (`1,683.5 UCP/h`), al **mediodía** las **motos llegan casi al 25%** de la pista auxiliar y en la **tarde y noche** los camiones prácticamente desaparecen (`0.9%`).
- No circulan combis ni microbuses (`0%`) por la pista auxiliar, y el túnel es usado casi exclusivamente por autos particulares (`99.7%`).

#### ¿Por qué imputar los dos tramos faltantes para trabajar un día continuo (`06:30 a 20:00`)?
Una pregunta válida es si convendría quedarnos únicamente con los tres bloques sueltos de 3 horas que trae el documento original. Decidimos **reconstruir la jornada continua de `13.5 horas` (`06:30 a 20:00`, 54 bloques de 15 minutos)** imputando los dos valles no medidos (`09:30 a 12:00` y `15:00 a 17:00`) mediante **interpolación PCHIP** (*Piecewise Cubic Hermite Interpolating Polynomial*) por cuatro razones prácticas y metodológicas:
1. **No perder las transiciones reales del tráfico:** Si simulamos tres bloques cortos por separado, cada bloque arranca "en frío" (con las calles vacías) y se cortan justo las horas donde el tráfico baja de la punta mañana al valle o sube de la tarde hacia la punta noche. Es precisamente en esas rampas de cambio entre bloques de 15 minutos donde un semáforo reactivo se queda atrasado y el modelo predictivo demuestra su valor.
2. **Preservar el 100% de los datos oficiales sin distorsiones:** La interpolación PCHIP es un método estándar de series temporales que garantiza curvas suaves, monótonas y sin valores negativos ni rebotes artificiales. Los **72 conteos oficiales** permanecen exactamente intactos (`fuente_dato = "aforo_oficial"`), y solo los **36 bloques intermedios** se completan y quedan claramente etiquetados (`fuente_dato = "imputado_pchip"`).
3. **Ordenar los experimentos y evitar escenarios fragmentados:** Unificar la jornada elimina la división artificial entre "mañana", "mediodía" y "tarde/noche" como escenarios aislados. Así cada tipo de día se simula como un bloque completo comparable y, cuando queremos contrastar una tarde fluida frente a una tarde congestionada, simplemente evaluamos ese subconjunto horario dentro del mismo día.
4. **Simular eventos atípicos realistas y proyectar a un año sin cortes:** Con una jornada continua de 13.5 horas podemos insertar incidentes realistas de 4 a 6 horas (con su inicio, pico y recuperación gradual) y extrapolar los ahorros diarios de espera y $\text{CO}_2$ a un año completo de manera directa.
""")

    code(r"""
# Generación del CSV continuo de día completo (06:30 a 20:00, 54 bloques de 15 min por movimiento)
csv_continuo = DATA_DIR / "aforo_dia_continuo_15min.csv"
df_dia_continuo = exportar_dia_continuo_csv(csv_continuo)

m1_cont = df_dia_continuo[df_dia_continuo["movimiento"] == "MOV1_AUXILIAR_JP_EO"].sort_values("minuto_dia")
m2_cont = df_dia_continuo[df_dia_continuo["movimiento"] == "MOV2_TUNEL_JP_EO"].sort_values("minuto_dia")

print(f"CSV continuo generado y verificado: {csv_continuo.relative_to(RAIZ)}")
print(f"Total filas: {len(df_dia_continuo)} ({len(m1_cont)} bloques continuos x 2 movimientos) | "
      f"Oficiales: {(df_dia_continuo['fuente_dato']=='aforo_oficial').sum()} | "
      f"Imputados PCHIP: {(df_dia_continuo['fuente_dato']=='imputado_pchip').sum()}")

# Figura 1B: Curva diurna continua (06:30 a 20:00) distinguiendo tramos oficiales vs. imputados PCHIP
fig, ax = plt.subplots(figsize=(13.2, 4.2))
x_idx = np.arange(len(m1_cont))
horas_lbl = m1_cont["hora_inicio"].tolist()

# Sombreado suave de los dos valles imputados (09:30-12:00 y 15:00-17:00)
ax.axvspan(11.5, 21.5, color="#f28e2b", alpha=0.12, label="Valles imputados con PCHIP (09:30-12:00 y 15:00-17:00)")
ax.axvspan(33.5, 41.5, color="#f28e2b", alpha=0.12)

ax.plot(x_idx, m1_cont["ucp_15min"].values, color="#e15759", lw=2.2, label="Auxiliar Javier Prado (UCP / 15 min)")
ax.plot(x_idx, m1_cont["total_15min"].values, color="#4e79a7", lw=1.8, ls="--", label="Auxiliar Javier Prado (veh / 15 min)")
ax.plot(x_idx, m2_cont["total_15min"].values, color="#59a14f", lw=1.8, label="Ingreso Túnel Vía Expresa (veh / 15 min)")

# Marcar con puntos sólidos los registros 100% medidos en campo
mask_of = (m1_cont["fuente_dato"] == "aforo_oficial").values
ax.scatter(x_idx[mask_of], m1_cont["ucp_15min"].values[mask_of], color="#e15759", s=22, zorder=4)
ax.scatter(x_idx[mask_of], m2_cont["total_15min"].values[mask_of], color="#59a14f", s=18, zorder=4)

ticks = list(range(0, len(horas_lbl), 4))
ax.set_xticks(ticks)
ax.set_xticklabels([horas_lbl[i] for i in ticks])
ax.set_xlabel("Hora del día (bloques continuos de 15 minutos)")
ax.set_ylabel("Unidades por bloque de 15 min")
ax.set_title("Figura 2. Reconstrucción de la jornada continua (06:30 a 20:00) conservando al 100% los aforos oficiales",
             fontweight="bold")
ax.legend(loc="upper right", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()
""")

    # =========================================================================
    # SECCIÓN 5.2: CONSTRUCCIÓN Y VERIFICACIÓN DE LA SIMULACIÓN BASE EN SUMO
    # =========================================================================
    md(r"""
### 5.2. Construcción de la Simulación Base en SUMO

Con los datos continuos de jornada completa (`06:30 a 20:00`) listos, replicamos la intersección **Av. Javier Prado Este con Av. Aviación** en el simulador **SUMO** ([`src/simulador_sumo.py`](../src/simulador_sumo.py)), cuidando los detalles físicos que realmente gobiernan el comportamiento del cruce:

1. **Geometría fiel del cruce:** Dos intersecciones semaforizadas conectadas por el puente sobre Javier Prado (`120 m`). La pista auxiliar de Javier Prado tiene **2 carriles por sentido** (tal como indica el estudio municipal), y las rampas hacia el túnel de la Vía Expresa están restringidas **solo para autos y camionetas**.
2. **Transporte público y paraderos reales:** Incluimos los buses del Corredor Rojo con paradas en **La Rambla** y **Teatro Nacional**, y los buses de Av. Aviación con paradas en **Estación La Cultura** y **Paradero Tambo**, porque esas detenciones frenan el carril derecho exactamente como sucede en la calle.
3. **Semáforo base (situación actual):** Ambos cruces operan sincronizados con **tiempos fijos** (`42 s` de luz verde por avenida y `3 s` de amarillo, ciclo total de `90 s`). Este es nuestro punto de referencia para medir después cuánto aporta primero la regla adaptativa y luego el *Machine Learning*.
4. **Jornada continua de 13.5 horas con llegadas aleatorias (Proceso de Poisson):** Alimentamos SUMO con los 54 bloques continuos de 15 minutos del archivo `aforo_dia_continuo_15min.csv`, convirtiendo cada conteo en llegadas aleatorias (proceso de Poisson) y variando suavemente la proporción entre sentidos a lo largo del día. Así cada semilla representa un día completo realista con ráfagas distintas, sin cortes artificiales entre mañana, mediodía y noche.
5. **Sensores virtuales cada 15 minutos:** En consistencia con la premisa del proyecto, extraemos mediciones agregadas cada **15 minutos (`900 s`)** en los cuatro accesos principales: conteo por tipo de vehículo, **carga ponderada (UCP)**, **velocidad promedio (km/h)**, **ocupación de la pista (%)**, **autos detenidos en cola** y estado del puente central, además de las **emisiones de $\text{CO}_2$** y el **tiempo de espera** individual de cada vehículo.
""")

    code(r"""
# Compilación de la red SUMO y carga/ejecución del día continuo base (13.5 h, 06:30 a 20:00, semilla 42)
net_path = compilar_red_sumo(SUMO_DIR)

RECORRER_SUMO = False  # Cambiar a True si se desea ejecutar nuevamente SUMO desde cero
csv_sim_base = DATA_DIR / "simulacion_base_jueves_15min.csv"
trip_base_path = SUMO_DIR / "salidas" / "tripinfo_base_jueves_dia_completo_s42.xml"

if RECORRER_SUMO or not csv_sim_base.exists() or not trip_base_path.exists():
    df_sim_base, df_viajes_base = ejecutar_simulacion_y_extraer(
        dir_sumo=SUMO_DIR,
        df_aforo=df_dia_continuo,
        periodo="dia_completo",
        dia_semana="Base_Jueves",
        semilla=42,
        ventana_s=900,
        usar_gui=False,
        modo_rapido_paralelo=True,
    )
    df_sim_base.to_csv(csv_sim_base, index=False, encoding="utf-8")
else:
    df_sim_base = pd.read_csv(csv_sim_base)
    root = ET.parse(trip_base_path).getroot()
    viajes_lista = []
    for t in root.findall("tripinfo"):
        em = t.find("emissions")
        viajes_lista.append({
            "id": t.attrib["id"],
            "vType": t.attrib["vType"],
            "depart": float(t.attrib["depart"]),
            "duration": float(t.attrib["duration"]),
            "waitingTime": float(t.attrib["waitingTime"]),
            "timeLoss": float(t.attrib["timeLoss"]),
            "CO2_mg": float(em.attrib.get("CO2_abs", 0.0)) if em is not None else 0.0,
            "fuel_mg": float(em.attrib.get("fuel_abs", 0.0)) if em is not None else 0.0,
        })
    df_viajes_base = pd.DataFrame(viajes_lista)

# Etiquetar franja horaria de salida para análisis por sub-periodos dentro del día continuo
df_viajes_base["periodo"] = pd.cut(
    df_viajes_base["depart"],
    bins=[-1, 10800, 19800, 30600, 37800, 100000],
    labels=["manana", "valle_manana", "mediodia", "valle_tarde", "tarde_noche"],
).astype(str)

# Nombres claros en español para presentar los 4 accesos principales
NOMBRES_ACCESO = {
    "JP_BAJA_EO": "Javier Prado (E→O, Teatro)",
    "JP_SUBE_OE": "Javier Prado (O→E, Rambla)",
    "AVI_IZQ_OE": "Av. Aviación (O→E, Cultura)",
    "AVI_DER_EO": "Av. Aviación (E→O, Tambo)",
}
orden_accesos = list(NOMBRES_ACCESO.values())

df_sim_4acc = df_sim_base[df_sim_base["acceso"].isin(NOMBRES_ACCESO)].copy()
df_sim_4acc["Acceso"] = df_sim_4acc["acceso"].map(NOMBRES_ACCESO)

print(f"Simulación base lista: {len(df_viajes_base):,} vehículos en 13.5 horas continuas (06:30 a 20:00, Semáforo Tiempo Fijo)")
print(f"Espera media global: {df_viajes_base['waitingTime'].mean():.2f} s | "
      f"Demora media: {df_viajes_base['timeLoss'].mean():.2f} s | "
      f"Emisiones totales: {df_viajes_base['CO2_mg'].sum() / 1e6:.1f} kg de CO2")
print(f"Archivo de mediciones cada 15 min: {csv_sim_base.relative_to(RAIZ)} ({len(df_sim_base)} registros)")
""")

    code(r"""
# Tabla 2: Resumen consolidado de los 4 accesos en la jornada continua (06:30 a 20:00, cortes cada 15 min)
tabla2 = (
    df_sim_4acc.groupby("Acceso")
    .agg(
        veh_15m=("n_total", "mean"),
        ucp_med=("carga_ucp", "mean"),
        ucp_max=("carga_ucp", "max"),
        vel_med=("vel_media_kmh", "mean"),
        vel_min=("vel_media_kmh", "min"),
        ocup_med=("ocupacion_pct", "mean"),
        cola_med=("cola_detenidos_med", "mean"),
    )
    .reindex(orden_accesos)
    .round(1)
    .rename(columns={
        "veh_15m": "Vehículos / 15 min",
        "ucp_med": "Carga media (UCP/15m)",
        "ucp_max": "Carga pico (UCP/15m)",
        "vel_med": "Velocidad media (km/h)",
        "vel_min": "Velocidad mín. (km/h)",
        "ocup_med": "Ocupación pista (%)",
        "cola_med": "Autos en cola (prom.)",
    })
)
print("Tabla 2. Comportamiento de los 4 accesos en el día continuo base (13.5 h, Semáforo Tiempo Fijo)")
tabla2
""")

    code(r"""
# Figura 3: Evolución continua de Carga UCP y Velocidad cada 15 min a lo largo del día (06:30 a 20:00)
piv_ucp = df_sim_4acc.pivot_table(index="hora_reloj", columns="Acceso", values="carga_ucp", aggfunc="mean")[orden_accesos]
piv_vel = df_sim_4acc.pivot_table(index="hora_reloj", columns="Acceso", values="vel_media_kmh", aggfunc="mean")[orden_accesos]

fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.5), sharex=True)
colores_acc = {
    "Javier Prado (E→O, Teatro)":  "#e15759",
    "Javier Prado (O→E, Rambla)":  "#4e79a7",
    "Av. Aviación (O→E, Cultura)": "#59a14f",
    "Av. Aviación (E→O, Tambo)":   "#f28e2b",
}
x_idx = np.arange(len(piv_ucp))
horas_x = piv_ucp.index.tolist()
ticks = list(range(0, len(horas_x), 6))

for acc in orden_accesos:
    axes[0].plot(x_idx, piv_ucp[acc].values, lw=2.0, label=acc, color=colores_acc[acc])
    axes[1].plot(x_idx, piv_vel[acc].values, lw=2.0, label=acc, color=colores_acc[acc])

axes[0].set_ylabel("Carga vehicular (UCP cada 15 min)")
axes[0].set_title("A. Evolución de la carga UCP por acceso", fontweight="bold")
axes[0].legend(fontsize=8.2, frameon=True, loc="upper right")

axes[1].axhline(20.0, color="#666666", ls=":", lw=1.2, label="Umbral congestión (20 km/h)")
axes[1].set_ylabel("Velocidad promedio (km/h)")
axes[1].set_ylim(8, 38)
axes[1].set_title("B. Caída de velocidad bajo Semáforo Tiempo Fijo", fontweight="bold")
axes[1].legend(fontsize=8.2, frameon=True, loc="lower right")

for ax in axes:
    ax.set_xticks(ticks)
    ax.set_xticklabels([horas_x[i] for i in ticks])
    ax.set_xlabel("Hora del día (bloques de 15 min)")

fig.suptitle("Figura 3. Desbalance horario entre accesos en la simulación base continua (Jueves, Tiempo Fijo)",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Qué confirma la simulación base continua (Tabla 2 y Figura 3):**
- **Fuerte desbalance en la punta mañana (`07:00 a 08:30`):** la presión se concentra en **Javier Prado (E→O)** (`410.3 UCP/15 min`, velocidad cayendo a `14.6 km/h` con `9.9` vehículos en cola) y **Av. Aviación (E→O)** (`511.0 UCP/15 min`, `15.1 km/h` y `15.7` vehículos en cola), mientras los sentidos opuestos circulan con fluidez cerca de `29 km/h`.
- **Valle real a media mañana (`09:30 a 12:00`):** la demanda baja en los cuatro accesos y todas las velocidades se recuperan por encima de `25 km/h`, momento en el que un ciclo fijo largo de `90 s` hace esperar de más frente a pistas despejadas.
- **Inversión de sentidos en la tarde y noche (`17:30 a 19:30`):** el protagonismo cambia hacia **Javier Prado (O→E, lado La Rambla)** (`414.9 UCP/15 min`, `11.0` vehículos en cola) y **Av. Aviación (O→E, Cultura)** (`368.1 UCP/15 min`), confirmando de forma visual por qué un semáforo con tiempos rígidos queda desfasado durante casi toda la jornada.

---

### 5.3. Preparación de Datos y Modelos de Machine Learning

#### 5.3.1. ¿Qué predice exactamente nuestro modelo? (Variable objetivo y Persistencia)

Antes de probar algoritmos, conviene dejar bien clara cuál es la tarea de predicción que le estamos pidiendo al modelo:
- **Variable objetivo (*target* $y$):** Predecir la **carga vehicular en UCP que llegará a cada acceso en el siguiente bloque de 15 minutos ($t + 15\text{ min}$)**, usando solo la información que los sensores ya registraron hasta el cierre del bloque actual ($t$). Como la data oficial viene en cortes cada 15 minutos, trabajar con ese mismo horizonte nos permite adelantarle al semáforo cómo viene el próximo cuarto de hora antes de que se forme el cuello de botella.
- **Punto de referencia simple (*Persistencia*):** Para saber si el *Machine Learning* realmente suma valor y no es un adorno, comparamos todos los modelos contra la regla más básica posible: **asumir que el tráfico no va a cambiar** y que en los próximos 15 minutos llegará exactamente la misma carga UCP que en los últimos 15 ($\hat{y}_{t+15\text{ min}} = y_t$). Si un modelo no le gana a esa regla ingenua, no tiene sentido usarlo.

#### 5.3.2. Escenarios simulados: días cotidianos e imprevistos reales de San Borja

El estudio oficial de San Borja nos da el comportamiento real de un **jueves hábil**, que usamos como nuestro **Escenario Base**. El problema es que un semáforo en la calle no vive todos los días el mismo jueves idéntico: hay fines de semana tranquilos, viernes de quincena donde todo se traba y días atípicos en los que pasa algún imprevisto en el cruce.

Para entrenar y probar los modelos sin inventar aforos ficticios de los 7 días de la semana, generamos en SUMO **24 jornadas continuas completas** (de `06:30 a 20:00`, `13.5 horas` cada una, sumando **`324 horas` simuladas** con distintas semillas aleatorias de Poisson), divididas en dos bloques bien separados:

1. **Los 3 escenarios cotidianos (usados en Entrenamiento y Prueba Estándar):**
   - **Día Hábil Base (`Base_Jueves`):** Es tal cual la jornada reconstruida del jueves oficial (`1.00×` en todos los accesos, tipos de vehículos y tiempos en paradero). Representa un día laboral normal en el cruce.
   - **Demanda Baja (`Demanda_Baja`):** Simula un día tranquilo, como un domingo o feriado. En Lima esos días bajan bastante los autos particulares y las motos (`auto = 0.60×`, `moto = 0.60×`) y casi no circulan camiones de carga (`camion = 0.30×`), mientras el transporte público sigue pasando aunque con menos frecuencia (`bus = 0.75×`) y sube/baja pasajeros mucho más rápido (`dur_paradero_mult = 0.65×`, o sea `-35%` de tiempo detenido en paradero).
   - **Demanda Alta (`Demanda_Alta`):** Simula un día pesado, como un viernes de fin de mes o quincena. Aquí recargamos el flujo en los cuatro accesos (`jp_baja = 1.16×`, `jp_sube = 1.18×`, `avi_izq = 1.12×`, `avi_der = 1.12×`), aumentamos ligeramente los buses (`bus = 1.05×`, `camion = 0.95×`) y hacemos que los paraderos demoren más por la mayor cantidad de pasajeros (`dur_paradero_mult = 1.25×`, `+25%`).

2. **Los 3 escenarios de Estrés atípicos (NUNCA vistos en entrenamiento, solo para poner a prueba al modelo ante imprevistos):**
   En los tres casos el día arranca exactamente igual a un jueves normal (`1.00×`), y en una franja concreta de `4 a 6 horas` se activa un problema real de la zona:
   - **Desvío por incidente en el Túnel de Javier Prado (`Estres_Tunel`):** Cualquiera que pase por Javier Prado sabe que, si un carro se malogra o choca dentro del túnel, desvían todo ese tráfico hacia la vía auxiliar de arriba. En SUMO activamos este desvío durante **4 horas de la mañana (`07:30 a 11:30`, bloques `4` al `19`)**, redirigiendo el **`85%` de los autos del túnel (Movimiento 2)** hacia la vía auxiliar `JP E→O`, mientras Av. Aviación sigue normal. Esto prueba si el modelo capta una subida brusca que no corresponde a la hora habitual del reloj.
   - **Sobrecarga de buses en Estación La Cultura y Corredor Rojo (`Estres_Buses`):** En tardes de alta demanda de transferencia con el Metro (Estación La Cultura), los buses se acumulan en los paraderos y bloquean el carril derecho. En SUMO activamos esta contingencia durante **6 horas (`14:00 a 20:00`, bloques `30` al `53`)**, subiendo en **`+45%`** la llegada de buses (`bus = 1.45×`) y alargando **`+75%`** el tiempo que se quedan detenidos en los paraderos (`dur_paradero_mult = 1.75×`, pasando de ~`24 s` a ~`42 s`), sin tocar el número de autos ni motos. Es la prueba directa de por qué ponderamos en UCP ($\alpha_{\text{bus}} = 3.0$).
   - **Evento masivo en la zona cultural / comercial (`Estres_Evento_SanBorja`):** A pocos metros del cruce están el Gran Teatro Nacional, la Biblioteca Nacional y el C.C. La Rambla. Cuando hay concierto, feria o campaña comercial fuerte por la tarde y noche, entra una ola grande de autos y taxis por Av. Aviación y hacia La Rambla. En SUMO lo modelamos durante **5 horas (`15:00 a 20:00`, bloques `34` al `53`)**, subiendo **`+40%`** ambos sentidos de Av. Aviación (`avi_izq = 1.40×`, `avi_der = 1.40×`), **`+35%`** Javier Prado sentido La Rambla (`jp_sube = 1.35×`) y **`+25%`** el tiempo en paraderos (`dur_paradero_mult = 1.25×`).

#### 5.3.3. Variables predictoras y muestra real del dataset (CRISP-DM)

La fase de preparación de datos ([`src/modelos_ml.py`](../src/modelos_ml.py)) auditó las `5,184` observaciones de bloques de 15 minutos en los 4 accesos controlados por semáforo (`24 jornadas × 54 bloques × 4 accesos`) y verificó **0 valores nulos**, **0 duplicados** y **0 valores negativos**. Al construir el historial reciente (2 bloques previos) y la variable objetivo del bloque siguiente (`t + 15 min`), quedaron **`4,896` registros supervisados** listos para entrenar y evaluar:

- **Variables predictoras ($X$, disponibles al cerrar el bloque $t$):** Carga UCP actual y de los 2 bloques anteriores (`hace 15 min` y `hace 30 min`), variación inmediata (`delta_ucp`), promedio móvil de los últimos 45 min (`ucp_media_45m`), velocidad promedio, porcentaje de ocupación de pista, autos detenidos en cola, espera acumulada, cantidad de vehículos, buses y motos, proporción de pesados, ocupación del puente central, carga UCP entrando en el tramo previo antes del cruce (aguas arriba) por Javier Prado, hora del día codificada en seno y coseno (`hora_sin`, `hora_cos`) y el identificador del acceso.
- **Partición estricta por semillas completas (sin fuga de datos):** Ningún modelo recibe el nombre del escenario, ya que en la calle real el controlador solo lee sensores. Separamos los datos por jornadas independientes: semillas `1 a 4` para **Entrenamiento** (`12 jornadas`, `2,448` filas, con validación cruzada `GroupKFold` agrupada por semilla), semillas `101 y 102` para **Prueba Estándar** (`6 jornadas`, `1,224` filas) y semillas `201 y 202` para **Prueba de Estrés** (`6 jornadas`, `1,224` filas).
""")

    code(r"""
# Muestra real (head) del dataset supervisado: variables predictoras clave (X) y objetivo (y = t + 15 min)
from modelos_ml import generar_dataset_escenarios, preparar_features_ml, entrenar_y_comparar_modelos

REENTRENAR_ML = False
csv_ds_ml = RAIZ / "data" / "dataset_ml_escenarios_15min.csv"
csv_res_ml = RAIZ / "data" / "resultados_modelos_ml.csv"
csv_imp_ml = RAIZ / "data" / "importancia_variables_ml.csv"
csv_pred_ml = RAIZ / "data" / "predicciones_test_ml.csv"

df_ds_ml = pd.read_csv(csv_ds_ml) if csv_ds_ml.exists() else generar_dataset_escenarios(DIR_SUMO, csv_ds_ml)
df_sup_muestra, _ = preparar_features_ml(df_ds_ml)

muestra_head = (
    df_sup_muestra[df_sup_muestra["split"] == "Train"]
    .head(5)[[
        "hora_reloj", "acceso", "carga_ucp_lag1", "carga_ucp", "ucp_media_45m",
        "cola_detenidos_med", "vel_media_kmh", "upstream_jp_ucp", "carga_ucp_t1"
    ]]
    .copy()
)
muestra_head["acceso"] = muestra_head["acceso"].map(NOMBRES_ACCESO)
muestra_head = muestra_head.round(1).rename(columns={
    "hora_reloj": "Hora (t)",
    "acceso": "Acceso",
    "carga_ucp_lag1": "UCP hace 15 min (X)",
    "carga_ucp": "UCP actual t (X)",
    "ucp_media_45m": "Prom. 45 min (X)",
    "cola_detenidos_med": "Autos en cola (X)",
    "vel_media_kmh": "Velocidad km/h (X)",
    "upstream_jp_ucp": "UCP tramo previo (X)",
    "carga_ucp_t1": "Target: UCP t+15 min (y)",
})
print("Tabla 3. Muestra (primeras 5 filas) del dataset supervisado de 15 minutos para entrenamiento ML")
muestra_head
""")

    code(r"""
# Carga de resultados del entrenamiento ML (6 modelos vs. Persistencia en bloques de 15 min)
if REENTRENAR_ML or not csv_res_ml.exists():
    df_res_ml, df_imp_ml, df_pred_ml, _ = entrenar_y_comparar_modelos(df_ds_ml, RAIZ / "data", RAIZ / "models")
else:
    df_res_ml = pd.read_csv(csv_res_ml)
    df_imp_ml = pd.read_csv(csv_imp_ml)
    df_pred_ml = pd.read_csv(csv_pred_ml)

# Tabla 4: Comparativa de los 6 modelos ML vs. Línea Base ingenua (Persistencia)
tabla4 = df_res_ml[[
    "Modelo", "MAE_Test", "RMSE_Test", "R2_Test", "MAPE_Test_pct",
    "MAE_Estres", "R2_Estres", "MAE_Tunel", "MAE_Buses", "MAE_Evento"
]].rename(columns={
    "MAE_Test": "MAE Estándar (UCP)",
    "RMSE_Test": "RMSE Estándar",
    "R2_Test": "R² Estándar",
    "MAPE_Test_pct": "MAPE (%)",
    "MAE_Estres": "MAE Estrés Global",
    "R2_Estres": "R² Estrés",
    "MAE_Tunel": "MAE Túnel",
    "MAE_Buses": "MAE Buses",
    "MAE_Evento": "MAE Evento",
})

print("Tabla 4. Comparativa de modelos predictivos de carga UCP a 15 minutos (semillas y escenarios nunca vistos)")
tabla4
""")

    code(r"""
# Figura 4: Comparación de error (MAE) en Prueba Estándar vs. Estrés y variables más influyentes
NOMBRES_VAR = {
    "carga_ucp": "Carga UCP actual (bloque t)",
    "ucp_media_45m": "Promedio móvil UCP (últimos 45 min)",
    "upstream_jp_ucp": "Carga UCP en tramo previo (JP)",
    "cola_detenidos_med": "Autos detenidos en cola",
    "carga_ucp_lag2": "Carga UCP (hace 30 min)",
    "carga_ucp_lag1": "Carga UCP (hace 15 min)",
    "hora_sin": "Hora del día (ciclo seno)",
    "hora_cos": "Hora del día (ciclo coseno)",
    "ocupacion_pct": "Ocupación de pista (%)",
    "vel_media_kmh": "Velocidad promedio (km/h)",
    "n_total": "Total vehículos en el bloque",
}

fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.7))

# Panel izquierdo: MAE Prueba Estándar vs. Prueba de Estrés
df_plot = df_res_ml.iloc[::-1].reset_index(drop=True)
y_pos = np.arange(len(df_plot))
h = 0.36

b1 = axes[0].barh(y_pos + h / 2, df_plot["MAE_Test"], height=h, label="Prueba Estándar (3 días cotidianos)", color="#4e79a7")
b2 = axes[0].barh(y_pos - h / 2, df_plot["MAE_Estres"], height=h, label="Prueba de Estrés (3 atípicos nunca vistos)", color="#f28e2b")

for bar in list(b1) + list(b2):
    axes[0].text(bar.get_width() + 0.35, bar.get_y() + bar.get_height() / 2,
                 f"{bar.get_width():.1f}", va="center", fontsize=8, fontweight="bold")

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(df_plot["Modelo"], fontsize=8.6)
axes[0].set_xlabel("Error promedio absoluto, MAE (UCP/15 min, menor es mejor)")
axes[0].set_xlim(0, df_plot[["MAE_Test", "MAE_Estres"]].values.max() * 1.16)
axes[0].set_title("A. Precisión de los 6 modelos vs. Persistencia", fontweight="bold")
axes[0].legend(fontsize=8, loc="lower right", frameon=True)

# Panel derecho: Top 6 variables más influyentes (Importancia por Permutación del modelo ganador)
top6 = df_imp_ml.head(6).iloc[::-1].copy()
top6["Etiqueta"] = top6["variable"].map(lambda v: NOMBRES_VAR.get(v, v))
bars_imp = axes[1].barh(top6["Etiqueta"], top6["importancia_mae"], color="#59a14f", height=0.58)
for bar in bars_imp:
    axes[1].text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                 f"+{bar.get_width():.1f} UCP", va="center", fontsize=8.2, fontweight="bold")

axes[1].set_xlabel("Aumento del error MAE si se altera la variable (UCP)")
axes[1].set_xlim(0, top6["importancia_mae"].max() * 1.24)
axes[1].set_title("B. Señales más usadas por el ganador (HistGradientBoosting)", fontweight="bold")

fig.suptitle("Figura 4. Evaluación comparativa de los 6 modelos de Machine Learning e importancia de sensores",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    code(r"""
# Figura 5: Capacidad predictiva del modelo ganador (HistGradientBoosting) en tráfico cotidiano y desvío del túnel
df_p_std = df_pred_ml[df_pred_ml["split"] == "Test_Estandar"]
df_p_tun = df_pred_ml[
    (df_pred_ml["escenario"] == "Estres_Tunel")
    & (df_pred_ml["semilla"] == 201)
    & (df_pred_ml["acceso"] == "JP_BAJA_EO")
].sort_values("inicio_s").reset_index(drop=True)

ganador_row = df_res_ml[df_res_ml["Modelo"] != "Línea Base (Persistencia t+1 = t)"].iloc[0]
nombre_gan = ganador_row["Modelo"]

fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.3))

# Panel izquierdo: Dispersión Real vs. Predicción en Prueba Estándar
axes[0].scatter(df_p_std["carga_ucp_t1"], df_p_std["pred_ganador"], alpha=0.32, s=16, color="#4e79a7", edgecolors="none")
lim_max = max(df_p_std["carga_ucp_t1"].max(), df_p_std["pred_ganador"].max()) * 1.05
axes[0].plot([0, lim_max], [0, lim_max], "--", color="#e15759", lw=1.6, label="Predicción perfecta (y = x)")
axes[0].text(lim_max * 0.04, lim_max * 0.80,
             f"{nombre_gan}\nR² = {ganador_row['R2_Test']:.3f}\nMAE = {ganador_row['MAE_Test']:.2f} UCP\nMAPE = {ganador_row['MAPE_Test_pct']:.2f}%",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9, edgecolor="#cccccc"), fontsize=8.4)
axes[0].set_xlabel("Carga UCP real en los próximos 15 min")
axes[0].set_ylabel("Carga UCP predicha por HistGradientBoosting")
axes[0].set_title(f"A. Ajuste en Prueba Estándar ({len(df_p_std):,} bloques de 15 min)", fontweight="bold")
axes[0].legend(fontsize=8.2, loc="lower right", frameon=True)

# Panel derecho: Seguimiento durante la jornada completa con Desvío del Túnel (07:30 a 11:30)
# En fila t se predice t+15 min, por lo que el desvío 07:30-11:30 corresponde a hora_reloj 07:15 hasta 11:00
idx_t = np.arange(len(df_p_tun))
ini_span = df_p_tun.index[df_p_tun["hora_reloj"] == "07:15"][0]
fin_span = df_p_tun.index[df_p_tun["hora_reloj"] == "11:00"][0]
axes[1].axvspan(ini_span - 0.5, fin_span + 0.5, color="#ffebcc", alpha=0.75, label="Desvío activo del túnel (07:30 a 11:30)")
axes[1].plot(idx_t, df_p_tun["carga_ucp_t1"].values, "-o", color="#222222", lw=1.7, ms=3.2, label="Carga UCP real (t + 15 min)")
axes[1].plot(idx_t, df_p_tun["pred_ganador"].values, "--s", color="#e15759", lw=1.7, ms=3.0, label="Predicción HistGradientBoosting (nunca visto)")
paso_etq = max(1, len(df_p_tun) // 8)
axes[1].set_xticks(idx_t[::paso_etq])
axes[1].set_xticklabels(df_p_tun["hora_reloj"].values[::paso_etq], fontsize=8.5)
axes[1].set_xlabel("Hora del día en Javier Prado E→O (jornada atípica nunca vista)")
axes[1].set_ylabel("Carga (UCP cada 15 min)")
axes[1].set_title("B. Reacción del modelo ante un desvío de 4 h en el túnel", fontweight="bold")
axes[1].legend(fontsize=7.7, loc="upper right", frameon=True)

fig.suptitle("Figura 5. Precisión del modelo ganador (HistGradientBoosting) en días cotidianos y ante un desvío inesperado",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Principales hallazgos del modelado predictivo (Tablas 3 y 4, Figuras 4 y 5):**
1. **En días cotidianos todos los modelos le ganan a la Persistencia:** Asumir que el tráfico no cambia en los próximos 15 minutos deja un error promedio de `24.83 UCP` (`R² = 0.8906`, `MAPE = 8.72%`). Los seis modelos de *Machine Learning* reducen claramente ese error en jornadas nunca vistas.
2. **Ganador absoluto: `HistGradientBoosting` (familia LightGBM):** Lidera tanto la Prueba Estándar (**`MAE = 18.79 UCP`**, **`RMSE = 24.24`**, **`R² = 0.9366`**, **`MAPE = 6.54%`**, recortando **`24.3%`** el error frente a la persistencia) como la Prueba de Estrés global (**`MAE = 23.39 UCP`**, **`R² = 0.8433`**, **`11.9%`** menos error que la persistencia). Además, obtiene el menor error individual en el **Desvío del Túnel** (`22.13 UCP`) y en la **Sobrecarga de Buses** (`22.30 UCP`).
3. **Qué reveló la Prueba de Estrés (y por qué valió la pena hacerla):** Al enfrentar los tres imprevistos nunca vistos en entrenamiento, solo los dos ensambles de árboles (**`HistGradientBoosting`** con `23.39 UCP` y **`Random Forest`** con `23.89 UCP`, que incluso marca el mejor valor en el Evento Masivo con `25.41 UCP`) logran superar a la persistencia (`26.56 UCP`). En cambio, **SVR (RBF)** (`29.26 UCP`), **MLP** (`27.36 UCP`), **KNN** (`26.93 UCP`) y el **Árbol de Decisión** individual (`26.93 UCP`) pierden terreno ante picos atípicos, porque algoritmos basados en distancias o kernels tienden a jalar la predicción de vuelta hacia el promedio de los días normales.
4. **Por qué generaliza sin memorizar el reloj:** Como se observa en la **Figura 4B**, `HistGradientBoosting` apoya sus decisiones sobre todo en la **carga UCP actual** (`+36.2 UCP`), el **sensor del tramo previo antes del cruce en Javier Prado (aguas arriba)** (`+8.7 UCP`, que ve llegar las olas de vehículos unas cuadras antes de que toquen el semáforo) y el **promedio móvil de los últimos 45 min** (`+7.9 UCP`), usando la hora del día (`+4.9` y `+2.2 UCP`) solo como apoyo complementario.

#### 5.3.4. Validación adicional del Top 3 dentro del semáforo

Aunque `HistGradientBoosting` lidera las métricas predictivas de la Tabla 4, **no nos quedaremos con un solo modelo a ciegas**: en la evaluación final dentro de SUMO llevaremos a los **3 mejores modelos del ranking (`HistGradientBoosting`, `Random Forest` y `SVR`)** para hacer una validación extra conectados directamente al semáforo, comparándolos además contra el semáforo de tiempo fijo y contra un controlador adaptativo sin *Machine Learning*.

La razón de fondo es importante: **tener el menor error predictivo (MAE o RMSE) en una tabla offline no garantiza automáticamente la mejor asignación de luz verde en la calle**, por cuatro motivos prácticos:
1. **El error del semáforo no cuesta igual en ambos sentidos:** El MAE castiga exactamente igual quedarse corto por `30 UCP` que pasarse por `30 UCP`. En una intersección real no es simétrico: subestimar un pico de demanda puede dejar una cola atrapada que se arrastra al siguiente ciclo y bloquea un paradero o el puente, mientras que sobrestimar un poco cuando la avenida está despejada apenas agrega un par de segundos de espera.
2. **Al semáforo le importa la proporción entre avenidas, no solo el número exacto:** Nuestra regla reparte el verde según la relación $D_{\text{JP}} / (D_{\text{JP}} + D_{\text{Avi}})$. Un modelo con un error promedio ligeramente mayor en valor absoluto, pero que acierta muy bien cuál de las dos avenidas viene más cargada frente a la otra, puede terminar repartiendo mejor los segundos de verde.
3. **Efecto de lazo cerrado (retroalimentación):** En esta sección todos los modelos predijeron sobre el mismo historial fijo, generado bajo el semáforo tradicional de `90 s`. Cuando el modelo toma el control real en SUMO, los segundos de verde que asigna en el bloque $t$ cambian cuántas colas y vehículos habrá en el bloque $t + 15\text{ min}$. Esa interacción solo se puede medir poniéndolos a operar en vivo dentro del simulador.
4. **Suavidad frente a reactividad:** Los ensambles de árboles (`HistGradientBoosting` y `Random Forest`) reaccionan con rapidez a cambios bruscos, mientras que `SVR (RBF)` genera curvas más suaves y menos sensibles al ruido. Validar los tres en SUMO nos permitirá elegir al ganador real con base en segundos de espera ahorrados y emisiones evitadas, y no solo por una métrica estadística aislada.

---

### 5.4. Diseño y Fundamentación del Control Semafórico Adaptativo

Predecir cuántas UCP llegarán en los próximos 15 minutos es solo la mitad del trabajo. Para que esas predicciones sirvan en la práctica, definimos un **plan de acción directo** que se repite automáticamente cada cuarto de hora a lo largo del día:
1. **Lectura de sensores:** Al cerrar cada bloque de `15 minutos`, el controlador recoge los conteos por tipo de vehículo, velocidades, colas y el flujo que viene entrando por el tramo previo.
2. **Predicción de demanda:** El modelo de *Machine Learning* predice la carga vehicular en UCP esperada para los próximos `15 minutos` en los 4 accesos del cruce.
3. **Cálculo de tiempos:** Nuestra regla matemática traduce esas 4 predicciones en un **ciclo total ($C$)** y en los segundos exactos de **luz verde para Javier Prado** y **para Av. Aviación**.
4. **Aplicación sincronizada:** El nuevo plan se envía a ambos semáforos del puente y entra en vigencia recién cuando termina el ciclo que estaba corriendo, manteniéndose activo durante los siguientes `15 minutos`.

#### 5.4.1. Cómo funciona el cruce actual, sus fases y por qué desperdicia tiempo

La intersección no es un semáforo aislado, sino un par de **dos semáforos acoplados** unidos por el puente de `120 metros` de Av. Aviación sobre Javier Prado:
- **Cruce Oeste (`J_IZQ`, lado Gran Teatro Nacional / Biblioteca Nacional):** regula la pista auxiliar de Javier Prado bajando (`E→O`) frente a Av. Aviación.
- **Cruce Este (`J_DER`, lado C.C. La Rambla):** regula la pista auxiliar de Javier Prado subiendo (`O→E`) frente a Av. Aviación.

Cada ciclo completo del semáforo recorre siempre **4 pasos (2 fases de paso con sus respectivos amarillos de despeje)**:

| Paso del ciclo | Qué ocurre en el cruce | Semáforo de tiempo fijo actual |
| :--- | :--- | :---: |
| **Fase 1: Verde Av. Aviación** | Pasan ambos sentidos de Av. Aviación (`O→E` desde Estación La Cultura y `E→O` desde Tambo). Javier Prado permanece en rojo. | `42 s` |
| **Fase 2: Amarillo Aviación** | Transición de seguridad para que los vehículos que ya entraron al cruce despejen la intersección antes del cambio. | `3 s` (fijo) |
| **Fase 3: Verde Av. Javier Prado** | Pasan ambos sentidos de las vías auxiliares de Av. Javier Prado (`E→O` lado Teatro y `O→E` lado La Rambla). Aviación permanece en rojo. | `42 s` |
| **Fase 4: Amarillo Javier Prado** | Transición de seguridad para despejar Javier Prado antes de volver a darle verde a Av. Aviación. | `3 s` (fijo) |

En el esquema actual de tiempo fijo, la suma siempre da un **ciclo rígido de `90 segundos`** (`42 + 3 + 42 + 3`), todos los días y a toda hora. Ese reparto fijo falla en los dos extremos: cuando hay poco tráfico obliga a esperar hasta `42 s` detenido frente a pistas casi vacías, y cuando una de las dos avenidas recibe una ola fuerte (como la punta tarde hacia La Rambla o un desvío del túnel) le sigue entregando exactamente la mitad del verde a la avenida menos cargada.

#### 5.4.2. Sistema de asignación dinámica y criterio para inferir el ciclo total

Nuestra regla de asignación (implementada en [`src/controlador_adaptativo.py`](../src/controlador_adaptativo.py)) convierte las 4 predicciones de carga UCP del siguiente bloque de 15 minutos en tiempos concretos de semáforo mediante **cuatro pasos simples y transparentes**, sin agregar correcciones manuales por colas pasadas para que toda la decisión dependa limpiamente de la demanda predicha:

1. **Paso 1: Demanda crítica de cada avenida y carga total del cruce.**  
   El modelo entrega cuatro valores esperados para los próximos 15 minutos: $\hat{L}_{\text{JP baja}}$, $\hat{L}_{\text{JP sube}}$, $\hat{L}_{\text{Avi izq}}$ y $\hat{L}_{\text{Avi der}}$. Como ambos sentidos de una misma avenida comparten la misma luz verde, para cada eje tomamos la dirección más exigida (la que necesita más verde para despejarse):
   $$D_{\text{JP}} = \max(\hat{L}_{\text{JP baja}},\, \hat{L}_{\text{JP sube}}), \qquad D_{\text{Avi}} = \max(\hat{L}_{\text{Avi izq}},\, \hat{L}_{\text{Avi der}})$$
   Además, sumamos los cuatro accesos para conocer el nivel global de saturación del cruce en ese cuarto de hora:
   $$L_{\text{total}} = \hat{L}_{\text{JP baja}} + \hat{L}_{\text{JP sube}} + \hat{L}_{\text{Avi izq}} + \hat{L}_{\text{Avi der}}$$

2. **Paso 2: Criterio para inferir el ciclo total $C$ según la carga $L_{\text{total}}$ ($C \in [52\text{ s},\, 94\text{ s}]$).**  
   La lógica física detrás del largo del ciclo es directa: **a menor carga UCP conviene un ciclo corto, y a mayor carga UCP conviene un ciclo largo**.
   - *Cuando hay poca carga UCP (tráfico fluido):* los `6 s` fijos de amarillo por ciclo no limitan la capacidad porque sobra espacio en la pista; lo que hace perder tiempo es esperar en rojo frente a calles vacías. Usar un ciclo corto (`52 s` a `72 s`) hace rotar las fases mucho más rápido y recorta de golpe la espera promedio.
   - *Cuando hay mucha carga UCP (congestión o hora punta):* cada cambio de fase desperdicia segundos valiosos entre los `6 s` de amarillo y el tiempo que tardan los autos y buses en volver a arrancar desde cero. En un ciclo corto de `52 s`, el amarillo consume el `11.5%` del tiempo (`6 / 52`), mientras que en un ciclo largo de `90 a 94 s` esa pérdida baja a `6.4%` (`6 / 94`), permitiendo despachar pelotones largos y dar margen a que los buses salgan de los paraderos.

   Para traducir esa lógica a una regla concreta, calibramos los umbrales directamente sobre los niveles de carga observados en nuestras simulaciones de los 6 escenarios, dividiendo el ciclo en dos tramos lineales continuos (redondeando $C$ a múltiplos de `2 s`):
   - **Régimen fluido a normal ($L_{\text{total}} \le 1,740\text{ UCP/15 min}$):** Parte desde **`780 UCP`** (nivel típico de un día de *Demanda Baja*, cuya mediana es `813 UCP`) asignando el ciclo mínimo de **`52 s`**, y crece de forma lineal hasta **`72 s`** cuando la suma alcanza **`1,740 UCP`** (el tope superior observado en un *Jueves Base*, que llega hasta `1,731 UCP` en hora punta):
     $$C = 52 + 20 \cdot \text{clip}\!\left(\frac{L_{\text{total}} - 780}{1740 - 780},\; 0,\; 1\right) \qquad \in [52\text{ s},\, 72\text{ s}]$$
   - **Régimen congestionado o saturado ($L_{\text{total}} > 1,740\text{ UCP/15 min}$):** Cuando la demanda supera lo habitual de un jueves normal (como ocurre en *Demanda Alta*, *Sobrecarga de Buses* o *Evento Masivo*, donde la carga sube hasta `~1,980 UCP`), el ciclo sigue ampliándose suavemente desde **`72 s`** hasta un tope máximo de **`94 s`** (alcanzado a partir de **`2,220 UCP`**), evitando ciclos excesivamente largos que generen colas interminables en la avenida en rojo:
     $$C = 72 + 22 \cdot \text{clip}\!\left(\frac{L_{\text{total}} - 1740}{2220 - 1740},\; 0,\; 1\right) \qquad \in [72\text{ s},\, 94\text{ s}]$$

   | Nivel de tráfico en el cruce | Carga predicha total $L_{\text{total}}$ (UCP / 15 min) | Ciclo asignado $C$ | Verde útil disponible ($C - 6$) |
   | :--- | :---: | :---: | :---: |
   | Muy fluido (domingo / valle) | $\le 780$ | **`52 s`** | `46 s` |
   | Moderado (jueves promedio) | `1,260` | **`62 s`** | `56 s` |
   | Punta normal (tope jueves base) | `1,740` | **`72 s`** | `66 s` |
   | Alta saturación (viernes / evento) | `1,980` a $\ge 2,220$ | **`84 s` a `94 s`** | `78 s` a `88 s` |

3. **Paso 3: Reparto proporcional del verde útil con mínimo de seguridad (`18 s`).**  
   Una vez fijado el ciclo $C$, descontamos los `6 s` de amarillo ($G_{\text{útil}} = C - 6$) y repartimos ese tiempo verde en proporción directa a la carga crítica de cada avenida. Para proteger el cruce peatonal y asegurar que ninguna vía quede ahogada por un desbalance extremo, cada fase tiene garantizado un **mínimo obligatorio de `18 s`** (y por tanto un máximo de $G_{\text{útil}} - 18$):
   $$g_{\text{JP}} = \text{clip}\!\left(G_{\text{útil}} \cdot \frac{D_{\text{JP}}}{D_{\text{JP}} + D_{\text{Avi}}},\; 18,\; G_{\text{útil}} - 18\right), \qquad g_{\text{Avi}} = G_{\text{útil}} - g_{\text{JP}}$$

4. **Paso 4: Mismos tiempos en ambos lados.**  
   Por practicidad, los dos semáforos del cruce (`J_IZQ` y `J_DER`) usan exactamente el mismo ciclo $C$ y los mismos segundos de verde $(g_{\text{Avi}}, g_{\text{JP}})$. Así cada sentido de la misma avenida avanza al mismo ritmo, evitamos que un lado se quede reteniendo carros frente al otro y mantenemos una regla sencilla de programar y controlar.

> **Ejemplo numérico paso a paso (Desvío del Túnel a las 08:00, bloque de 15 min):**  
> Supongamos que el modelo predice para el próximo cuarto de hora: `JP baja = 520 UCP`, `JP sube = 310 UCP`, `Aviación izq = 260 UCP` y `Aviación der = 360 UCP`.  
> 1) **Carga total y ciclo:** $L_{\text{total}} = 520 + 310 + 260 + 360 = 1,450\text{ UCP}$. Como está entre `780` y `1,740`, el ciclo resulta $C = 52 + 20 \times (1450 - 780) / (1740 - 780) = \mathbf{66\text{ s}}$, dejando $G_{\text{útil}} = 66 - 6 = \mathbf{60\text{ s}}$ de verde.  
> 2) **Carga crítica por avenida:** $D_{\text{JP}} = \max(520, 310) = 520\text{ UCP}$ y $D_{\text{Avi}} = \max(260, 360) = 360\text{ UCP}$.  
> 3) **Reparto proporcional:** Javier Prado concentra $520 / (520 + 360) = 59.1\%$ de la carga crítica, por lo que recibe $g_{\text{JP}} = 60 \times 0.591 = \mathbf{35\text{ s}}$ y Av. Aviación recibe $g_{\text{Avi}} = 60 - 35 = \mathbf{25\text{ s}}$ (ambos por encima del mínimo de `18 s`). Así, Javier Prado obtiene `10 s` más de prioridad que Aviación y el cruce rota `24 s` más rápido que con el ciclo fijo de `90 s`.

#### 5.4.3. Verificación visual de la regla en funcionamiento (prueba demostrativa con LightGBM)

Antes de pasar a la evaluación estadística completa de la Sección 6 (donde competirán los 3 modelos finalistas frente al semáforo sin ML y al de tiempo fijo en todos los escenarios), esta subsección cumple una **finalidad estrictamente demostrativa y de verificación**: comprobar visualmente que nuestra regla realmente hace en SUMO lo que prometimos en el papel.

Para esta visualización conectamos como modelo de prueba al ganador de la evaluación offline (**`HistGradientBoosting / LightGBM`**) sobre **dos jornadas continuas opuestas (`06:30 a 20:00`, bloques de 15 minutos, semilla `301`)**:
- **Un día tranquilo (`Demanda Baja`):** para verificar si el controlador acorta el ciclo y evita los tiempos muertos en rojo.
- **Un día con imprevisto (`Desvío del Túnel`, activo de `07:30 a 11:30`):** para verificar si detecta el desbalance y le cede más segundos de luz verde a Av. Javier Prado justo durante las 4 horas del incidente, y si vuelve a equilibrarse al despejarse el túnel.

La **Tabla 5** y la **Figura 6** muestran los segundos reales de ciclo y luz verde que el controlador fue asignando bloque a bloque a lo largo del día, frente a los `42 s` fijos del semáforo tradicional.
""")

    code(r"""
# Tabla 5: Decisiones reales del controlador adaptativo (prueba demostrativa con HistGradientBoosting, bloques de 15 min)
csv_log_ctrl = RAIZ / "data" / "log_control_adaptativo_muestra_15min.csv"
df_log_ctrl = pd.read_csv(csv_log_ctrl)

log_tunel = df_log_ctrl[df_log_ctrl["escenario"] == "Estres_Tunel"].reset_index(drop=True)
horas_clave = ["07:00", "08:00", "09:00", "10:00", "11:00", "12:00", "18:30"]
muestra_ctrl = (
    log_tunel[log_tunel["hora_reloj"].isin(horas_clave)][[
        "hora_reloj", "pred_jp_baja", "pred_avi_der", "ciclo_s", "j_izq_verde_jp", "j_izq_verde_avi"
    ]]
    .rename(columns={
        "hora_reloj": "Hora",
        "pred_jp_baja": "Pred. JP E→O (UCP)",
        "pred_avi_der": "Pred. Aviación E→O (UCP)",
        "ciclo_s": "Ciclo asignado (s)",
        "j_izq_verde_jp": "Verde Javier Prado (s)",
        "j_izq_verde_avi": "Verde Aviación (s)",
    })
    .reset_index(drop=True)
)
print("Tabla 5. Muestra de decisiones cada 15 min del controlador demostrativo (HistGradientBoosting) en Desvío del Túnel")
muestra_ctrl
""")

    code(r"""
# Figura 6: Verificación visual del reparto de luz verde a lo largo de la jornada continua (06:30 a 20:00)
log_baja = df_log_ctrl[df_log_ctrl["escenario"] == "Demanda_Baja"].reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.3), sharey=True)

# Panel A: Escenario Demanda Baja (ciclos cortos durante toda la jornada)
idx_b = np.arange(len(log_baja))
axes[0].axhline(42, color="#777777", ls=":", lw=1.5, label="Semáforo fijo actual (42 s)")
axes[0].axhline(18, color="#aaaaaa", ls="--", lw=1.0, label="Mínimo de seguridad (18 s)")
axes[0].plot(idx_b, log_baja["j_izq_verde_jp"], "-o", color="#e15759", lw=1.7, ms=3.0, label="Verde adaptativo: Javier Prado")
axes[0].plot(idx_b, log_baja["j_izq_verde_avi"], "-s", color="#4e79a7", lw=1.7, ms=2.8, label="Verde adaptativo: Av. Aviación")
axes[0].set_xticks(idx_b[::6])
axes[0].set_xticklabels(log_baja["hora_reloj"].values[::6], fontsize=8.3)
axes[0].set_xlabel("Hora del día (Demanda Baja, jornada completa)")
axes[0].set_ylabel("Duración de luz verde por fase (segundos)")
axes[0].set_ylim(14, 48)
axes[0].set_title("A. Día fluido: acorta el verde (21 a 26 s) y elimina esperas muertas", fontweight="bold")
axes[0].legend(fontsize=7.8, loc="upper right", frameon=True)

# Panel B: Escenario Desvío del Túnel (07:30 a 11:30 sombreado)
idx_t = np.arange(len(log_tunel))
ini_tun = log_tunel.index[log_tunel["hora_reloj"] == "07:30"][0]
fin_tun = log_tunel.index[log_tunel["hora_reloj"] == "11:15"][0]
axes[1].axvspan(ini_tun - 0.5, fin_tun + 0.5, color="#ffebcc", alpha=0.75, label="Desvío del túnel activo (07:30 a 11:30)")
axes[1].axhline(42, color="#777777", ls=":", lw=1.5, label="Semáforo fijo actual (42 s)")
axes[1].axhline(18, color="#aaaaaa", ls="--", lw=1.0, label="Mínimo de seguridad (18 s)")
axes[1].plot(idx_t, log_tunel["j_izq_verde_jp"], "-o", color="#e15759", lw=1.7, ms=3.0, label="Verde adaptativo: Javier Prado")
axes[1].plot(idx_t, log_tunel["j_izq_verde_avi"], "-s", color="#4e79a7", lw=1.7, ms=2.8, label="Verde adaptativo: Av. Aviación")
axes[1].set_xticks(idx_t[::6])
axes[1].set_xticklabels(log_tunel["hora_reloj"].values[::6], fontsize=8.3)
axes[1].set_xlabel("Hora del día (Desvío del Túnel, jornada completa)")
axes[1].set_title("B. Incidente en el túnel: prioriza Javier Prado (hasta 34 vs. 22 s)", fontweight="bold")
axes[1].legend(fontsize=7.6, loc="upper right", frameon=True)

fig.suptitle("Figura 6. Verificación visual de la asignación dinámica de luz verde frente al semáforo fijo (prueba con LightGBM)",
             fontsize=11.3, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Qué confirma esta verificación visual (Tabla 5 y Figura 6):**
- **En el día fluido (`Demanda Baja`, Panel A):** el controlador mantiene ciclos ágiles de `52 a 58 s` durante las `13.5 horas` (verdes de `21 a 26 s` por avenida, siempre por encima del mínimo de `18 s`). Solo por eliminar los largos tiempos muertos en rojo frente a pistas despejadas, en esta corrida demostrativa la espera promedio cayó de **`16.06 s` a `10.43 s` (`-35.1%`)**.
- **En el incidente del túnel (`Desvío del Túnel`, Panel B y Tabla 5):** antes del desvío (`07:00`), Av. Aviación recibe más verde (`33 s` frente a `29 s`); apenas entra el flujo desviado (`07:30 a 11:30`), el controlador invierte la prioridad y llega a darle hasta **`34 s` a Javier Prado frente a `22 s` a Aviación** (`+12 s` de ventaja a las `09:00`), para luego volver a equilibrar ambos ejes al reabrirse el túnel (`12:00` en adelante). En esta jornada demostrativa, esa adaptación recortó la espera promedio de **`29.67 s` a `24.88 s` (`-16.1%`)**.

Con la regla verificada visualmente y sin saltos erráticos ni bloqueos en el puente, estamos listos para pasar a la **Sección 6**, donde evaluaremos de forma rigurosa los **3 modelos finalistas de ML**, el **controlador adaptativo sin ML** y el **semáforo de tiempo fijo** sobre todos los escenarios y múltiples semillas.
""")

    # =========================================================================
    # SECCIÓN 6: RESULTADOS E IMPACTO
    # =========================================================================
    md(r"""
## 6. Resultados e Impacto

### 6.1. Resultados de la Línea Base (Semáforo Actual de Tiempo Fijo)

Antes de probar cualquier algoritmo adaptativo, analizamos cómo rinde hoy la intersección **Av. Javier Prado Este × Av. Aviación** bajo el semáforo tradicional de **tiempos fijos (`42 s` de verde por fase, ciclo de `90 s`)** a lo largo de la jornada continua de **`13.5 horas` (`06:30 a 20:00`)**.

La **Tabla 6** desglosa el comportamiento del **Día Hábil Base (Jueves)** en sus cinco franjas horarias (las tres franjas medidas en campo más los dos valles intermedios reconstruidos) junto con el total de la jornada, y la **Figura 7** contrasta ese perfil horario contra el tiempo de espera que sufre el semáforo fijo en los **6 escenarios completos** que evaluaremos en la siguiente subsección.
""")

    code(r"""
# Tabla 6: Indicadores consolidados de la Línea Base (Semáforo Tiempo Fijo, Jueves continuo 06:30 a 20:00)
orden_franjas = ["manana", "valle_manana", "mediodia", "valle_tarde", "tarde_noche"]
nombres_franjas = {
    "manana":       "Mañana punta (06:30 a 09:30)",
    "valle_manana": "Valle mañana (09:30 a 12:00)",
    "mediodia":     "Mediodía (12:00 a 15:00)",
    "valle_tarde":  "Valle tarde (15:00 a 17:00)",
    "tarde_noche":  "Tarde y noche (17:00 a 20:00)",
}

resumen_base = (
    df_viajes_base.groupby("periodo")
    .agg(
        vehiculos=("id", "count"),
        espera_media_s=("waitingTime", "mean"),
        espera_p95_s=("waitingTime", lambda s: np.percentile(s, 95)),
        demora_media_s=("timeLoss", "mean"),
        CO2_total_kg=("CO2_mg", lambda s: s.sum() / 1e6),
        combustible_L=("fuel_mg", lambda s: s.sum() / 750_000.0),
    )
    .reindex(orden_franjas)
)

fila_total_base = pd.DataFrame([{
    "vehiculos": len(df_viajes_base),
    "espera_media_s": df_viajes_base["waitingTime"].mean(),
    "espera_p95_s": np.percentile(df_viajes_base["waitingTime"], 95),
    "demora_media_s": df_viajes_base["timeLoss"].mean(),
    "CO2_total_kg": df_viajes_base["CO2_mg"].sum() / 1e6,
    "combustible_L": df_viajes_base["fuel_mg"].sum() / 750_000.0,
}], index=["Jornada completa (06:30 a 20:00)"])

resumen_base.index = [nombres_franjas[k] for k in resumen_base.index]
resumen_base_tbl = pd.concat([resumen_base, fila_total_base]).round(1).rename(columns={
    "vehiculos": "Vehículos simulados",
    "espera_media_s": "Espera promedio (s)",
    "espera_p95_s": "Espera alta P95 (s)",
    "demora_media_s": "Tiempo perdido prom. (s)",
    "CO2_total_kg": "Emisiones CO2 (kg)",
    "combustible_L": "Combustible (L)",
})
resumen_base_tbl["Vehículos simulados"] = resumen_base_tbl["Vehículos simulados"].astype(int)

print("Tabla 6. Desempeño de referencia de la Línea Base (Semáforo Tiempo Fijo, Jueves continuo de 13.5 h)")
resumen_base_tbl
""")

    code(r"""
# Carga de la evaluación completa de los 5 protocolos (90 simulaciones continuas de 13.5 h)
from analisis_impacto import (
    construir_analisis_completo,
    ORDEN_ESCENARIOS,
    NOMBRES_ESCENARIOS,
    ETIQUETAS_CORTAS_ESC,
    NOMBRES_PROTOCOLOS,
)
from scipy import stats

csv_eval_15m = RAIZ / "data" / "evaluacion_pareada_15min.csv"
df_eval = pd.read_csv(csv_eval_15m)
prot_ganador, df_glob, df_est, df_imp, df_desc = construir_analisis_completo(df_eval)

# Figura 7: (A) Perfil horario del Jueves Base (Tiempo Fijo) | (B) Espera en Tiempo Fijo en los 6 escenarios completos
fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.4))

# Panel A: 5 franjas del Jueves Base
etq_f = ["Mañana\n06:30-09:30", "Valle AM\n09:30-12:00", "Mediodía\n12:00-15:00", "Valle PM\n15:00-17:00", "Tarde-Noche\n17:00-20:00"]
x_a = np.arange(5)
w_a = 0.36
esp_fr = resumen_base["espera_media_s"].values
dem_fr = resumen_base["demora_media_s"].values

b1 = axes[0].bar(x_a - w_a / 2, esp_fr, width=w_a, label="Espera detenido (s)", color="#4e79a7")
b2 = axes[0].bar(x_a + w_a / 2, dem_fr, width=w_a, label="Tiempo perdido total (s)", color="#e15759")
for bar in list(b1) + list(b2):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                 f"{bar.get_height():.1f}", ha="center", fontsize=7.8, fontweight="bold")

axes[0].set_xticks(x_a)
axes[0].set_xticklabels(etq_f, fontsize=8.3)
axes[0].set_ylabel("Segundos por vehículo")
axes[0].set_ylim(0, max(dem_fr) * 1.20)
axes[0].set_title("A. Jueves Base por franja horaria (Tiempo Fijo 42/42 s)", fontweight="bold")
axes[0].legend(frameon=True, fontsize=8.2)

# Panel B: Espera promedio bajo Tiempo Fijo en los 6 escenarios completos (promedio de 3 semillas)
etq_esc_b = [ETIQUETAS_CORTAS_ESC[e] for e in df_est["escenario_cod"]]
colores_b = ["#4e79a7", "#4e79a7", "#4e79a7", "#f28e2b", "#f28e2b", "#f28e2b"]
x_b = np.arange(len(df_est))
bars_b = axes[1].bar(x_b, df_est["Fijo (s)"], width=0.58, color=colores_b, edgecolor="#333333", lw=0.6)
for bar in bars_b:
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9,
                 f"{bar.get_height():.1f} s", ha="center", fontsize=8.3, fontweight="bold")

axes[1].axvline(2.5, color="#888888", ls="--", lw=1.1)
axes[1].text(1.0, df_est["Fijo (s)"].max() * 1.11, "Días cotidianos", ha="center", fontsize=8.4, fontweight="bold", color="#2c5985")
axes[1].text(4.0, df_est["Fijo (s)"].max() * 1.11, "Escenarios atípicos", ha="center", fontsize=8.4, fontweight="bold", color="#b85d00")
axes[1].set_xticks(x_b)
axes[1].set_xticklabels(etq_esc_b, fontsize=8.0)
axes[1].set_ylabel("Espera promedio detenido (s / vehículo)")
axes[1].set_ylim(0, df_est["Fijo (s)"].max() * 1.22)
axes[1].set_title("B. Espera bajo Tiempo Fijo en los 6 escenarios (13.5 h)", fontweight="bold")

fig.suptitle("Figura 7. Diagnóstico de la Línea Base actual (Semáforo de Tiempo Fijo 42/42 s)",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Qué revela la Línea Base (Tabla 6 y Figura 7):**
- En un **Jueves Base continuo (`58,809 vehículos` entre `06:30 y 20:00`)**, el semáforo fijo acumula **`24.1 s` de espera promedio** (`44.1 s` de tiempo perdido total), **`26,107 kg` de $\text{CO}_2$** y **`11,063 L` de combustible** en una sola jornada.
- El contraste interno del día evidencia la rigidez del plan fijo: mientras en la **mañana punta (`06:30 a 09:30`)** la espera escala hasta **`34.1 s`** (`P95 = 84 s`), en los **valles (`09:30 a 15:00`)** cae a **`17.6 a 18.3 s`**, pero los vehículos siguen esperando frente a ciclos largos de `90 s`.
- Al extender el diagnóstico a los **6 escenarios de jornada completa** (Figura 7B), el semáforo fijo recorre desde **`16.0 s`** en un día fluido (*Demanda Baja*) hasta **`30.3 a 38.0 s`** en contingencias atípicas (*Desvío del Túnel*, *Sobrecarga de Buses* y *Evento Masivo*) y **`46.3 s`** en un día pesado (*Demanda Alta*).

---

### 6.2. Comparativa de los 5 Protocolos en SUMO: Tiempo Fijo vs. Adaptativo sin ML vs. Top 3 ML

#### 6.2.1. Diseño experimental pareado y contraste de la hipótesis de la Sección 5.3.4

Para responder con rigor dos preguntas centrales del proyecto, (1) **si el líder predictivo offline (`HistGradientBoosting / LightGBM`) realmente resulta ser el mejor al tomar el control del semáforo** y (2) **cuánto ahorro extra aporta el *Machine Learning* por encima de una regla adaptativa sin predicción**, ejecutamos una competencia controlada en **SUMO** con **5 protocolos** sobre exactamente las mismas llegadas vehiculares:

1. **Tiempo Fijo (`42/42 s`):** situación actual de referencia (`ciclo = 90 s`).
2. **Adaptativo sin ML (reactivo):** usa exactamente nuestra misma regla matemática de asignación (Sección 5.4.2), pero en lugar de predecir los próximos 15 minutos asume simplemente la carga UCP del bloque que acaba de terminar (persistencia).
3. **Adaptativo + `HistGradientBoosting / LightGBM`:** #1 del ranking offline (Tabla 4).
4. **Adaptativo + `Random Forest`:** #2 del ranking offline.
5. **Adaptativo + `SVR (RBF)`:** #3 del ranking offline.

Cada protocolo fue evaluado en los **6 escenarios de jornada continua (`13.5 horas`, `06:30 a 20:00`)** utilizando **3 semillas aleatorias nuevas nunca vistas** durante el entrenamiento ni la selección de modelos (`semillas 301, 302 y 303`). Esto suma **`90` simulaciones de día completo (`1,215 horas` simuladas y más de `5 millones` de viajes vehiculares individuales)**.

Para obtener una métrica global que refleje un año operativo real en San Borja (`365 días`), ponderamos los 6 escenarios según una composición anual realista de **`315 días cotidianos`** (`180` Jueves Base, `80` Demanda Alta, `55` Demanda Baja) y **`50 días atípicos`** (`17` Desvío del Túnel, `17` Sobrecarga de Buses, `16` Evento Masivo). Además, aplicamos **pruebas estadísticas pareadas (*t* de Student y Wilcoxon)** tanto escenario por escenario como sobre el conjunto global de las **`18` jornadas pareadas (`6 escenarios × 3 semillas`)**.
""")

    code(r"""
# Tabla 7: Ranking global ponderado anual (365 días) y prueba pareada global (18 jornadas = 6 escenarios x 3 semillas)
piv_global = df_eval.pivot(index=["escenario", "semilla"], columns="protocolo", values="espera_media_s")

def _fmt_p(p):
    if pd.isna(p):
        return "-"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

p_vs_fijo_list, p_vs_sinml_list, vic_fijo_list, vic_sinml_list = [], [], [], []
for prot in df_glob["protocolo"]:
    if prot == "fijo":
        p_vs_fijo_list.append("-")
        p_vs_sinml_list.append("-")
        vic_fijo_list.append("-")
        vic_sinml_list.append("-")
    else:
        _, p_f = stats.ttest_rel(piv_global["fijo"], piv_global[prot])
        v_f = int((piv_global["fijo"] > piv_global[prot]).sum())
        p_vs_fijo_list.append(_fmt_p(p_f))
        vic_fijo_list.append(f"{v_f}/18")
        if prot == "sin_ml":
            p_vs_sinml_list.append("-")
            vic_sinml_list.append("-")
        else:
            _, p_s = stats.ttest_rel(piv_global["sin_ml"], piv_global[prot])
            v_s = int((piv_global["sin_ml"] > piv_global[prot]).sum())
            p_vs_sinml_list.append(_fmt_p(p_s))
            vic_sinml_list.append(f"{v_s}/18")

tabla7 = pd.DataFrame({
    "Protocolo": df_glob["Protocolo"],
    "Espera anual pond. (s)": df_glob["Espera pond. anual (s)"],
    "Prom. cotidianos (s)": df_glob["Espera cotidianos (s)"],
    "Prom. atípicos (s)": df_glob["Espera atípicos (s)"],
    "Red. vs. Fijo (%)": [f"-{v:.2f}%" if v > 0 else "0.00%" for v in df_glob["Reducción vs. Fijo (%)"]],
    "CO2 anual (t)": df_glob["CO2 anual (t)"],
    "p global vs. Fijo": p_vs_fijo_list,
    "p global vs. Sin ML": p_vs_sinml_list,
    "Victorias vs. Sin ML": vic_sinml_list,
}).sort_values("Espera anual pond. (s)").reset_index(drop=True)

print(f"Tabla 7. Ranking global en SUMO de los 5 protocolos (90 simulaciones de 13.5 h = 1,215 h; ganador: {NOMBRES_PROTOCOLOS[prot_ganador]})")
tabla7
""")

    code(r"""
# Tabla 8: Detalle por escenario de los 5 protocolos (promedio de las 3 semillas nuevas 301-303)
tabla8 = pd.DataFrame({
    "Escenario (13.5 h)": df_est["Escenario"],
    "Fijo (s)": df_est["Fijo (s)"],
    "Sin ML (s)": df_est["Sin ML (s)"],
    "LightGBM (s)": df_est["LightGBM (s)"],
    "Random Forest (s)": df_est["Random Forest (s)"],
    "SVR (s)": df_est["SVR (s)"],
    "Mejor ML": df_est["Mejor ML esc."],
    "Red. RF vs. Fijo": [f"-{v:.1f}%" for v in df_est["Red. vs Fijo (%)"]],
    "Extra RF vs. Sin ML": [f"+{v:.2f}%" for v in df_est["Extra ML vs SinML (%)"]],
    "P95 (Fijo → RF)": [f"{a:.0f} → {b:.0f} s" for a, b in zip(df_est["P95 Fijo (s)"], df_est["P95 Ganador (s)"])],
    "p t-test (RF vs. Fijo)": [_fmt_p(p) for p in df_est["p_ttest_vs_fijo"]],
})

print("Tabla 8. Espera promedio por escenario (s/veh) para los 5 protocolos y ventaja del ganador global (Random Forest)")
tabla8
""")

    code(r"""
# Figura 8 (Gráfico Principal): Espera promedio de los 5 protocolos en los 6 escenarios completos (3 semillas pareadas)
prots_orden = ["fijo", "sin_ml", "ml_svr", "ml_hgb", "ml_rf"]
etq_prots = {
    "fijo":   "Tiempo Fijo (42/42 s)",
    "sin_ml": "Adaptativo sin ML (reactivo)",
    "ml_svr": "Adaptativo + SVR (RBF)",
    "ml_hgb": "Adaptativo + LightGBM",
    "ml_rf":  "Adaptativo + Random Forest (Ganador)",
}
col_prots = {
    "fijo":   "#7f8c8d",
    "sin_ml": "#f28e2b",
    "ml_svr": "#9c755f",
    "ml_hgb": "#4e79a7",
    "ml_rf":  "#1b7837",
}

piv_med = df_eval.pivot_table(index="escenario", columns="protocolo", values="espera_media_s", aggfunc="mean").reindex(ORDEN_ESCENARIOS)
piv_std = df_eval.pivot_table(index="escenario", columns="protocolo", values="espera_media_s", aggfunc="std").reindex(ORDEN_ESCENARIOS)

fig, ax = plt.subplots(figsize=(14.8, 5.4))

# Fondo suave para distinguir Días Cotidianos vs. Escenarios Atípicos
ax.axvspan(2.5, 5.55, color="#fff5eb", alpha=0.75, zorder=0)
ax.axvline(2.5, color="#c97a2b", ls="--", lw=1.2, alpha=0.8, zorder=1)

x = np.arange(len(ORDEN_ESCENARIOS))
w = 0.155
offsets = np.linspace(-2 * w, 2 * w, len(prots_orden))

for off, prot in zip(offsets, prots_orden):
    vals = piv_med[prot].values
    errs = piv_std[prot].values
    lw_edge = 1.2 if prot == "ml_rf" else 0.5
    edge_c = "#00441b" if prot == "ml_rf" else "#333333"
    bars = ax.bar(
        x + off, vals, width=w, yerr=errs, capsize=2.5,
        color=col_prots[prot], edgecolor=edge_c, lw=lw_edge,
        error_kw=dict(ecolor="#444444", lw=0.85, alpha=0.75),
        label=etq_prots[prot], zorder=3
    )
    # Etiqueta directa en Fijo y Random Forest (ganador) para lectura limpia
    if prot in ("fijo", "ml_rf"):
        for bar, err in zip(bars, errs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + err + 0.55,
                f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.6,
                fontweight="bold", color="#00441b" if prot == "ml_rf" else "#444444"
            )

# Insignia de reducción total (Random Forest vs. Tiempo Fijo) arriba de cada escenario
for i, esc in enumerate(ORDEN_ESCENARIOS):
    row_e = df_est[df_est["escenario_cod"] == esc].iloc[0]
    top_y = piv_med.loc[esc].max() + piv_std.loc[esc].max() + 3.7
    ax.text(
        i, top_y,
        f"RF vs. Fijo: -{row_e['Red. vs Fijo (%)']:.1f}%\n(Extra ML: +{row_e['Extra ML vs SinML (%)']:.1f}%)",
        ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#1b7837",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef8f0", edgecolor="#8cc89c", lw=0.8)
    )

ymax_plot = (piv_med.max().max() + piv_std.max().max()) * 1.24
ax.text(1.0, ymax_plot * 0.935, "ESCENARIOS COTIDIANOS (315 días / año)", ha="center",
        fontsize=9.0, fontweight="bold", color="#2c5985")
ax.text(4.0, ymax_plot * 0.935, "ESCENARIOS ATÍPICOS DE ESTRÉS (50 días / año)", ha="center",
        fontsize=9.0, fontweight="bold", color="#b85d00")

ax.set_xticks(x)
ax.set_xticklabels([ETIQUETAS_CORTAS_ESC[e] for e in ORDEN_ESCENARIOS], fontsize=8.8)
ax.set_xlim(-0.55, 5.55)
ax.set_ylim(0, ymax_plot)
ax.set_ylabel("Tiempo de espera promedio detenido (segundos / vehículo)")
ax.set_title("Figura 8. Comparación de tiempos de espera de los 5 protocolos en los 6 escenarios de jornada completa (3 semillas pareadas)",
             fontsize=11.3, fontweight="bold", pad=34)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.115), ncol=5, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.96)
ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
plt.tight_layout()
plt.show()
""")

    code(r"""
# Figura 9 (Hallazgos clave): (A) MAE Offline vs. Espera Online en SUMO (Inversión del ranking) | (B) Ganancia pura del ML sobre Sin ML
fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.7))

# Panel A: Validación de la hipótesis de 5.3.4 (MAE Estrés Offline vs. Espera en Escenarios Atípicos en SUMO)
mapa_offline = {
    "ml_hgb": ("HistGradientBoosting\n(LightGBM)", "HistGradientBoosting (LightGBM)", "#4e79a7", "o"),
    "ml_rf":  ("Random Forest\n(Ganador SUMO)",    "Random Forest",                   "#1b7837", "D"),
    "ml_svr": ("SVR (RBF)",                        "SVR (RBF)",                       "#9c755f", "s"),
}
sinml_atip = float(df_glob.loc[df_glob["protocolo"] == "sin_ml", "Espera atípicos (s)"].iloc[0])

axes[0].axhline(sinml_atip, color="#f28e2b", ls="--", lw=1.6, label=f"Referencia Adaptativo sin ML ({sinml_atip:.2f} s)")
axes[0].axhspan(sinml_atip, 33.15, color="#fdecea", alpha=0.55, zorder=0)
axes[0].text(22.45, 32.97, "Zona peor que Adaptativo sin ML", ha="left", va="center",
             fontsize=8.0, color="#b03a2e", fontweight="bold")

for cod, (etq_pt, mod_csv, col, mk) in mapa_offline.items():
    mae_off = float(df_res_ml.loc[df_res_ml["Modelo"] == mod_csv, "MAE_Estres"].iloc[0])
    esp_on = float(df_glob.loc[df_glob["protocolo"] == cod, "Espera atípicos (s)"].iloc[0])
    axes[0].scatter(mae_off, esp_on, s=165, color=col, marker=mk, edgecolor="#222222", lw=1.0, zorder=4)
    dx, dy = (0.35, -0.22) if cod == "ml_rf" else ((0.35, 0.06) if cod == "ml_hgb" else (-0.45, 0.16))
    ha_txt = "right" if cod == "ml_svr" else "left"
    axes[0].annotate(
        f"{etq_pt}\nOffline MAE: {mae_off:.2f} | SUMO: {esp_on:.2f} s",
        xy=(mae_off, esp_on), xytext=(mae_off + dx, esp_on + dy),
        ha=ha_txt, va="center", fontsize=8.0, fontweight="bold", color=col,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=col, alpha=0.92, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=col, lw=0.9)
    )

axes[0].set_xlim(22.2, 30.2)
axes[0].set_ylim(31.35, 33.15)
axes[0].set_xlabel("Error MAE offline en Prueba de Estrés (UCP / 15 min, menor es mejor)")
axes[0].set_ylabel("Espera promedio en SUMO en escenarios atípicos (s / veh)")
axes[0].set_title("A. Hipótesis 5.3.4 confirmada: LightGBM gana offline, Random Forest gana en SUMO", fontweight="bold", fontsize=9.6)
axes[0].legend(loc="lower right", fontsize=8.0, frameon=True)
axes[0].grid(ls=":", alpha=0.5)

# Panel B: Aporte puro del ML sobre la regla adaptativa sola (Sin ML - ML, en segundos/vehículo)
modelos_b = [("ml_rf", "Random Forest (6/6 positivos)", "#1b7837"),
             ("ml_hgb", "LightGBM (5/6 positivos)", "#4e79a7"),
             ("ml_svr", "SVR RBF (4/6 positivos)", "#9c755f")]
y_b = np.arange(len(ORDEN_ESCENARIOS))
h_b = 0.25
offs_b = [h_b, 0.0, -h_b]

axes[1].axvline(0, color="#c0392b", ls="--", lw=1.4, zorder=2)
axes[1].axvspan(-1.75, 0, color="#fdecea", alpha=0.45, zorder=0)

for (cod, lbl, col), off in zip(modelos_b, offs_b):
    gan_s = (piv_med["sin_ml"] - piv_med[cod]).values[::-1]
    bars_g = axes[1].barh(y_b + off, gan_s, height=h_b, color=col, edgecolor="#333333", lw=0.45, label=lbl, zorder=3)
    for bar in bars_g:
        v = bar.get_width()
        x_txt = v + 0.05 if v >= 0 else v - 0.05
        ha_v = "left" if v >= 0 else "right"
        axes[1].text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:+.2f} s",
                     va="center", ha=ha_v, fontsize=7.3, fontweight="bold",
                     color="#b03a2e" if v < 0 else "#222222")

axes[1].set_yticks(y_b)
axes[1].set_yticklabels([ETIQUETAS_CORTAS_ESC[e].replace("\n", " ") for e in ORDEN_ESCENARIOS[::-1]], fontsize=8.3)
axes[1].set_xlim(-1.75, 2.05)
axes[1].set_xlabel("Segundos extra ahorrados frente a Adaptativo sin ML (positivo = ML aporta)")
axes[1].set_title("B. Aporte puro del ML por escenario (Random Forest gana en 6/6)", fontweight="bold", fontsize=9.6)
axes[1].legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)
axes[1].grid(axis="x", ls=":", alpha=0.5, zorder=0)

fig.suptitle("Figura 9. Inversión del ranking offline vs. SUMO y consistencia del aporte puro de cada modelo ML",
             fontsize=11.3, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Principales hallazgos de la competencia en SUMO (Tablas 7 y 8, Figuras 8 y 9):**

1. **Se confirma al 100% la hipótesis de la Sección 5.3.4: el ganador offline no es el mejor en lazo cerrado.**  
   En la evaluación offline (Tabla 4), `HistGradientBoosting (LightGBM)` obtuvo el menor error MAE tanto en días cotidianos (`18.79` vs. `20.59 UCP`) como en estrés (`23.39` vs. `23.89 UCP`). Sin embargo, cuando los tres modelos toman el control real del semáforo en SUMO, **`Adaptativo + Random Forest` pasa al primer lugar**: logra la menor espera ponderada anual (**`25.73 s`**, **`-12.33%`** frente al semáforo fijo de `29.35 s`), la menor espera promedio en escenarios atípicos (**`31.85 s`**) y el menor nivel de emisiones anuales (**`9,950 t CO₂`**).
2. **`Random Forest` es el único modelo ML que mejora a `Adaptativo sin ML` en los 6 escenarios (`6/6`).**  
   Como muestra la **Figura 9B**, `Random Forest` supera al controlador adaptativo sin predicción en todas las condiciones, ganando **`16 de las 18 jornadas pareadas (88.9%)`** con una diferencia global altamente significativa (**`p < 0.001`** tanto en *t-test* pareado, `p = 0.0006`, como en Wilcoxon, `p = 0.0005`). En contraste:
   - **`LightGBM`** iguala prácticamente a `Random Forest` en los días cotidianos (`24.76 s` vs. `24.74 s`, ganando incluso por `0.01 s` en *Demanda Alta*), pero **empeora frente a `Adaptativo sin ML` en *Sobrecarga de Buses*** (`35.61 s` vs. `35.16 s`, `-0.45 s` de retroceso). Al ser un modelo de *boosting* secuencial, reacciona con mayor agresividad ante colas atípicas causadas por paraderos saturados, mientras que el promediado paralelo (*bagging*) de `Random Forest` amortigua mejor esos saltos sin desestabilizar el ciclo.
   - **`SVR (RBF)`** reproduce en SUMO exactamente la advertencia que dio su alto error de estrés offline (`MAE = 29.26 UCP`): brilla en escenarios suaves o parejos (lidera *Día Hábil Base* con `21.13 s` y *Evento Masivo* con `34.84 s`), pero **rinde peor que no usar ML en los dos choques bruscos** (*Desvío del Túnel*: `26.73` vs. `26.40 s`, y *Sobrecarga de Buses*: `36.43` vs. `35.16 s`). Por esos retrocesos, su ventaja global frente a `Adaptativo sin ML` en las 18 jornadas no alcanza significancia estadística (`p = 0.300`).
3. **Tres regímenes físicos claros para entender cuánto hace la regla sola y cuánto hace el *Machine Learning*:**
   - **Días fluidos (`Demanda Baja`, `-35.4%` vs. Fijo, `15.96 → 10.30 s`):** casi todo el recorte (`-34.7%`) lo consigue la regla adaptativa al acortar el ciclo de `90 s` a `~54 s` y eliminar tiempos muertos frente a pistas despejadas; el ML suma un ajuste fino de `+1.15%` adicional (`p = 0.045`).
   - **Tráfico cotidiano exigente y desbalanceado (`Base Jueves` `-12.6%`, `Demanda Alta` `-7.8%`, `Desvío del Túnel` `-15.8%`):** aquí aparece la verdadera utilidad de predecir 15 minutos antes. En `Base Jueves` el ML recorta **`+3.88%` adicionales** sobre `Sin ML` (`22.07 → 21.21 s`), en `Demanda Alta` aporta **`+3.46%` extra** (`44.25 → 42.72 s`, `p = 0.041`, casi duplicando la mejora relativa sobre la congestión saturada) y en el `Desvío del Túnel` aporta **`+3.41%` extra** (`26.40 → 25.50 s`, reduciendo además el percentil 95 de `82.7 s` a `67.7 s`).
   - **Cuellos de botella físicos en paraderos (`Sobrecarga de Buses`, `-7.5%` vs. Fijo) y saturación externa (`Evento Masivo`, `-7.1%` vs. Fijo):** cuando los buses bloquean el carril derecho en Estación La Cultura o una multitud satura el entorno de La Rambla, la capacidad de las pistas pone un techo físico a cualquier semáforo; aun así, **`Random Forest`** mantiene mejoras consistentes frente al semáforo fijo (`3/3` victorias en cada escenario) y frente a `Sin ML` (`+1.09%` y `+2.31%` extra respectivamente).

---

### 6.3. Impacto Ambiental ($\text{CO}_2$, Combustible) y Beneficio Económico Atribuible al Machine Learning

Un aspecto clave para defender la viabilidad real del proyecto es **no atribuirle al *Machine Learning* los ahorros que ya lograría una regla adaptativa sencilla sin predicción**. Por eso calculamos los ahorros de tiempo, combustible y emisiones de $\text{CO}_2$ (extraídos directamente del modelo físico de emisiones de SUMO) usando el ganador en lazo cerrado (**`Adaptativo + Random Forest`**), y los descomponemos explícitamente en dos capas:
1. **Capa 1, Regla adaptativa sola (`Adaptativo sin ML` vs. `Tiempo Fijo`):** cuánto se ahorra simplemente cambiando el ciclo fijo de `90 s` por nuestra regla proporcional reactiva.
2. **Capa 2, Aporte adicional puro del Machine Learning (`Adaptativo + Random Forest` vs. `Adaptativo sin ML`):** cuánto beneficio **extra** se gana exclusivamente por predecir la carga UCP 15 minutos antes, usando **exactamente los mismos sensores y con `S/ 0` de inversión en hardware adicional**.

Para valorizar el ahorro en **soles peruanos (S/)** mantenemos parámetros **conservadores** para Lima Metropolitana:
- **Ocupación promedio:** `1.50 personas/vehículo` (conservador dada la alta participación de buses del Corredor Rojo y transporte público en Javier Prado y Aviación).
- **Valor social del tiempo:** `S/ 10.00 por hora-persona ahorrada` (por debajo de valores urbanos habituales para evitar sobrestimaciones).
- **Precio del combustible:** `S/ 4.50 por litro` (referencia prudente equivalente a `~S/ 17.00` por galón en Lima).
""")

    code(r"""
# Tabla 9: Ahorro ambiental y beneficio económico diario (13.5 h) por escenario: Total del sistema vs. Aporte puro del ML
tabla9 = pd.DataFrame({
    "Escenario (13.5 h)": df_imp["Escenario"],
    "Días/año": df_imp["Dias_anio"],
    "Veh./día": df_imp["Vehiculos_dia"],
    "Horas-pers. ahorradas (Total / ML)": [
        f"{t:.1f} h ({m:.1f} ML)" for t, m in zip(df_imp["Horas_pers_dia_tot"], df_imp["Horas_pers_dia_ml"])
    ],
    "CO2 evitado/día (Total / ML)": [
        f"{t:.0f} kg ({m:.0f} ML)" for t, m in zip(df_imp["CO2_kg_dia_tot"], df_imp["CO2_kg_dia_ml"])
    ],
    "Combustible/día (Total / ML)": [
        f"{t:.0f} L ({m:.0f} ML)" for t, m in zip(df_imp["Comb_L_dia_tot"], df_imp["Comb_L_dia_ml"])
    ],
    "Beneficio total (S/ / día)": [f"S/ {v:,.0f}" for v in df_imp["Soles_dia_tot"]],
    "Aporte puro ML (S/ / día)": [f"S/ {v:,.0f}" for v in df_imp["Soles_dia_ml"]],
    "% del beneficio por ML": [f"{m / t * 100:.1f}%" for m, t in zip(df_imp["Soles_dia_ml"], df_imp["Soles_dia_tot"])],
})

print("Tabla 9. Ahorro diario (jornada de 13.5 h) por escenario: Sistema completo (Random Forest vs. Fijo) y Aporte puro del ML (RF vs. Sin ML)")
display(tabla9)

# Tabla 10: Descomposición anual ponderada (365 días = 315 cotidianos + 50 atípicos)
tabla10 = df_desc.copy()
tabla10["Horas-persona / año"] = tabla10["Horas-persona / año"].map(lambda v: f"{v:,.0f}")
tabla10["CO2 evitado (t / año)"] = tabla10["CO2 evitado (t / año)"].map(lambda v: f"{v:,.1f} t")
tabla10["Combustible (L / año)"] = tabla10["Combustible (L / año)"].map(lambda v: f"{v:,.0f} L")
tabla10["Beneficio económico (S/ / año)"] = tabla10["Beneficio económico (S/ / año)"].map(lambda v: f"S/ {v:,.0f}")
tabla10["Participación (%)"] = tabla10["Participación (%)"].map(lambda v: f"{v:.1f}%")

# Prueba pareada global de CO2 (Random Forest vs. Sin ML en las 18 jornadas)
piv_co2_g = df_eval.pivot(index=["escenario", "semilla"], columns="protocolo", values="co2_kg")
_, p_co2_ml = stats.ttest_rel(piv_co2_g["sin_ml"], piv_co2_g["ml_rf"])

print("\nTabla 10. Descomposición anual del impacto (365 días en San Borja): Regla adaptativa sola vs. Aporte puro del Machine Learning")
display(tabla10)
print(f"Prueba pareada global de ahorro de CO2 (Random Forest vs. Adaptativo sin ML, 18 jornadas): p = {p_co2_ml:.4f}")
""")

    code(r"""
# Figura 10: (A) Beneficio económico diario apilado (Regla sola vs. ML) por escenario | (B) Descomposición anual de CO2 y S/
fig, axes = plt.subplots(1, 2, figsize=(14.6, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

# Panel A: Beneficio diario por escenario (S/ / día de 13.5 h), apilando Regla Adaptativa vs. Aporte puro ML
df_p10 = df_imp.iloc[::-1].reset_index(drop=True)
y10 = np.arange(len(df_p10))
regla_dia = df_p10["Soles_dia_tot"] - df_p10["Soles_dia_ml"]
ml_dia = df_p10["Soles_dia_ml"]

axes[0].barh(y10, regla_dia, height=0.58, color="#5b84b1", edgecolor="#333333", lw=0.5,
             label="1. Regla adaptativa sola (Sin ML vs. Fijo)")
axes[0].barh(y10, ml_dia, left=regla_dia, height=0.58, color="#1b7837", edgecolor="#333333", lw=0.5,
             label="2. Aporte adicional puro del ML (Random Forest vs. Sin ML)")

for i, (tot, ml_v) in enumerate(zip(df_p10["Soles_dia_tot"], ml_dia)):
    pct_ml = ml_v / tot * 100.0
    axes[0].text(tot + 38, i, f"S/ {tot:,.0f}  ({pct_ml:.0f}% ML)", va="center",
                 fontsize=8.3, fontweight="bold", color="#222222")

axes[0].set_yticks(y10)
axes[0].set_yticklabels([ETIQUETAS_CORTAS_ESC[e].replace("\n", " ") for e in df_p10["escenario_cod"]], fontsize=8.4)
axes[0].set_xlim(0, df_p10["Soles_dia_tot"].max() * 1.46)
axes[0].set_xlabel("Beneficio económico estimado por jornada de 13.5 h (S/)")
axes[0].set_title("A. Beneficio diario por escenario: cuánto aporta la regla y cuánto el ML", fontweight="bold", fontsize=9.8)
axes[0].legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)
axes[0].grid(axis="x", ls=":", alpha=0.45)

# Panel B: Descomposición anual (365 días) en CO2 evitado (t/año) y Beneficio económico (miles S/ / año)
co2_regla = float(df_desc.loc[0, "CO2 evitado (t / año)"])
co2_ml = float(df_desc.loc[1, "CO2 evitado (t / año)"])
sol_regla_k = float(df_desc.loc[0, "Beneficio económico (S/ / año)"]) / 1000.0
sol_ml_k = float(df_desc.loc[1, "Beneficio económico (S/ / año)"]) / 1000.0

ax_l = axes[1]
ax_r = ax_l.twinx()
w_b = 0.44

# Barra izquierda: CO2 evitado (t/año)
ax_l.bar(0, co2_regla, width=w_b, color="#5b84b1", edgecolor="#333333", lw=0.6)
ax_l.bar(0, co2_ml, bottom=co2_regla, width=w_b, color="#1b7837", edgecolor="#333333", lw=0.6)
ax_l.text(0, co2_regla / 2, f"Regla sola\n{co2_regla:.1f} t\n(51.2%)", ha="center", va="center",
          color="white", fontweight="bold", fontsize=8.4)
ax_l.text(0, co2_regla + co2_ml / 2, f"Puro ML\n+{co2_ml:.1f} t\n(48.8%)", ha="center", va="center",
          color="white", fontweight="bold", fontsize=8.4)
ax_l.text(0, co2_regla + co2_ml + 5, f"Total: {co2_regla + co2_ml:.1f} t/año", ha="center",
          fontweight="bold", fontsize=8.8, color="#1b7837")

# Barra derecha: Beneficio económico (miles S/ / año)
ax_r.bar(1, sol_regla_k, width=w_b, color="#5b84b1", edgecolor="#333333", lw=0.6)
ax_r.bar(1, sol_ml_k, bottom=sol_regla_k, width=w_b, color="#1b7837", edgecolor="#333333", lw=0.6)
ax_r.text(1, sol_regla_k / 2, f"Regla sola\nS/ {sol_regla_k:.0f} mil\n(61.1%)", ha="center", va="center",
          color="white", fontweight="bold", fontsize=8.4)
ax_r.text(1, sol_regla_k + sol_ml_k / 2, f"Puro ML\n+S/ {sol_ml_k:.0f} mil\n(38.9%)", ha="center", va="center",
          color="white", fontweight="bold", fontsize=8.4)
ax_r.text(1, sol_regla_k + sol_ml_k + 18, f"Total: S/ {sol_regla_k + sol_ml_k:.1f} mil/año", ha="center",
          fontweight="bold", fontsize=8.8, color="#1b7837")

ax_l.set_xticks([0, 1])
ax_l.set_xticklabels(["Emisiones CO2 evitadas\n(toneladas / año)", "Beneficio económico\n(miles de S/ / año)"], fontsize=8.6)
ax_l.set_xlim(-0.55, 1.55)
ax_l.set_ylim(0, (co2_regla + co2_ml) * 1.22)
ax_r.set_ylim(0, (sol_regla_k + sol_ml_k) * 1.22)
ax_l.set_ylabel("Toneladas de CO2 evitadas / año", color="#333333")
ax_r.set_ylabel("Miles de soles (S/) ahorrados / año", color="#333333")
ax_l.set_title("B. Proyección anual (365 días): el ML casi duplica el ahorro de CO2", fontweight="bold", fontsize=9.8)

fig.suptitle("Figura 10. Justificación económica y ambiental: Regla adaptativa sola vs. Aporte adicional puro del Machine Learning",
             fontsize=11.3, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**¿Se justifica implementar *Machine Learning* además de la regla adaptativa? (Tablas 9 y 10, Figura 10):**

Los resultados de la descomposición anual responden esta pregunta con total claridad:
1. **Ahorro total en una sola intersección (`Random Forest` vs. `Tiempo Fijo`):** A lo largo de un año operativo (`365 días`), el sistema completo ahorra **`30,190 horas-persona`**, evita **`195.8 toneladas de CO₂`**, reduce el consumo en **`83,018 litros de combustible`** y genera un beneficio social y económico estimado de **`S/ 675,501 por año`**.
2. **Cuánto aporta exclusivamente el *Machine Learning* (`Random Forest` vs. `Adaptativo sin ML`):** Mientras la regla adaptativa reactiva por sí sola captura el `61.1%` del beneficio económico (`S/ 412,398/año` y `100.2 t CO₂`), **sumar la predicción de `Random Forest` a 15 minutos agrega por cuenta propia `8,072 horas-persona`, `95.6 toneladas extra de CO₂`, `40,549 litros de combustible` y `S/ 263,103 adicionales cada año`**. Eso equivale al **`38.9%` del beneficio económico total** y al **`48.8%` de todo el ahorro de combustible y $\text{CO}_2$** (`p = 0.0018` en prueba pareada de $\text{CO}_2$ sobre las 18 jornadas).
3. **Por qué el ML aporta casi la mitad del ahorro ambiental aunque su participación en horas de espera sea del `26.7%`:** La Figura 10A explica el mecanismo físico. En *Demanda Baja* la regla adaptativa sola hace casi todo el trabajo (`97.2%` del ahorro) acortando ciclos en tráfico liviano, donde los motores casi no queman combustible extra. En cambio, en los días que realmente saturan San Borja (**`Día Hábil Base`: `40.4%` del ahorro proviene del ML**, **`Evento Masivo`: `47.3%`**, y **`Demanda Alta`: `61.2%`**), reaccionar con 15 minutos de retraso (`Sin ML`) deja formarse olas de frenado y arranque brusco (en *Evento Masivo*, `Sin ML` incluso llega a emitir `+16.5 kg` más de $\text{CO}_2$ que el semáforo fijo). Anticipar esas olas con `Random Forest` suaviza el flujo, evita arranques pesados de autos y buses y **casi duplica el beneficio ambiental con `S/ 0` en sensores adicionales**.

---

### 6.4. Conclusiones, Limitaciones y Trabajo Futuro

#### Conclusiones (contrastadas con los Objetivos Específicos)
1. **Reconstrucción continua del cruce en SUMO (OE1):** A partir de los aforos oficiales de la Municipalidad de San Borja (jueves 18 de diciembre de 2025), se reconstruyó una jornada continua realista de **`13.5 horas` (`06:30 a 20:00`)** preservando al `100%` los `72` registros oficiales e imputando suavemente los dos valles intermedios con **PCHIP**. La simulación calibrada de **Av. Javier Prado Este × Av. Aviación** reprodujo con fidelidad los paraderos del Corredor Rojo, las rampas del túnel y la operación actual de tiempos fijos (`42/42 s`), evidenciando esperas promedio desde `16.0 s` en días fluidos hasta `46.3 s` en días pesados.
2. **Predicción de carga UCP a 15 minutos con Machine Learning (OE2):** Siguiendo **CRISP-DM** sobre `24` jornadas simuladas (`324 horas`, `4,896` registros supervisados sin fuga de datos), los seis modelos evaluados superaron a la referencia de persistencia (`MAE = 24.83 UCP`). En la validación offline lideró **`HistGradientBoosting (LightGBM)`** (`MAE = 18.79 UCP`, `R² = 0.9366`, `MAPE = 6.54%`, y `MAE = 23.39 UCP` en los tres escenarios atípicos nunca vistos), seguido por **`Random Forest`** (`20.59 / 23.89 UCP`) y **`SVR (RBF)`** (`20.90 / 29.26 UCP`). La importancia por permutación confirmó que los modelos se apoyan en señales físicas reales (carga actual, sensor del tramo previo en Javier Prado y media móvil de 45 min) y no en memorizar la hora.
3. **Regla transparente de asignación de luz verde (OE3):** Se diseñó una regla matemática auditable de cuatro pasos que convierte las 4 predicciones de UCP en un ciclo dinámico de `52 a 94 s` (ciclos cortos en demanda baja y ciclos largos en saturación) y un reparto proporcional con mínimo obligatorio de `18 s` aplicado de forma sincronizada a ambos semáforos del puente (`J_IZQ` y `J_DER`). La verificación demostrativa en SUMO confirmó que la regla acorta los ciclos a `52 a 58 s` en días fluidos y cede hasta `+12 s` de ventaja a Javier Prado durante un desvío del túnel, sin provocar bloqueos.
4. **Validación en lazo cerrado y aporte real del Machine Learning (OE4):** En **90 simulaciones pareadas de jornada completa (`1,215 horas`, 5 protocolos × 6 escenarios × 3 semillas nuevas)**, se comprobó nuestra hipótesis metodológica: aunque `LightGBM` ganó en MAE offline, **`Adaptativo + Random Forest`** resultó ser el **ganador global en SUMO** (`-12.33%` de espera ponderada anual frente al tiempo fijo, `29.35 → 25.73 s`, `p < 0.001`), siendo el **único modelo ML que supera a `Adaptativo sin ML` en los 6 escenarios (`6/6`, `16/18` jornadas ganadas, `p = 0.0006`)**. En un año operativo (`365 días`), el sistema completo ahorra **`30,190 horas-persona`**, **`195.8 toneladas de CO₂`**, **`83,018 litros de combustible`** y **`S/ 675,501/año`** en una sola intersección; de ese total, **`S/ 263,103/año` (`38.9%`)** y **`95.6 toneladas de CO₂` (`48.8%`)** corresponden exclusivamente al aporte predictivo del *Machine Learning* sin requerir ningún sensor adicional.

#### Limitaciones honestas del estudio
- **Aforo base de una sola jornada oficial:** Los escenarios de demanda baja, alta y las tres contingencias atípicas fueron construidos mediante perturbaciones urbanas realistas sobre el jueves oficial de diciembre de 2025, al no disponer de series públicas multimes de la municipalidad.
- **Disciplina vehicular idealizada en simulación:** SUMO asume respeto estricto de las luces y del área de cruce (sin bloqueo voluntario de la "caja amarilla" ni estacionamiento informal fuera de paradero), por lo que un despliegue en campo requeriría mantener fiscalización básica en la intersección.
- **Evaluación sobre 3 semillas por escenario debido al costo computacional de las jornadas completas:** Simular `90` jornadas continuas de `13.5 horas` (~5 millones de vehículos) ofrece resultados muy estables y diferencias globales altamente significativas (`p < 0.001`), aunque en escenarios individuales de alta varianza como *Sobrecarga de Buses* un mayor número de semillas (p. ej., `10`) permitiría afinar aún más la potencia estadística por escenario.
- **Intersección aislada:** Se optimizaron los dos cruces acoplados de *Javier Prado × Aviación*, pero sin coordinación de "onda verde" con semáforos vecinos (como *Av. San Luis* o *Av. Guardia Civil*).

#### Trabajo futuro
- Extender la arquitectura predictiva y el controlador proporcional a un **corredor coordinado** de 3 a 4 intersecciones consecutivas sobre el eje Av. Javier Prado Este y Av. Aviación.
- Reentrenar el modelo **`Random Forest`** (y evaluar un ensamble híbrido `Random Forest + LightGBM`) utilizando conteos reales de múltiples semanas capturados mediante cámaras de visión por computadora instaladas en San Borja.
- Incorporar señales de prioridad al transporte público para otorgar pequeñas extensiones de verde cuando un bus del Corredor Rojo termina el embarque en Estación La Cultura o La Rambla.
""")

    # =========================================================================
    # SECCIÓN 7: REFERENCIAS BIBLIOGRÁFICAS
    # =========================================================================
    md(r"""
## 7. Referencias Bibliográficas

- Asociación de Concesionarios y Transportistas Urbanos [ACTU]. (2026). *Evaluación de velocidades operacionales del Corredor Rojo en el eje Av. Javier Prado*. Lima, Perú.
- Autoridad de Transporte Urbano para Lima y Callao [ATU]. (2026). *Reportes de operación y fortalecimiento del Corredor Rojo (Servicios 201, 203, 204, 206 y 209) y acciones de fiscalización en el eje Javier Prado – San Borja*. Ministerio de Transportes y Comunicaciones.
- Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.
- Flores González, L., Santa María Dávila, E., Valero Camarena, Y., & Montenegro Sono, W. (2018). Análisis del comportamiento del flujo vehicular y nivel de servicio de la Av. Javier Prado – Lima, Perú (Tramo Av. Aviación – Vía de Evitamiento). *Proceedings of the 16th LACCEI International Multi-Conference for Engineering, Education, and Technology*.
- Lopez, P. A., Behrisch, M., Bieker-Walz, L., Erdmann, J., Flötteröd, Y.-P., Hilbrich, R., Lücken, L., Rummel, J., Wagner, P., & Wießner, E. (2018). Microscopic traffic simulation using SUMO. *21st International Conference on Intelligent Transportation Systems (ITSC)*, IEEE, 2575–2582.
- Municipalidad Distrital de San Borja & Instituto Metropolitano de Planificación [IMP–MML]. (2026). *Plan Específico "Javier Prado – San Borja": Memoria Descriptiva y Anexo 2 – Volúmenes Vehiculares (Estudio de Movilidad Urbana, aforos del 18 de diciembre de 2025)*. Lima, Perú.
- Transportation Research Board [TRB]. (2022). *Highway Capacity Manual: A Guide for Multimodal Mobility Analysis* (7th ed.). National Academies of Sciences, Engineering, and Medicine.
""")

    nb.cells = celdas
    out_path = Path(__file__).resolve().parents[1] / "notebooks" / "Informe_Final_Proyecto_ML_Trafico.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Informe Final Notebook generado: {out_path}")


if __name__ == "__main__":
    construir_informe()
