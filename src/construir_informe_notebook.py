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
# TRABAJO DE INVESTIGACIÓN — INFORME FINAL

## 1. Título del Proyecto

**Sistema Inteligente de Predicción de Congestión Vehicular y Optimización Adaptativa de Tiempos Semafóricos Ponderada por Tipo Vehicular en la Intersección Av. Javier Prado Este × Av. Aviación (San Borja) mediante Machine Learning**

---

| Campo | Detalle |
| :--- | :--- |
| **Ámbito geográfico** | Distrito de San Borja, Lima Metropolitana — Intersección Av. Javier Prado Este × Av. Aviación (nodo Estación La Cultura / La Rambla / Gran Teatro Nacional) |
| **Enfoque metodológico** | CRISP-DM (*Cross-Industry Standard Process for Data Mining*) con despliegue en microsimulación vehicular (Eclipse SUMO + TraCI) |
| **Alcance completado** | **Fases 1–4 completadas:** (1) Línea base oficial calibrada en SUMO, (2) 5 modelos predictivos de *Machine Learning* (ganador **SVR**, `R² = 0.902`), (3) Control semafórico adaptativo ponderado por UCP y (4) Evaluación pareada con 10 semillas por escenario (`120` simulaciones) con pruebas estadísticas, ahorro de $\text{CO}_2$ y valorización económica en S/. |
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
4. **Por qué generaliza sin memorizar el reloj:** Como se observa en la **Figura 4B**, `HistGradientBoosting` apoya sus decisiones sobre todo en la **carga UCP actual** (`+36.2 UCP`), el **sensor del tramo previo antes del cruce en Javier Prado (aguas arriba)** (`+8.7 UCP`, que ve llegar las olas de vehículos unas cuadras antes de que toquen el semáforo) y el **promedio móvil de los últimos 45 min** (`+7.9 UCP`), usando la hora del día (`+4.9` y `+2.2 UCP`) solo como apoyo complementario. Con este resultado, `HistGradientBoosting` queda elegido como el predictor principal, y en la evaluación final dentro de SUMO llevaremos al **Top 3** (`HistGradientBoosting`, `Random Forest` y `SVR`) para contrastarlos frente a una regla adaptativa sin *Machine Learning* y al semáforo de tiempo fijo.

---

### 5.4. Diseño y Fundamentación del Control Semafórico Adaptativo

Predecir cuántos vehículos llegarán en los próximos 5 minutos es solo la mitad de la solución: el modelo **SVR** nos entrega cuatro números (la carga UCP esperada en cada acceso), pero todavía hace falta una **regla de decisión clara** que traduzca esas predicciones en **segundos concretos de luz verde** sin generar bloqueos ni cambios peligrosos.

#### 5.4.1. ¿Cómo funciona el cruce actual y por qué desperdicia tiempo?

La intersección está compuesta por **dos semáforos acoplados** (el del lado **Teatro Nacional** y el del lado **La Rambla**), unidos por el puente de `120 metros` de Av. Aviación. Ambos operan en **dos fases**:
- **Fase 1:** Luz verde para **Av. Aviación** (ambos sentidos) y rojo para Javier Prado.
- **Fase 2:** Luz verde para **Av. Javier Prado** (ambos sentidos) y rojo para Aviación.

Actualmente, el semáforo de tiempo fijo usa siempre un **ciclo rígido de `90 segundos`** (`42 s` de verde para Aviación + `3 s` de amarillo + `42 s` de verde para Javier Prado + `3 s` de amarillo). Ese esquema fijo falla en dos extremos: cuando hay poco tráfico obliga a esperar `42 s` frente a calles casi vacías, y cuando una avenida recibe una ola fuerte (como tarde–noche hacia La Rambla o un desvío del túnel) sigue repartiendo exactamente la mitad del tiempo a la avenida menos cargada.

#### 5.4.2. Construcción paso a paso de la regla de asignación dinámica

Nuestra regla adaptativa (implementada en [`src/controlador_adaptativo.py`](../src/controlador_adaptativo.py)) actualiza los semáforos cada 5 minutos siguiendo **cuatro criterios físicos fáciles de verificar**:

1. **Paso 1 — Demanda efectiva (Predicción SVR + Cola remanente):**  
   En ingeniería de tránsito ocurre un fenómeno importante: cuando una avenida se satura, el número de carros que logra cruzar el sensor se estanca aunque haya una fila larga esperando atrás. Si el semáforo mirara *solo* el flujo predicho, podría creer erróneamente que la calle saturada necesita menos verde. Por eso definimos la **demanda efectiva** de cada acceso sumando la predicción del SVR ($\hat{L}_{i, t+5\text{ min}}$) más la cola promedio detenida a lo largo de los `500 m` de aproximación ($Q_{i,t}$):
   $$D_i = \hat{L}_{i, t+5\text{ min}} + k_q \cdot Q_{i,t} \qquad (k_q = 6\text{ UCP por vehículo en cola})$$
   Luego tomamos la dirección más exigida de cada eje: $D_{\text{JP}} = \max(D_{\text{JP E}\to\text{O}},\, D_{\text{JP O}\to\text{E}})$ y $D_{\text{Avi}} = \max(D_{\text{Avi O}\to\text{E}},\, D_{\text{Avi E}\to\text{O}})$, pues la fase verde debe alcanzar para despejar la dirección más cargada de esa avenida.

2. **Paso 2 — Sincronización obligatoria del puente:**  
   Ambos semáforos (**Teatro Nacional** y **La Rambla**) reciben **exactamente el mismo ciclo $C$ y las mismas duraciones de luz verde**. En nuestras pruebas iniciales comprobamos que si un cruce recibe más verde que el otro sobre Av. Aviación, inyecta más vehículos al puente de `120 m` de los que el segundo cruce puede desalojar, provocando que el puente se llene y frene a ambas avenidas.

3. **Paso 3 — Ciclo adaptativo según el nivel de tráfico ($C \in [52\text{ s},\, 94\text{ s}]$):**  
   - **Tráfico fluido o moderado** (carga total predicha $\le 580\text{ UCP}$ y colas $< 20$ vehículos): el ciclo se acorta suavemente entre **`52 s` y `72 s`**, haciendo rotar el semáforo más rápido y reduciendo drásticamente las esperas en rojo frente a pistas despejadas.
   - **Tráfico saturado** (carga alta o colas $\ge 20$ vehículos): el ciclo se amplía progresivamente entre **`72 s` y `94 s`** para perder menos porcentaje del tiempo en cambios de amarillo (`6 s` fijos por ciclo) y dar margen a que los buses salgan de los paraderos.

4. **Paso 4 — Reparto proporcional con mínimo de seguridad y cambio limpio:**  
   Descontando los `6 s` de amarillo ($G_{\text{total}} = C - 6$), el tiempo verde útil se reparte en proporción directa a la demanda efectiva de cada eje, respetando siempre un **mínimo de seguridad de `18 s`** por fase (para el cruce peatonal y evitar que una avenida quede bloqueada):
   $$g_{\text{JP}} = \text{acotar}\!\left(G_{\text{total}} \cdot \frac{D_{\text{JP}}}{D_{\text{JP}} + D_{\text{Avi}}},\; 18,\; G_{\text{total}} - 18\right), \qquad g_{\text{Avi}} = G_{\text{total}} - g_{\text{JP}}$$
   Finalmente, el nuevo plan **nunca corta una luz verde a la mitad**: se aplica en el instante exacto en que concluye el ciclo vigente (al finalizar el amarillo).

> **Ejemplo numérico paso a paso (Desvío del Túnel a las 07:45):**  
> Supongamos que el modelo SVR + colas estima una demanda efectiva de $D_{\text{JP}} = 240\text{ UCP}$ en Javier Prado y $D_{\text{Avi}} = 180\text{ UCP}$ en Av. Aviación, con un ciclo asignado de $C = 76\text{ s}$.  
> 1) Verde útil disponible: $G_{\text{total}} = 76 - 6 = 70\text{ s}$.  
> 2) Proporción para Javier Prado: $240 / (240 + 180) = 57.1\%$.  
> 3) Asignación final: $g_{\text{JP}} = 70 \times 0.571 = \mathbf{40\text{ s}}$ y $g_{\text{Avi}} = 70 - 40 = \mathbf{30\text{ s}}$ (ambos cumplen $g \ge 18\text{ s}$). Así, Javier Prado recibe `10 s` más de prioridad que Aviación en un ciclo más ágil que el fijo de `90 s`.

#### 5.4.3. Verificación del comportamiento dinámico en SUMO

La **Tabla 5** y la **Figura 5** muestran cómo la regla descrita ajusta automáticamente el ciclo y el reparto de luz verde durante dos situaciones opuestas —un **mediodía fluido** frente a un **desvío inesperado del túnel de Javier Prado**— comparadas con el semáforo tradicional de `42 s` fijos.
""")

    code(r"""
# Tabla 5 y Figura 5: Muestra real de cómo la regla adaptativa ajusta el ciclo y el verde cada 5 min
csv_log_ctrl = RAIZ / "data" / "log_control_adaptativo_muestra.csv"
df_log_ctrl = pd.read_csv(csv_log_ctrl)

# Tabla 5: 6 decisiones reales del controlador durante el Desvío del Túnel (una cada 25 min)
log_tunel = df_log_ctrl[df_log_ctrl["escenario"] == "Estres_Tunel"].reset_index(drop=True)
muestra_ctrl = log_tunel.iloc[[2, 8, 13, 18, 23, 29]][[
    "hora_reloj", "pred_jp_baja", "pred_avi_der", "ciclo_s", "j_izq_verde_jp", "j_izq_verde_avi"
]].rename(columns={
    "hora_reloj": "Hora",
    "pred_jp_baja": "SVR Javier Prado E→O (UCP)",
    "pred_avi_der": "SVR Aviación E→O (UCP)",
    "ciclo_s": "Ciclo asignado (s)",
    "j_izq_verde_jp": "Verde Javier Prado (s)",
    "j_izq_verde_avi": "Verde Aviación (s)",
})
print("Tabla 5. Ejemplo de decisiones del semáforo adaptativo (SVR) durante el Desvío del Túnel")
muestra_ctrl
""")

    code(r"""
# Figura 5: Adaptación del verde y del ciclo en tráfico fluido vs. desvío del túnel
log_baja = df_log_ctrl[df_log_ctrl["escenario"] == "Demanda_Baja"].reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.1), sharey=True)

# Panel A: Escenario Demanda Baja (ciclo corto y ágil)
idx_b = np.arange(len(log_baja))
axes[0].axhline(42, color="#777777", ls=":", lw=1.5, label="Semáforo fijo actual (42 s)")
axes[0].plot(idx_b, log_baja["j_izq_verde_jp"], "-o", color="#e15759", lw=1.8, ms=3.2, label="Verde adaptativo: Javier Prado")
axes[0].plot(idx_b, log_baja["j_izq_verde_avi"], "-s", color="#4e79a7", lw=1.8, ms=3.0, label="Verde adaptativo: Av. Aviación")
axes[0].set_xticks(idx_b[::6])
axes[0].set_xticklabels(log_baja["hora_reloj"].values[::6], fontsize=8.5)
axes[0].set_xlabel("Hora del día (Mediodía — Demanda Baja)")
axes[0].set_ylabel("Duración de luz verde por fase (segundos)")
axes[0].set_ylim(14, 52)
axes[0].set_title("A. Tráfico fluido: acorta el verde (~24 s) y evita esperas muertas", fontweight="bold")
axes[0].legend(fontsize=8, loc="upper right", frameon=True)

# Panel B: Escenario Desvío del Túnel (prioriza Javier Prado durante el incidente)
idx_t = np.arange(len(log_tunel))
axes[1].axvspan(9, 27, color="#ffebcc", alpha=0.75, label="Desvío del túnel activo (07:15–08:45)")
axes[1].axhline(42, color="#777777", ls=":", lw=1.5, label="Semáforo fijo actual (42 s)")
axes[1].plot(idx_t, log_tunel["j_izq_verde_jp"], "-o", color="#e15759", lw=1.8, ms=3.2, label="Verde adaptativo: Javier Prado")
axes[1].plot(idx_t, log_tunel["j_izq_verde_avi"], "-s", color="#4e79a7", lw=1.8, ms=3.0, label="Verde adaptativo: Av. Aviación")
axes[1].set_xticks(idx_t[::6])
axes[1].set_xticklabels(log_tunel["hora_reloj"].values[::6], fontsize=8.5)
axes[1].set_xlabel("Hora del día (Mañana — Desvío del Túnel)")
axes[1].set_title("B. Incidente en el túnel: prioriza Javier Prado sobre Aviación", fontweight="bold")
axes[1].legend(fontsize=7.8, loc="lower right", frameon=True)

fig.suptitle("Figura 5. Comportamiento en vivo de la regla de asignación dinámica frente al semáforo fijo",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    # =========================================================================
    # SECCIÓN 6: RESULTADOS E IMPACTO
    # =========================================================================
    md(r"""
## 6. Resultados e Impacto

### 6.1. Resultados de la Línea Base (Semáforo Actual de Tiempo Fijo)

La **Tabla 6** y la **Figura 6** resumen el desempeño actual del cruce bajo tiempos fijos (`42 s` de verde por fase). Estos valores serán nuestra referencia directa para medir en qué porcentaje logramos reducir los tiempos de espera y las emisiones cuando comparemos ambos sistemas sobre 10 corridas pareadas.
""")

    code(r"""
# Tabla 6: Indicadores consolidados de la Línea Base (Semáforo Tiempo Fijo — Jueves)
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
    .reindex(["manana", "mediodia", "tarde_noche"])
    .round(1)
    .rename(columns={
        "vehiculos": "Vehículos simulados",
        "espera_media_s": "Espera promedio (s)",
        "espera_p95_s": "Espera alta P95 (s)",
        "demora_media_s": "Tiempo perdido prom. (s)",
        "CO2_total_kg": "Emisiones CO2 (kg)",
        "combustible_L": "Combustible (L)",
    })
)
resumen_base.index = ["Mañana (06:30–09:30)", "Mediodía (12:00–15:00)", "Tarde–Noche (17:00–20:00)"]

print("Tabla 6. Desempeño de referencia de la Línea Base (Semáforo Tiempo Fijo — Jueves)")
resumen_base
""")

    code(r"""
# Figura 6: Espera promedio y tiempo perdido por vehículo en la Línea Base
fig, ax = plt.subplots(figsize=(8.8, 4.0))
etiquetas_b = ["Mañana\n(06:30–09:30)", "Mediodía\n(12:00–15:00)", "Tarde–Noche\n(17:00–20:00)"]
x = np.arange(3)
w = 0.34

b1 = ax.bar(x - w / 2, resumen_base["Espera promedio (s)"], width=w, label="Espera promedio detenido (s)", color="#4e79a7")
b2 = ax.bar(x + w / 2, resumen_base["Tiempo perdido prom. (s)"], width=w, label="Tiempo perdido total (s)", color="#e15759")
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
            f"{bar.get_height():.1f} s", ha="center", fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(etiquetas_b)
ax.set_ylabel("Segundos por vehículo")
ax.set_ylim(0, resumen_base["Tiempo perdido prom. (s)"].max() * 1.2)
ax.set_title("Figura 6. Tiempo de espera y demora por vehículo en la Línea Base (Tiempo Fijo)", fontweight="bold")
ax.legend(frameon=True, fontsize=8.5)
plt.tight_layout()
plt.show()
""")

    md(r"""
### 6.2. Comparativa Final: Semáforo de Tiempo Fijo vs. Semáforo Adaptativo ML (SVR)

#### 6.2.1. Diseño experimental pareado y resultados estadísticos (10 semillas por escenario)

Para garantizar una comparación justa y evitar que una corrida sea "más fácil" que otra por pura casualidad, aplicamos un **experimento pareado** sobre **10 semillas aleatorias nuevas nunca vistas** durante el entrenamiento ni la selección de modelos (semillas `301` a `310`), cubriendo los **6 escenarios operativos** (`120` simulaciones de 3 horas = `360 horas` simuladas en total):

- En cada par de corridas con la misma semilla, llegan **exactamente los mismos vehículos** (autos, buses, camiones y motos) en el mismo segundo exacto; lo único que cambia es quién controla los semáforos: el **Tiempo Fijo actual (`42/42 s`)** frente a nuestro **Semáforo Adaptativo ML (SVR)**.
- Para verificar que las mejoras no se deban al azar, aplicamos dos pruebas pareadas complementarias sobre las 10 semillas de cada escenario: la **prueba *t* de Student pareada** (paramétrica) y la **prueba de rangos con signo de Wilcoxon** (no paramétrica), con nivel de significancia $\alpha = 0.05$.
""")

    code(r"""
# Carga de evaluación pareada (120 simulaciones = 6 escenarios x 10 semillas x 2 controles)
from controlador_adaptativo import evaluar_escenarios_pareados
from analisis_impacto import construir_resumen_pareado, NOMBRES_CASOS

RECORRER_EVAL = False
csv_eval = RAIZ / "data" / "evaluacion_pareada_semaforo.csv"
csv_est = RAIZ / "data" / "resumen_estadistico_pareado.csv"
csv_imp = RAIZ / "data" / "resumen_impacto_economico.csv"

if RECORRER_EVAL or not csv_eval.exists():
    df_eval = evaluar_escenarios_pareados(
        DIR_SUMO, RAIZ / "models" / "mejor_modelo_ucp.joblib", RAIZ / "data",
        semillas=list(range(301, 311)), max_workers=6, reanudar=True
    )
else:
    df_eval = pd.read_csv(csv_eval)

df_est, df_imp = construir_resumen_pareado(df_eval)
df_est.to_csv(csv_est, index=False, encoding="utf-8")
df_imp.to_csv(csv_imp, index=False, encoding="utf-8")

# Conteo de semillas con mejora por escenario (victorias sobre 10)
piv_sem = (
    df_eval.pivot(index=["escenario", "periodo", "semilla"], columns="modo_control", values="espera_media_s")
    .reset_index()
)
piv_sem["red_pct"] = (piv_sem["fijo"] - piv_sem["adaptativo_ml"]) / piv_sem["fijo"] * 100.0
piv_sem["gano"] = piv_sem["fijo"] > piv_sem["adaptativo_ml"]
victorias_map = piv_sem.groupby(["escenario", "periodo"])["gano"].sum().to_dict()

def _fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

tabla7 = pd.DataFrame({
    "Escenario": df_est["Escenario"],
    "Espera Fijo (s)": [f"{m:.1f} ± {s:.1f}" for m, s in zip(df_est["Espera Fijo (s)"], df_est["DE Fijo (s)"])],
    "Espera SVR (s)": [f"{m:.1f} ± {s:.1f}" for m, s in zip(df_est["Espera SVR (s)"], df_est["DE SVR (s)"])],
    "Reducción Espera": [f"-{v:.1f}%" for v in df_est["Reducción Espera (%)"]],
    "Reducción Demora": [f"-{v:.1f}%" for v in df_est["Reducción Demora (%)"]],
    "P95 (Fijo → SVR)": [f"{a:.0f} → {b:.0f} s" for a, b in zip(df_est["Espera P95 Fijo (s)"], df_est["Espera P95 SVR (s)"])],
    "p (t-test)": [_fmt_p(p) for p in df_est["p_ttest"]],
    "p (Wilcoxon)": [_fmt_p(p) for p in df_est["p_wilcoxon"]],
    "Victorias (de 10)": [f"{victorias_map[(e, p)]}/10" for e, p in zip(df_est["escenario_cod"], df_est["periodo_cod"])],
})

print("Tabla 7. Comparación pareada Tiempo Fijo vs. Semáforo Adaptativo ML (SVR) — 10 semillas nuevas por escenario")
tabla7
""")

    code(r"""
# Figura 7: (A) Espera promedio Fijo vs. SVR con % de reducción | (B) Consistencia entre las 10 semillas pareadas
ETIQUETAS_CORTAS = {
    ("Demanda_Baja", "mediodia"):    "Demanda Baja\n(Mediodía fluido)",
    ("Estres_Tunel", "manana"):      "Desvío del Túnel\n(Estrés asimétrico)",
    ("Base_Jueves",  "tarde_noche"): "Día Hábil Base\n(Tarde–Noche)",
    ("Base_Jueves",  "manana"):      "Día Hábil Base\n(Mañana punta)",
    ("Demanda_Alta", "manana"):      "Demanda Alta\n(Saturación)",
    ("Estres_Buses", "manana"):      "Sobrecarga de Buses\n(Est. La Cultura)",
}

orden_fig7 = [
    ("Demanda_Baja", "mediodia"),
    ("Estres_Tunel", "manana"),
    ("Base_Jueves",  "tarde_noche"),
    ("Base_Jueves",  "manana"),
    ("Demanda_Alta", "manana"),
    ("Estres_Buses", "manana"),
]
df_ord = pd.DataFrame([
    df_est[(df_est["escenario_cod"] == e) & (df_est["periodo_cod"] == p)].iloc[0]
    for e, p in orden_fig7
]).iloc[::-1].reset_index(drop=True)

etqs = [ETIQUETAS_CORTAS[(e, p)] for e, p in zip(df_ord["escenario_cod"], df_ord["periodo_cod"])]
y_pos = np.arange(len(df_ord))
h = 0.36

fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), sharey=True)

# Panel A: Espera promedio Tiempo Fijo vs. Semáforo Adaptativo SVR
b1 = axes[0].barh(y_pos + h / 2, df_ord["Espera Fijo (s)"], height=h, color="#8c96a0", label="Tiempo Fijo actual (42/42 s)")
b2 = axes[0].barh(y_pos - h / 2, df_ord["Espera SVR (s)"],  height=h, color="#2b8cbe", label="Semáforo Adaptativo ML (SVR)")

for i, row in df_ord.iterrows():
    xmax = max(row["Espera Fijo (s)"], row["Espera SVR (s)"])
    axes[0].text(xmax + 1.4, i, f"-{row['Reducción Espera (%)']:.1f}%", va="center",
                 fontsize=8.6, fontweight="bold", color="#1b7837")

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(etqs, fontsize=8.8)
axes[0].set_xlabel("Tiempo de espera promedio detenido (segundos / vehículo)")
axes[0].set_xlim(0, df_ord["Espera Fijo (s)"].max() * 1.24)
axes[0].set_title("A. Espera promedio por escenario (media de 10 semillas)", fontweight="bold")
axes[0].legend(fontsize=8.2, loc="upper right", frameon=True)

# Panel B: Distribución de % de mejora en las 10 semillas individuales (boxplot + puntos pareados)
datos_box = []
for e, p in zip(df_ord["escenario_cod"], df_ord["periodo_cod"]):
    vals = piv_sem[(piv_sem["escenario"] == e) & (piv_sem["periodo"] == p)]["red_pct"].values
    datos_box.append(vals)

axes[1].axvline(0, color="#c0392b", ls="--", lw=1.2, alpha=0.8, label="Sin cambio (0%)")
bp = axes[1].boxplot(datos_box, positions=y_pos, orientation="horizontal", widths=0.48, patch_artist=True,
                     showfliers=False, manage_ticks=False,
                     boxprops=dict(facecolor="#d9f0d3", edgecolor="#1b7837", lw=1.2),
                     medianprops=dict(color="#00441b", lw=1.8),
                     whiskerprops=dict(color="#1b7837", lw=1.1),
                     capprops=dict(color="#1b7837", lw=1.1))
for i, vals in enumerate(datos_box):
    jitter = np.linspace(-0.14, 0.14, len(vals))
    colores_pts = ["#1b7837" if v > 0 else "#c0392b" for v in vals]
    axes[1].scatter(vals, np.full_like(vals, i) + jitter, c=colores_pts, s=26, alpha=0.85, zorder=4)

axes[1].set_xlabel("Reducción de espera en cada semilla pareada (% — positivo = mejora)")
axes[1].set_title("B. Consistencia entre las 10 semillas nuevas (58/60 corridas ganadas)", fontweight="bold")
axes[1].legend(fontsize=8.2, loc="lower right", frameon=True)

fig.suptitle("Figura 7. Evaluación pareada Tiempo Fijo vs. Semáforo Adaptativo ML (SVR) en los 6 escenarios",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
**Interpretación de resultados por régimen operativo (Tabla 7 y Figura 7):**

El semáforo adaptativo basado en **SVR** supera al semáforo de tiempo fijo en **los 6 escenarios evaluados**, ganando en **58 de las 60 corridas pareadas (`96.7%`)** y alcanzando significancia estadística ($p < 0.05$ en la prueba *t* pareada) en todos los casos. Más importante aún, los números revelan **tres regímenes físicos muy claros**:

1. **Tráfico fluido o fuertemente desbalanceado — mayores reducciones (`-11.9%` a `-34.4%`):**
   - En **Demanda Baja (Mediodía fluido)** la espera baja en **`34.4%`** (`15.5 s → 10.1 s`, $p < 0.001$, `10/10` semillas) y el percentil 95 cae de `43 s` a `26 s`, porque el ciclo se acorta y elimina los largos tiempos muertos en rojo frente a pistas despejadas.
   - En el **Desvío del Túnel de Javier Prado** (escenario de estrés nunca visto en entrenamiento) la espera cae **`19.9%`** (`48.1 s → 38.6 s`, $p < 0.001$, `10/10` semillas) y la demora total se reduce **`21.1%`**, demostrando que el sistema detecta la ola asimétrica y transfiere verde hacia Javier Prado antes de que colapse.
   - En **Día Hábil Base — Tarde–Noche (La Rambla)** la espera se reduce **`11.9%`** (`24.9 s → 21.9 s`, $p < 0.001$, `10/10` semillas) al aprovechar el desbalance direccional propio de la salida laboral.

2. **Hora punta saturada y balanceada — mejoras acotadas pero consistentes (`-4.3%` a `-4.9%`):**
   - En **Mañana Base (`-4.9%`, `p = 0.010`, `9/10` semillas)** y **Demanda Alta (`-4.3%`, `p < 0.001`, `10/10` semillas)** ambas avenidas operan simultáneamente cerca de su capacidad física (`~50/50`). Cuando todas las pistas están igual de llenas, ningún algoritmo puede "crear" asfalto adicional; aun así, ajustar dinámicamente el ciclo hasta `94 s` y reaccionar a las colas logra ganancias limpias y repetibles sin empeorar ninguna avenida.

3. **Sobrecarga extrema de paraderos (`-3.1%`, `p = 0.034` en *t-test*, `p = 0.064` marginal en Wilcoxon):**
   - En **Sobrecarga de Buses (Estación La Cultura)** el controlador gana en **`9/10` semillas** (una sola semilla atípica registró un ligero aumento que llevó la prueba no paramétrica de Wilcoxon a `0.064`). La razón física es transparente: cuando los buses permanecen `~42 s` detenidos en paradero bloqueando el carril derecho, el cuello de botella ocurre en el embarque de pasajeros y no solo en el semáforo; aun así, la ponderación por **UCP ($\alpha_{\text{bus}} = 3.0$)** evita el colapso y reduce tanto la demora (`-3.7%`) como las emisiones.

#### 6.2.2. Impacto ambiental ($\text{CO}_2$, combustible) y beneficio económico estimado (S/)

Cada segundo que un vehículo pasa detenido con el motor encendido o arrancando repetidamente en cola consume combustible y emite $\text{CO}_2$ (calculados directamente por SUMO mediante el modelo físico de emisiones vehiculares). Para traducir los ahorros de tiempo y combustible a **soles peruanos (S/)** con total transparencia, aplicamos parámetros **conservadores** para Lima Metropolitana:
- **Ocupación promedio:** `1.50 personas/vehículo` (conservador considerando la alta presencia de buses del Corredor Rojo y transporte público en el cruce).
- **Valor social del tiempo:** `S/ 10.00 por hora-persona ahorrada` (criterio prudente por debajo del valor de referencia urbano habitual para no sobrestimar beneficios).
- **Precio de combustible:** `S/ 4.50 por litro` (equivalente aprox. a `S/ 17.00` por galón en Lima).
""")

    code(r"""
# Tabla 8: Impacto ambiental (CO2, combustible) y beneficio económico (S/) por franja de 3 h + Proyección anual
tabla8 = df_imp[[
    "Escenario", "Vehículos prom. (3 h)", "Horas-persona ahorradas (3 h)",
    "CO2 evitado (kg / 3 h)", "Reducción CO2 (%)",
    "Combustible ahorrado (L / 3 h)", "Ahorro tiempo (S/ / 3 h)",
    "Ahorro comb. (S/ / 3 h)", "Beneficio total (S/ / 3 h)"
]].copy()

# Proyección anual conservadora (250 días hábiles/año, solo 9 h diarias cotidianas: Mañana Base + Mediodía fluido + Tarde-Noche Base)
claves_dia = [("Base_Jueves", "manana"), ("Demanda_Baja", "mediodia"), ("Base_Jueves", "tarde_noche")]
sub_dia = pd.concat([
    df_imp[(df_imp["escenario_cod"] == e) & (df_imp["periodo_cod"] == p)] for e, p in claves_dia
])
hrs_anual = sub_dia["Horas-persona ahorradas (3 h)"].sum() * 250
co2_anual_t = sub_dia["CO2 evitado (kg / 3 h)"].sum() * 250 / 1000.0
comb_anual_L = sub_dia["Combustible ahorrado (L / 3 h)"].sum() * 250
soles_anual = sub_dia["Beneficio total (S/ / 3 h)"].sum() * 250

print("Tabla 8. Ahorro ambiental y beneficio económico promedio por franja de 3 horas (10 semillas pareadas)")
display(tabla8)
print(
    f"\nProyección anual conservadora (solo 250 días hábiles × 3 franjas cotidianas = 9 h/día, sin contar fines de semana ni incidentes):\n"
    f"  • Tiempo recuperado:       {hrs_anual:,.0f} horas-persona / año\n"
    f"  • Emisiones evitadas:      {co2_anual_t:,.1f} toneladas de CO2 / año\n"
    f"  • Combustible ahorrado:    {comb_anual_L:,.0f} litros / año\n"
    f"  • Beneficio económico:     S/ {soles_anual:,.0f} / año en una sola intersección"
)
""")

    code(r"""
# Figura 8: CO2 evitado (kg) y desglose del beneficio económico (S/) por franja de 3 horas
df_imp_ord = pd.DataFrame([
    df_imp[(df_imp["escenario_cod"] == e) & (df_imp["periodo_cod"] == p)].iloc[0]
    for e, p in orden_fig7
]).iloc[::-1].reset_index(drop=True)

etqs_8 = [ETIQUETAS_CORTAS[(e, p)] for e, p in zip(df_imp_ord["escenario_cod"], df_imp_ord["periodo_cod"])]
y8 = np.arange(len(df_imp_ord))

fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.7), sharey=True)

# Panel A: CO2 evitado (kg / 3 h)
bars_co2 = axes[0].barh(y8, df_imp_ord["CO2 evitado (kg / 3 h)"], color="#59a14f", height=0.58)
for bar, pct in zip(bars_co2, df_imp_ord["Reducción CO2 (%)"]):
    axes[0].text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                 f"{bar.get_width():.0f} kg (-{pct:.1f}%)", va="center", fontsize=8.3, fontweight="bold")
axes[0].set_yticks(y8)
axes[0].set_yticklabels(etqs_8, fontsize=8.8)
axes[0].set_xlabel("Emisiones de CO2 evitadas por franja de 3 horas (kg)")
axes[0].set_xlim(0, df_imp_ord["CO2 evitado (kg / 3 h)"].max() * 1.32)
axes[0].set_title("A. Reducción directa de emisiones de CO2", fontweight="bold")

# Panel B: Beneficio económico desglosado (Tiempo + Combustible en S/ / 3 h)
b_t = axes[1].barh(y8, df_imp_ord["Ahorro tiempo (S/ / 3 h)"], color="#4e79a7", height=0.58,
                   label="Valor del tiempo ahorrado (S/ 10/h-persona)")
b_c = axes[1].barh(y8, df_imp_ord["Ahorro comb. (S/ / 3 h)"], left=df_imp_ord["Ahorro tiempo (S/ / 3 h)"],
                   color="#f28e2b", height=0.58, label="Ahorro de combustible (S/ 4.50/L)")
for i, tot in enumerate(df_imp_ord["Beneficio total (S/ / 3 h)"]):
    axes[1].text(tot + 28, i, f"S/ {tot:,.0f}", va="center", fontsize=8.5, fontweight="bold")

axes[1].set_xlabel("Beneficio económico estimado por franja de 3 horas (S/)")
axes[1].set_xlim(0, df_imp_ord["Beneficio total (S/ / 3 h)"].max() * 1.24)
axes[1].set_title("B. Beneficio económico desglosado (S/ por franja de 3 h)", fontweight="bold")
axes[1].legend(fontsize=8.0, loc="lower right", frameon=True)

fig.suptitle("Figura 8. Impacto ambiental y valorización económica del semáforo adaptativo ML (SVR)",
             fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md(r"""
---

### 6.3. Conclusiones, Limitaciones y Trabajo Futuro

#### Conclusiones (contrastadas con los Objetivos Específicos)
1. **Línea base calibrada con datos oficiales (OE1):** Se construyó y validó en SUMO un gemelo microscópico de la intersección **Av. Javier Prado Este × Av. Aviación** a partir de los aforos reales de San Borja (diciembre 2025), reproduciendo la demanda oficial (`< 1%` de desviación) y calibrando los factores **UCP** ($\alpha_{\text{AU}}=1.0,\, \alpha_{\text{OM}}=3.0,\, \alpha_{\text{CA}}=2.5,\, \alpha_{\text{MTL}}=0.75$).
2. **Predicción a corto plazo con Machine Learning (OE2):** Bajo CRISP-DM (`7,656` registros supervisados sin fuga de datos), los cinco algoritmos del curso superaron a la referencia ingenua de *Persistencia* (`MAE = 14.38 UCP`). El ganador **SVR (RBF)** alcanzó **`MAE = 11.64 UCP`** y **`R² = 0.9024`** (`-19.1%` de error), manteniendo alta capacidad de respuesta en eventos nunca vistos (`R² = 0.774`) gracias a apoyarse en señales físicas reales (colas detenidas y flujo aproximándose aguas arriba).
3. **Regla transparente de asignación adaptativa (OE3):** Se formuló una regla auditable en 4 pasos (demanda efectiva SVR + colas, sincronización obligatoria del puente de `120 m`, ciclo adaptativo de `52–94 s` y reparto proporcional con mínimo de `18 s` aplicado al cierre limpio del ciclo), evitando bloqueos intermedios y garantizando seguridad peatonal.
4. **Impacto verificado frente al tiempo fijo (OE4):** En **120 simulaciones pareadas** (10 semillas nuevas × 6 escenarios), el semáforo adaptativo redujo significativamente el tiempo de espera en **todos los escenarios** (`p < 0.05`, **58/60 corridas ganadas**), logrando recortes desde **`-3.1%` a `-4.9%`** en saturación uniforme/paraderos hasta **`-11.9%`** en tarde–noche, **`-19.9%`** ante un desvío inesperado del túnel y **`-34.4%`** en demanda baja. En términos conservadores, solo en 9 horas cotidianas de días hábiles esto equivale a **~10,950 horas-persona**, **~53.5 toneladas de $\text{CO}_2$** y **~S/ 212,000 al año** ahorrados en una única intersección sin construir infraestructura nueva.

#### Limitaciones honestas del estudio
- **Aforo real de un día hábil base:** Los escenarios de demanda baja, alta y estrés fueron construidos con reglas urbanas plausibles a partir del jueves oficial, en ausencia de sensores permanentes de 7 días de la municipalidad.
- **Comportamiento vehicular idealizado:** SUMO modela maniobras disciplinadas (sin invasión voluntaria del crucero en rojo ni estacionamiento informal fuera de paradero), por lo que en campo el beneficio requeriría fiscalización básica de la caja amarilla.
- **Intersección aislada:** Se optimizaron los dos cruces acoplados de *Javier Prado × Aviación*, pero sin coordinación de "onda verde" con intersecciones vecinas (como *Av. San Luis* o *Av. Guardia Civil*).

#### Trabajo futuro
- Extender el controlador a un **corredor coordinado** de 3 a 4 intersecciones consecutivas sobre Javier Prado y Av. Aviación.
- Reentrenar el modelo **SVR** con flujos reales provenientes de cámaras de conteo vehicular (visión por computadora) instaladas en San Borja.
- Incorporar detección en tiempo real de buses del Corredor Rojo para conceder extensiones cortas de verde cuando un bus termina de embarcar pasajeros.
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
