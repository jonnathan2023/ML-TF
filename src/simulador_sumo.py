"""
Simulador calibrado en SUMO de la intersección Av. Javier Prado Este × Av. Aviación (San Borja, Lima).

Características reales modeladas:
1. Dos cruces semaforizados acoplados (J_IZQ y J_DER) unidos por el puente de Aviación (120 m).
2. Vía auxiliar de Javier Prado con 2 carriles de uso mixto por sentido (según Plan Específico
   Javier Prado – San Borja, Memoria Descriptiva pág. 29, y reporte ACTU 2026), con paraderos reales
   del Corredor Rojo (La Rambla y Teatro Nacional) y de Av. Aviación (Estación La Cultura y Tambo).
3. Rampas de ingreso/salida al túnel (Vía Expresa) exclusivas para vehículos livianos (passenger),
   confirmado al 99.5% por el Movimiento 2 del Anexo 2 oficial.
4. Demanda dinámica y estocástica (proceso de Poisson: period="exp(lambda)") calibrada directamente
   a partir de los aforos de 15 minutos del Anexo 2 (jueves 18/12/2025) y lista para recibir factores
   multi-día / multi-hora (Google Maps Tráfico Típico).
5. Semáforo base de tiempos fijos explícito (<tlLogic>), sensores E1 (entrada), E2 (accesos,
   upstream y puente interior), edgeData, tripinfo con emisiones HBEFA y extracción detallada vía TraCI.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import sumolib
import traci

from aforo_oficial import construir_dataframe_aforo, construir_dataframe_dia_continuo, UCP_FACTORS


# Pesos UCP por vType en SUMO (calibrados frente a los totales UCP oficiales del Anexo 2)
VTYPE_UCP = {
    "auto": 1.00,
    "camioneta": 1.00,
    "moto": 0.75,
    "corredor": 3.00,
    "bus_aviacion": 3.00,
    "camion": 2.50,
}

# 1. NODOS (Coordenadas en metros; brazos externos de 500 m para evitar insertion backlog en punta)
NODOS_XML = """<nodes>
    <!-- Dos cruces semaforizados sobre el puente de Aviación -->
    <node id="J_IZQ" x="-60.0" y="0.0" type="traffic_light" radius="12"/>
    <node id="J_DER" x="60.0"  y="0.0" type="traffic_light" radius="12"/>

    <!-- Extremos de Av. Aviación (500 m a cada lado del cruce) -->
    <node id="AVI_IZQ" x="-560.0" y="0.0" type="priority"/>
    <node id="AVI_DER" x="560.0"  y="0.0" type="priority"/>

    <!-- Javier Prado Auxiliar Bajando (E -> O, lado Teatro Nacional -> BNP) -->
    <node id="JP_ARRIBA_IZQ" x="-60.0" y="500.0"  type="priority"/>
    <node id="JP_BAJA_MERGE" x="-60.0" y="180.0"  type="priority"/>
    <node id="JP_ABAJO_IZQ"  x="-60.0" y="-420.0" type="priority"/>

    <!-- Javier Prado Auxiliar Subiendo (O -> E, lado La Rambla -> Financiera OH) -->
    <node id="JP_ABAJO_DER"  x="60.0"  y="-500.0" type="priority"/>
    <node id="JP_ARRIBA_DER" x="60.0"  y="420.0"  type="priority"/>

    <!-- Conexiones con el túnel (Vía Expresa Javier Prado) -->
    <node id="TUNEL_NORTE_IN" x="-10.0" y="340.0"  type="priority"/>
    <node id="TUNEL_DESTINO"  x="-10.0" y="140.0"  type="priority"/>
    <node id="TUNEL_SUR_BNP"  x="-10.0" y="-260.0" type="priority"/>
    <node id="BNP_RAMPA_BASE" x="-30.0" y="-110.0" type="priority"/>
</nodes>
"""

# 2. CALLES Y CARRILES
# Auxiliar Javier Prado: 2 carriles de 3.0 m de uso mixto (Corredor Rojo para en carril 0).
# Rampas del túnel: 1 carril unidireccional exclusivo para particulares/camionetas (allow="passenger").
CALLES_XML = """<edges>
    <!-- Javier Prado Auxiliar SUBIENDO (O -> E, Lado La Rambla) -->
    <edge id="jp_sube_sur"   from="JP_ABAJO_DER" to="J_DER"         numLanes="2" speed="13.89" width="3.0"/>
    <edge id="jp_sube_norte" from="J_DER"        to="JP_ARRIBA_DER" numLanes="2" speed="13.89" width="3.0"/>

    <!-- Javier Prado Auxiliar BAJANDO (E -> O, Lado Teatro -> BNP) -->
    <edge id="jp_baja_norte_1" from="JP_ARRIBA_IZQ" to="JP_BAJA_MERGE" numLanes="2" speed="13.89" width="3.0"/>
    <edge id="jp_baja_norte_2" from="JP_BAJA_MERGE" to="J_IZQ"         numLanes="2" speed="13.89" width="3.0"/>
    <edge id="jp_baja_sur"     from="J_IZQ"         to="JP_ABAJO_IZQ"  numLanes="2" speed="13.89" width="3.0"/>

    <!-- Salida del túnel norte hacia auxiliar bajando (1 carril, SOLO passenger) -->
    <edge id="salida_tunel_teatro" from="TUNEL_NORTE_IN" to="JP_BAJA_MERGE" numLanes="1" speed="11.11" allow="passenger"
          shape="-10,340 -10,250 -25,210 -60,180"/>

    <!-- Rampa ENTRANDO desde Aviación (E -> O) hacia el túnel (1 carril, SOLO passenger) -->
    <edge id="rampa_hacia_tunel" from="J_IZQ" to="TUNEL_DESTINO" numLanes="1" speed="11.11" allow="passenger"
          shape="-60,0 -45,45 -20,95 -10,140"/>

    <!-- Rampa SALIENDO del túnel sur (BNP) hacia Aviación Este (1 carril, SOLO passenger) -->
    <edge id="entrada_tunel_bnp" from="TUNEL_SUR_BNP" to="BNP_RAMPA_BASE" numLanes="1" speed="11.11" allow="passenger"
          shape="-10,-260 -12,-180 -22,-140 -30,-110"/>
    <edge id="rampa_bnp" from="BNP_RAMPA_BASE" to="J_IZQ" numLanes="1" speed="11.11" allow="passenger"
          shape="-30,-110 -36,-65 -48,-30 -60,0"/>

    <!-- Av. Aviación (2 carriles por sentido: buses públicos + particulares + motos) -->
    <edge id="avi_izq_in"   from="AVI_IZQ" to="J_IZQ"   numLanes="2" speed="13.89" width="3.0"/>
    <edge id="avi_izq_out"  from="J_IZQ"   to="AVI_IZQ" numLanes="2" speed="13.89" width="3.0"/>
    <edge id="puente_a_der" from="J_IZQ"   to="J_DER"   numLanes="2" speed="11.11" width="3.0"/>
    <edge id="puente_a_izq" from="J_DER"   to="J_IZQ"   numLanes="2" speed="11.11" width="3.0"/>
    <edge id="avi_der_out"  from="J_DER"   to="AVI_DER" numLanes="2" speed="13.89" width="3.0"/>
    <edge id="avi_der_in"   from="AVI_DER" to="J_DER"   numLanes="2" speed="13.89" width="3.0"/>
</edges>
"""

# 3. CONEXIONES EXPLÍCITAS
CONEXIONES_XML = """<connections>
    <!-- Incorporación a media avenida en JP_BAJA_MERGE -->
    <connection from="jp_baja_norte_1"     to="jp_baja_norte_2" fromLane="0" toLane="0"/>
    <connection from="jp_baja_norte_1"     to="jp_baja_norte_2" fromLane="1" toLane="1"/>
    <connection from="salida_tunel_teatro" to="jp_baja_norte_2" fromLane="0" toLane="1"/>

    <!-- Javier Prado bajando en J_IZQ (giro derecha desde carril 0) -->
    <connection from="jp_baja_norte_2" to="jp_baja_sur" fromLane="0" toLane="0"/>
    <connection from="jp_baja_norte_2" to="jp_baja_sur" fromLane="1" toLane="1"/>
    <connection from="jp_baja_norte_2" to="avi_izq_out" fromLane="0" toLane="0"/>

    <!-- Salida del túnel sur (BNP): únicamente hacia el este (puente_a_der) -->
    <connection from="rampa_bnp" to="puente_a_der" fromLane="0" toLane="0"/>

    <!-- Aviación de OESTE a ESTE (avi_izq_in): NO entra al túnel -->
    <connection from="avi_izq_in" to="puente_a_der" fromLane="0" toLane="0"/>
    <connection from="avi_izq_in" to="puente_a_der" fromLane="1" toLane="1"/>
    <connection from="avi_izq_in" to="jp_baja_sur"  fromLane="0" toLane="0"/>

    <!-- Aviación de ESTE a OESTE (puente_a_izq): ÚNICA vía que entra al túnel -->
    <connection from="puente_a_izq" to="avi_izq_out"       fromLane="0" toLane="0"/>
    <connection from="puente_a_izq" to="avi_izq_out"       fromLane="1" toLane="1"/>
    <connection from="puente_a_izq" to="rampa_hacia_tunel" fromLane="0" toLane="0"/>
    <connection from="puente_a_izq" to="jp_baja_sur"       fromLane="1" toLane="1"/>

    <!-- Javier Prado subiendo en J_DER (giro derecha desde carril 0) -->
    <connection from="jp_sube_sur" to="jp_sube_norte" fromLane="0" toLane="0"/>
    <connection from="jp_sube_sur" to="jp_sube_norte" fromLane="1" toLane="1"/>
    <connection from="jp_sube_sur" to="avi_der_out"   fromLane="0" toLane="0"/>

    <!-- Aviación desde derecha (este -> oeste) en J_DER -->
    <connection from="avi_der_in" to="puente_a_izq"  fromLane="0" toLane="0"/>
    <connection from="avi_der_in" to="puente_a_izq"  fromLane="1" toLane="1"/>
    <connection from="avi_der_in" to="jp_sube_norte" fromLane="0" toLane="0"/>

    <!-- Puente hacia derecha (oeste -> este) en J_DER -->
    <connection from="puente_a_der" to="avi_der_out"   fromLane="0" toLane="0"/>
    <connection from="puente_a_der" to="avi_der_out"   fromLane="1" toLane="1"/>
    <connection from="puente_a_der" to="jp_sube_norte" fromLane="1" toLane="1"/>
</connections>
"""

# 4. PARADEROS, DETECTORES E1 (ENTRADA), DETECTORES E2 (ÁREA/COLAS/PUENTE) Y EDGEDATA
ADICIONALES_XML = """<additional>
    <!-- Paraderos reales -->
    <busStop id="paradero_rambla"  lane="jp_sube_sur_0"     startPos="340" endPos="380" name="Paradero La Rambla (Corredor Rojo)"/>
    <busStop id="paradero_teatro"  lane="jp_baja_norte_2_0" startPos="60"  endPos="100" name="Paradero Teatro Nacional (Corredor Rojo)"/>
    <busStop id="paradero_cultura" lane="avi_izq_in_0"      startPos="350" endPos="390" name="Estacion La Cultura"/>
    <busStop id="paradero_tambo"   lane="avi_der_in_0"      startPos="350" endPos="390" name="Paradero Aviacion / Tambo"/>

    <!-- Detectores inductivos E1 en bordes de entrada (demanda pura entrante, independiente del semáforo) -->
    <inductionLoop id="e1_in_jp_sube_0"   lane="jp_sube_sur_0"         pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_jp_sube_1"   lane="jp_sube_sur_1"         pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_jp_baja_0"   lane="jp_baja_norte_1_0"     pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_jp_baja_1"   lane="jp_baja_norte_1_1"     pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_tunel_n"     lane="salida_tunel_teatro_0" pos="15" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_avi_izq_0"   lane="avi_izq_in_0"          pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_avi_izq_1"   lane="avi_izq_in_1"          pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_avi_der_0"   lane="avi_der_in_0"          pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_avi_der_1"   lane="avi_der_in_1"          pos="25" freq="300" file="salidas/e1_entradas.xml"/>
    <inductionLoop id="e1_in_rampa_bnp"   lane="entrada_tunel_bnp_0"   pos="15" freq="300" file="salidas/e1_entradas.xml"/>

    <!-- Detectores de área E2 en accesos principales (colas, ocupación, espera, velocidad cada 5 min) -->
    <laneAreaDetector id="e2_jp_sube_0"   lane="jp_sube_sur_0"     pos="250" length="220" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_jp_sube_1"   lane="jp_sube_sur_1"     pos="250" length="220" freq="300" file="salidas/e2_sensores.xml"/>

    <!-- Aguas arriba de JP bajando (antes del merge con el túnel norte) -->
    <laneAreaDetector id="e2_jp_baja_up_0" lane="jp_baja_norte_1_0" pos="100" length="190" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_jp_baja_up_1" lane="jp_baja_norte_1_1" pos="100" length="190" freq="300" file="salidas/e2_sensores.xml"/>

    <!-- Tramo final de JP bajando (después del merge) -->
    <laneAreaDetector id="e2_jp_baja_0"   lane="jp_baja_norte_2_0" pos="10" length="140" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_jp_baja_1"   lane="jp_baja_norte_2_1" pos="10" length="140" freq="300" file="salidas/e2_sensores.xml"/>

    <laneAreaDetector id="e2_tunel_norte" lane="salida_tunel_teatro_0" pos="20" length="120" freq="300" file="salidas/e2_sensores.xml"/>

    <laneAreaDetector id="e2_avi_izq_0"   lane="avi_izq_in_0" pos="250" length="220" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_avi_izq_1"   lane="avi_izq_in_1" pos="250" length="220" freq="300" file="salidas/e2_sensores.xml"/>

    <laneAreaDetector id="e2_avi_der_0"   lane="avi_der_in_0" pos="250" length="220" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_avi_der_1"   lane="avi_der_in_1" pos="250" length="220" freq="300" file="salidas/e2_sensores.xml"/>

    <!-- Puente interior entre J_IZQ y J_DER (mide spillback / bloqueo de caja) -->
    <laneAreaDetector id="e2_puente_der_0" lane="puente_a_der_0" pos="5" length="80" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_puente_der_1" lane="puente_a_der_1" pos="5" length="80" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_puente_izq_0" lane="puente_a_izq_0" pos="5" length="80" freq="300" file="salidas/e2_sensores.xml"/>
    <laneAreaDetector id="e2_puente_izq_1" lane="puente_a_izq_1" pos="5" length="80" freq="300" file="salidas/e2_sensores.xml"/>

    <laneAreaDetector id="e2_rampa_bnp"   lane="rampa_bnp_0"  pos="10" length="80"  freq="300" file="salidas/e2_sensores.xml"/>

    <!-- Métricas agregadas por arista cada 5 min -->
    <edgeData id="ed_5min" freq="300" file="salidas/aristas_5min.xml" excludeEmpty="true"/>
</additional>
"""

# Archivo ligero solo con los 4 paraderos (sin salidas XML compartidas, ideal para ejecuciones en paralelo)
PARADEROS_XML = """<additional>
    <busStop id="paradero_rambla"  lane="jp_sube_sur_0"     startPos="340" endPos="380" name="Paradero La Rambla (Corredor Rojo)"/>
    <busStop id="paradero_teatro"  lane="jp_baja_norte_2_0" startPos="60"  endPos="100" name="Paradero Teatro Nacional (Corredor Rojo)"/>
    <busStop id="paradero_cultura" lane="avi_izq_in_0"      startPos="350" endPos="390" name="Estacion La Cultura"/>
    <busStop id="paradero_tambo"   lane="avi_der_in_0"      startPos="350" endPos="390" name="Paradero Aviacion / Tambo"/>
</additional>
"""

# Factores relativos para accesos no aforados directamente en el Anexo 2
FACTORES_ACCESOS_DEFAULT = {
    # (jp_sube_ratio_vs_baja, avi_izq_ratio, avi_der_ratio, duracion_paradero_s)
    "manana":      (0.82, 0.58, 0.72, 24),
    "mediodia":    (0.95, 0.62, 0.62, 18),
    "tarde_noche": (1.10, 0.74, 0.60, 26),
}

# Multiplicadores de día de la semana (compatibilidad con scripts previos)
PERFILES_DIA_SEMANA = {
    "Martes":  {"jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00},
    "Jueves":  {"jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00},
    "Viernes": {"jp_baja": 1.05, "jp_sube": 1.18, "avi_izq": 1.12, "avi_der": 0.95},
    "Sabado":  {"jp_baja": 0.78, "jp_sube": 0.92, "avi_izq": 0.88, "avi_der": 0.85},
    "Domingo": {"jp_baja": 0.55, "jp_sube": 0.58, "avi_izq": 0.55, "avi_der": 0.55},
}

# Escenarios operativos estructurados (3 regímenes cotidianos + 3 pruebas de estrés atípicas)
# Los 3 escenarios cotidianos se usan para entrenamiento/evaluación normal; los 3 de estrés son
# pruebas fuera de distribución (NO entran al entrenamiento ML) con ventanas de 4 a 6 h dentro del día.
PERFILES_ESCENARIOS = {
    "Base_Jueves": {
        "jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00,
        "auto": 1.00, "moto": 1.00, "bus": 1.00, "camion": 1.00,
        "dur_paradero_mult": 1.00,
        "desvio_tunel_bloques": None,
        "evento_bloques": None,
        "evento_mults": None,
    },
    "Demanda_Baja": {
        # Día fluido (ej. fin de semana / feriado): menos autos/motos, casi sin camiones,
        # el transporte público baja menos y los paraderos son más ágiles.
        "jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00,
        "auto": 0.60, "moto": 0.60, "bus": 0.75, "camion": 0.30,
        "dur_paradero_mult": 0.65,
        "desvio_tunel_bloques": None,
        "evento_bloques": None,
        "evento_mults": None,
    },
    "Demanda_Alta": {
        # Día de congestión intensa (ej. viernes / quincena): carga mayor en Javier Prado,
        # incremento en Aviación y buses más lentos en paraderos por mayor demanda de pasajeros.
        "jp_baja": 1.16, "jp_sube": 1.18, "avi_izq": 1.12, "avi_der": 1.12,
        "auto": 1.00, "moto": 1.00, "bus": 1.05, "camion": 0.95,
        "dur_paradero_mult": 1.25,
        "desvio_tunel_bloques": None,
        "evento_bloques": None,
        "evento_mults": None,
    },
    "Estres_Tunel": {
        # PRUEBA DE ESTRÉS 1 (no usada en entrenamiento): incidente en el Túnel de Javier Prado
        # durante 4 horas (07:30-11:30, bloques 4..19): ~85% del flujo del túnel (Mov. 2) se desvía
        # hacia la vía auxiliar de Javier Prado E->O, creando una ola asimétrica súbita.
        "jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00,
        "auto": 1.00, "moto": 1.00, "bus": 1.00, "camion": 1.00,
        "dur_paradero_mult": 1.00,
        "desvio_tunel_bloques": (4, 19),  # 16 bloques de 15 min = 4 horas (07:30-11:30)
        "evento_bloques": None,
        "evento_mults": None,
    },
    "Estres_Buses": {
        # PRUEBA DE ESTRÉS 2 (no usada en entrenamiento): contingencia/sobrecarga de transporte
        # público en Estación La Cultura y Corredor Rojo durante 6 horas (14:00-20:00, bloques 30..53).
        "jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00,
        "auto": 1.00, "moto": 1.00, "bus": 1.00, "camion": 1.00,
        "dur_paradero_mult": 1.00,
        "desvio_tunel_bloques": None,
        "evento_bloques": (30, 53),  # 24 bloques de 15 min = 6 horas (14:00-20:00)
        "evento_mults": {"bus": 1.45, "dur_paradero_mult": 1.75},
    },
    "Estres_Evento_SanBorja": {
        # PRUEBA DE ESTRÉS 3 (no usada en entrenamiento): evento masivo en Gran Teatro Nacional /
        # Biblioteca Nacional / La Rambla durante 5 horas (15:00-20:00, bloques 34..53): oleada
        # fuerte de autos/taxis por Av. Aviación (+40%) y Javier Prado O->E lado La Rambla (+35%).
        "jp_baja": 1.00, "jp_sube": 1.00, "avi_izq": 1.00, "avi_der": 1.00,
        "auto": 1.00, "moto": 1.00, "bus": 1.00, "camion": 1.00,
        "dur_paradero_mult": 1.00,
        "desvio_tunel_bloques": None,
        "evento_bloques": (34, 53),  # 20 bloques de 15 min = 5 horas (15:00-20:00)
        "evento_mults": {"avi_izq": 1.40, "avi_der": 1.40, "jp_sube": 1.35, "dur_paradero_mult": 1.25},
    },
}


def compilar_red_sumo(dir_sumo: Path) -> Path:
    """Genera los XML de topología y compila la red jp_aviacion.net.xml con netconvert."""
    dir_sumo.mkdir(parents=True, exist_ok=True)
    (dir_sumo / "salidas").mkdir(parents=True, exist_ok=True)

    archivos = {
        "jp_aviacion.nod.xml": NODOS_XML,
        "jp_aviacion.edg.xml": CALLES_XML,
        "jp_aviacion.con.xml": CONEXIONES_XML,
        "adicionales.add.xml": ADICIONALES_XML,
        "paraderos.add.xml": PARADEROS_XML,
    }
    for nombre, contenido in archivos.items():
        (dir_sumo / nombre).write_text(contenido, encoding="utf-8")

    net_path = dir_sumo / "jp_aviacion.net.xml"
    netconvert_bin = sumolib.checkBinary("netconvert")
    cmd = [
        netconvert_bin,
        "--node-files", str(dir_sumo / "jp_aviacion.nod.xml"),
        "--edge-files", str(dir_sumo / "jp_aviacion.edg.xml"),
        "--connection-files", str(dir_sumo / "jp_aviacion.con.xml"),
        "--output-file", str(net_path),
        "--no-turnarounds", "true",
        "--tls.default-type", "static",
        "--tls.cycle.time", "90",
        "--tls.yellow.time", "3",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return net_path


def _obtener_perfil_escenario(nombre: str, perfiles_dia: dict | None = None) -> dict:
    """Resuelve un perfil de escenario (PERFILES_ESCENARIOS o PERFILES_DIA_SEMANA)."""
    if nombre in PERFILES_ESCENARIOS:
        return PERFILES_ESCENARIOS[nombre]
    base_dia = (perfiles_dia or PERFILES_DIA_SEMANA)[nombre]
    return {
        "jp_baja": base_dia["jp_baja"],
        "jp_sube": base_dia["jp_sube"],
        "avi_izq": base_dia["avi_izq"],
        "avi_der": base_dia["avi_der"],
        "auto": 1.00, "moto": 1.00, "bus": 1.00, "camion": 1.00,
        "dur_paradero_mult": 1.00,
        "desvio_tunel_bloques": None,
    }


def _inferir_vtype(vid: str) -> str:
    """Infiere el tipo vehicular directamente del ID de flujo (evita RPC TraCI por vehículo)."""
    if "_cor_" in vid:
        return "corredor"
    if "_bus_" in vid:
        return "bus_aviacion"
    if "_moto_" in vid:
        return "moto"
    if "_trk_" in vid:
        return "camion"
    if "_cam_" in vid or "_tun_c_" in vid:
        return "camioneta"
    return "auto"


def _factores_acceso_por_minuto(
    minuto_dia: int,
    factores_accesos: dict | None = None,
) -> tuple[float, float, float, float]:
    """
    Interpola suavemente (PCHIP monótono) los factores relativos de accesos no aforados
    y la duración base en paradero a lo largo del día continuo (06:30–20:00), anclando
    en los puntos medios de las tres franjas oficiales:
      - mañana:      08:00 (480 min)
      - mediodía:    13:30 (810 min)
      - tarde-noche: 18:30 (1110 min)
    Fuera de [480, 1110] mantiene constante el valor de borde (sin extrapolación artificial).
    """
    fa = factores_accesos or FACTORES_ACCESOS_DEFAULT
    x_ancla = np.array([480.0, 810.0, 1110.0])
    m = float(np.clip(minuto_dia, 480.0, 1110.0))
    vals = []
    for k in range(4):
        y_ancla = np.array([fa["manana"][k], fa["mediodia"][k], fa["tarde_noche"][k]], dtype=float)
        vals.append(float(PchipInterpolator(x_ancla, y_ancla)(m)))
    return vals[0], vals[1], vals[2], vals[3]


def construir_demanda_desde_aforo(
    df_aforo: pd.DataFrame,
    periodo: str,
    dia_semana: str = "Jueves",
    factores_accesos: dict | None = None,
    perfiles_dia: dict | None = None,
) -> tuple[str, int]:
    """
    Construye el XML de rutas con llegadas estocásticas (Poisson: period='exp(lambda)')
    intervalo a intervalo de 15 minutos, calibrado directamente al aforo oficial del Anexo 2.

    Parámetros:
      - periodo: 'dia_completo' (06:30-20:00 continuo, 54 bloques = 13.5 h) o bloque individual
                 'manana' (06:30-09:30), 'mediodia' (12:00-15:00), 'tarde_noche' (17:00-20:00)
      - dia_semana: clave en PERFILES_ESCENARIOS o PERFILES_DIA_SEMANA
    Retorna:
      (contenido_rou_xml, duracion_total_s)
    """
    perfil = _obtener_perfil_escenario(dia_semana, perfiles_dia)
    desvio_bloques = perfil.get("desvio_tunel_bloques")

    if periodo == "dia_completo":
        df_m1 = (
            df_aforo[df_aforo["movimiento"] == "MOV1_AUXILIAR_JP_EO"]
            .sort_values("minuto_dia")
            .reset_index(drop=True)
        )
        df_m2 = (
            df_aforo[df_aforo["movimiento"] == "MOV2_TUNEL_JP_EO"]
            .sort_values("minuto_dia")
            .reset_index(drop=True)
        )
        assert len(df_m1) == len(df_m2) and len(df_m1) > 0, "DataFrame de aforo vacío."
        assert (df_m1["minuto_dia"].diff().dropna() == 15).all(), (
            "periodo='dia_completo' requiere la tabla continua de 54 intervalos sin huecos "
            "(usar construir_dataframe_dia_continuo())."
        )
    else:
        df_m1 = df_aforo[(df_aforo["movimiento"] == "MOV1_AUXILIAR_JP_EO") & (df_aforo["periodo"] == periodo)].reset_index(drop=True)
        df_m2 = df_aforo[(df_aforo["movimiento"] == "MOV2_TUNEL_JP_EO") & (df_aforo["periodo"] == periodo)].reset_index(drop=True)
        assert len(df_m1) == len(df_m2) and len(df_m1) > 0, f"Periodo inválido o vacío: {periodo}"

    encabezado = """<routes>
    <!-- Tipos de vehículos con parámetros reales y clases de emisión HBEFA3 -->
    <vType id="auto"         vClass="passenger"  length="4.5"  maxSpeed="13.89" emissionClass="HBEFA3/PC_G_EU4"  color="255,220,0"/>
    <vType id="camioneta"    vClass="passenger"  length="5.3"  maxSpeed="13.89" emissionClass="HBEFA3/LDV_G_EU4" color="180,180,180"/>
    <vType id="moto"         vClass="motorcycle" length="2.2"  maxSpeed="15.00" emissionClass="HBEFA3/PC_G_EU3"  color="255,120,0"/>
    <vType id="corredor"     vClass="bus"        length="12.0" maxSpeed="11.11" emissionClass="HBEFA3/Bus"       color="220,20,20"/>
    <vType id="bus_aviacion" vClass="bus"        length="10.5" maxSpeed="11.11" emissionClass="HBEFA3/Bus"       color="30,110,220"/>
    <vType id="camion"       vClass="truck"      length="7.5"  maxSpeed="11.11" emissionClass="HBEFA3/HDV_D_EU4" color="120,80,40"/>

    <!-- Rutas Javier Prado Auxiliar -->
    <route id="r_jp_sube"          edges="jp_sube_sur jp_sube_norte"/>
    <route id="r_jp_sube_der"      edges="jp_sube_sur avi_der_out"/>
    <route id="r_jp_baja"          edges="jp_baja_norte_1 jp_baja_norte_2 jp_baja_sur"/>
    <route id="r_jp_baja_der"      edges="jp_baja_norte_1 jp_baja_norte_2 avi_izq_out"/>

    <!-- Salida del túnel norte hacia auxiliar JP bajando (solo passenger) -->
    <route id="r_tunel_norte_baja" edges="salida_tunel_teatro jp_baja_norte_2 jp_baja_sur"/>
    <route id="r_tunel_norte_avi"  edges="salida_tunel_teatro jp_baja_norte_2 avi_izq_out"/>

    <!-- Rutas Av. Aviación -->
    <route id="r_avi_hacia_der"    edges="avi_izq_in puente_a_der avi_der_out"/>
    <route id="r_avi_hacia_izq"    edges="avi_der_in puente_a_izq avi_izq_out"/>
    <route id="r_avi_izq_a_jp"     edges="avi_izq_in jp_baja_sur"/>
    <route id="r_avi_der_a_jp"     edges="avi_der_in jp_sube_norte"/>
    <route id="r_avi_der_a_tunel"  edges="avi_der_in puente_a_izq rampa_hacia_tunel"/>

    <!-- Salida túnel sur BNP -> Aviación Este (solo passenger) -->
    <route id="r_tunel_bnp_este"   edges="entrada_tunel_bnp rampa_bnp puente_a_der avi_der_out"/>
"""
    lineas = [encabezado]

    def _add_flow(
        fid: str,
        vtype: str,
        route: str,
        begin: int,
        end: int,
        vehs_15min: float,
        bus_stop: str | None = None,
        dur_stop: int = 20,
    ):
        if vehs_15min <= 0.25:
            return
        lam = vehs_15min / 900.0  # tasa media en vehículos por segundo (15 min = 900 s)
        attrs = (
            f'id="{fid}" type="{vtype}" route="{route}" '
            f'begin="{begin}" end="{end}" period="exp({lam:.6f})" '
            f'departLane="best" departSpeed="max"'
        )
        if bus_stop:
            lineas.append(f"    <flow {attrs}>")
            lineas.append(f'        <stop busStop="{bus_stop}" duration="{dur_stop}"/>')
            lineas.append("    </flow>")
        else:
            lineas.append(f"    <flow {attrs}/>")

    evento_bloques = perfil.get("evento_bloques")
    evento_mults = perfil.get("evento_mults")

    for idx in range(len(df_m1)):
        r1 = df_m1.iloc[idx]
        r2 = df_m2.iloc[idx]
        begin = idx * 900
        end = (idx + 1) * 900
        tag = f"i{idx:02d}_{r1['hora_inicio'].replace(':', '')}"

        en_evento = (
            evento_bloques is not None
            and evento_mults is not None
            and evento_bloques[0] <= idx <= evento_bloques[1]
        )
        p_act = {**perfil, **evento_mults} if en_evento else perfil
        f_au = p_act["auto"]
        f_mt = p_act["moto"]
        f_bs = p_act["bus"]
        f_ca = p_act["camion"]

        if periodo == "dia_completo":
            jp_sube_ratio, avi_izq_ratio, avi_der_ratio, dur_paradero_base = _factores_acceso_por_minuto(
                int(r1["minuto_dia"]), factores_accesos
            )
        else:
            jp_sube_ratio, avi_izq_ratio, avi_der_ratio, dur_paradero_base = (
                factores_accesos or FACTORES_ACCESOS_DEFAULT
            )[periodo]
        dur_paradero = max(10, int(round(dur_paradero_base * p_act["dur_paradero_mult"])))

        en_desvio_tunel = (
            desvio_bloques is not None and desvio_bloques[0] <= idx <= desvio_bloques[1]
        )

        fuente_tag = f" [{r1['fuente_dato']}]" if "fuente_dato" in r1 else ""
        ev_tag = " [EVENTO]" if (en_evento or en_desvio_tunel) else ""
        lineas.append(f"\n    <!-- Intervalo {r1['hora_inicio']} - {r1['hora_fin']} ({dia_semana} / {periodo}){fuente_tag}{ev_tag} -->")

        # --- 1. JAVIER PRADO BAJANDO (E -> O): calibrado EXACTO al Mov. 1 del Anexo 2 ---
        au_m1 = float(r1["AU"]) * p_act["jp_baja"] * f_au
        om_m1 = float(r1["OM"]) * p_act["jp_baja"] * f_bs
        ca_m1 = float(r1["CA"]) * p_act["jp_baja"] * f_ca
        mtl_m1 = float(r1["MTL"]) * p_act["jp_baja"] * f_mt

        # Si ocurre un incidente en el túnel, el flujo de autos del túnel (Mov. 2) se desvía
        # hacia la vía auxiliar de Javier Prado E->O durante el bloque del incidente.
        extra_desvio = float(r2["AU"]) * 0.85 if en_desvio_tunel else 0.0

        au_sup = au_m1 * 0.82 + extra_desvio
        au_tun_n = au_m1 * 0.18

        _add_flow(f"jp_baja_cor_{tag}",   "corredor",  "r_jp_baja",          begin, end, om_m1, "paradero_teatro", dur_paradero)
        _add_flow(f"jp_baja_auto_{tag}",  "auto",      "r_jp_baja",          begin, end, au_sup * 0.65)
        _add_flow(f"jp_baja_cam_{tag}",   "camioneta", "r_jp_baja",          begin, end, au_sup * 0.23)
        _add_flow(f"jp_baja_giro_{tag}",  "auto",      "r_jp_baja_der",      begin, end, au_sup * 0.12)
        _add_flow(f"jp_baja_moto_{tag}",  "moto",      "r_jp_baja",          begin, end, mtl_m1)
        _add_flow(f"jp_baja_trk_{tag}",   "camion",    "r_jp_baja",          begin, end, ca_m1)

        _add_flow(f"tun_n_auto_{tag}",    "auto",      "r_tunel_norte_baja", begin, end, au_tun_n * 0.60)
        _add_flow(f"tun_n_cam_{tag}",     "camioneta", "r_tunel_norte_baja", begin, end, au_tun_n * 0.25)
        _add_flow(f"tun_n_avi_{tag}",     "auto",      "r_tunel_norte_avi",  begin, end, au_tun_n * 0.15)

        # --- 2. JAVIER PRADO SUBIENDO (O -> E): escalado direccional desde Anexo 2 ---
        mult_sube = jp_sube_ratio * p_act["jp_sube"]
        au_s = float(r1["AU"]) * mult_sube * f_au
        om_s = float(r1["OM"]) * mult_sube * f_bs
        ca_s = float(r1["CA"]) * mult_sube * f_ca
        mtl_s = float(r1["MTL"]) * mult_sube * f_mt

        _add_flow(f"jp_sube_cor_{tag}",   "corredor",  "r_jp_sube",     begin, end, om_s, "paradero_rambla", dur_paradero)
        _add_flow(f"jp_sube_auto_{tag}",  "auto",      "r_jp_sube",     begin, end, au_s * 0.64)
        _add_flow(f"jp_sube_cam_{tag}",   "camioneta", "r_jp_sube",     begin, end, au_s * 0.24)
        _add_flow(f"jp_sube_giro_{tag}",  "auto",      "r_jp_sube_der", begin, end, au_s * 0.12)
        _add_flow(f"jp_sube_moto_{tag}",  "moto",      "r_jp_sube",     begin, end, mtl_s)
        _add_flow(f"jp_sube_trk_{tag}",   "camion",    "r_jp_sube",     begin, end, ca_s)

        # --- 3. AV. AVIACIÓN (O -> E desde Estación La Cultura) ---
        base_avi_izq = float(r1["total_15min"]) * avi_izq_ratio * p_act["avi_izq"]
        _add_flow(f"avi_izq_bus_{tag}",   "bus_aviacion", "r_avi_hacia_der", begin, end, base_avi_izq * 0.20 * f_bs, "paradero_cultura", dur_paradero)
        _add_flow(f"avi_izq_auto_{tag}",  "auto",         "r_avi_hacia_der", begin, end, base_avi_izq * 0.42 * f_au)
        _add_flow(f"avi_izq_cam_{tag}",   "camioneta",    "r_avi_hacia_der", begin, end, base_avi_izq * 0.16 * f_au)
        _add_flow(f"avi_izq_moto_{tag}",  "moto",         "r_avi_hacia_der", begin, end, base_avi_izq * 0.12 * f_mt)
        _add_flow(f"avi_izq_jp_{tag}",    "auto",         "r_avi_izq_a_jp",  begin, end, base_avi_izq * 0.10 * f_au)

        # --- 4. AV. AVIACIÓN (E -> O desde Paradero Tambo) + ingreso a túnel (Mov. 2) ---
        base_avi_der = float(r1["total_15min"]) * avi_der_ratio * p_act["avi_der"]
        au_m2 = float(r2["AU"]) * p_act["avi_der"] * f_au * (0.20 if en_desvio_tunel else 1.00)
        _add_flow(f"avi_der_bus_{tag}",   "bus_aviacion", "r_avi_hacia_izq",   begin, end, base_avi_der * 0.20 * f_bs, "paradero_tambo", dur_paradero)
        _add_flow(f"avi_der_auto_{tag}",  "auto",         "r_avi_hacia_izq",   begin, end, base_avi_der * 0.42 * f_au)
        _add_flow(f"avi_der_cam_{tag}",   "camioneta",    "r_avi_hacia_izq",   begin, end, base_avi_der * 0.16 * f_au)
        _add_flow(f"avi_der_moto_{tag}",  "moto",         "r_avi_hacia_izq",   begin, end, base_avi_der * 0.12 * f_mt)
        _add_flow(f"avi_der_jp_{tag}",    "auto",         "r_avi_der_a_jp",    begin, end, base_avi_der * 0.10 * f_au)
        _add_flow(f"avi_der_tun_a_{tag}", "auto",         "r_avi_der_a_tunel", begin, end, au_m2 * 0.35)
        _add_flow(f"avi_der_tun_c_{tag}", "camioneta",    "r_avi_der_a_tunel", begin, end, au_m2 * 0.15)

        # --- 5. SALIDA TÚNEL SUR (BNP -> Aviación Este, proporcional al Mov. 2) ---
        _add_flow(f"bnp_auto_{tag}", "auto",      "r_tunel_bnp_este", begin, end, au_m2 * 0.35)
        _add_flow(f"bnp_cam_{tag}",  "camioneta", "r_tunel_bnp_este", begin, end, au_m2 * 0.15)

    lineas.append("</routes>\n")
    return "\n".join(lineas), len(df_m1) * 900


def ejecutar_simulacion_y_extraer(
    dir_sumo: Path,
    df_aforo: pd.DataFrame,
    periodo: str = "manana",
    dia_semana: str = "Jueves",
    semilla: int = 42,
    ventana_s: int = 300,
    usar_gui: bool = False,
    modo_rapido_paralelo: bool = False,
    limpiar_temp: bool = False,
    extraer_viajes: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compila (si falta), genera demanda Poisson calibrada al Anexo 2 y ejecuta SUMO vía TraCI
    usando suscripciones de aristas (alta velocidad), extrayendo:
      1) df_ventanas: serie temporal cada `ventana_s` segundos (5 min) por acceso con conteos
         exactos por tipo de vehículo, carga UCP, velocidad, ocupación, cola y estado del puente.
      2) df_viajes: métricas individuales por vehículo (espera, demora, CO2, combustible).
    """
    net_path = dir_sumo / "jp_aviacion.net.xml"
    paraderos_path = dir_sumo / "paraderos.add.xml"
    if not net_path.exists() or not paraderos_path.exists():
        compilar_red_sumo(dir_sumo)

    tag_run = f"{dia_semana.lower()}_{periodo}_s{semilla}"
    rou_xml, duracion_s = construir_demanda_desde_aforo(df_aforo, periodo=periodo, dia_semana=dia_semana)
    rou_name = f"demanda_{tag_run}.rou.xml"
    rou_path = dir_sumo / rou_name
    rou_path.write_text(rou_xml, encoding="utf-8")

    add_file = "paraderos.add.xml" if modo_rapido_paralelo else "adicionales.add.xml"
    tripinfo_rel = f"salidas/tripinfo_{tag_run}.xml"
    summary_rel = f"salidas/summary_{tag_run}.xml"

    output_lines = []
    if extraer_viajes:
        output_lines.append(f'        <tripinfo-output value="{tripinfo_rel}"/>')
        output_lines.append('        <tripinfo-output.write-unfinished value="true"/>')
    if not modo_rapido_paralelo:
        output_lines.append(f'        <summary-output value="{summary_rel}"/>')
    output_block = "\n".join(output_lines)

    proc_block = (
        '        <device.emissions.probability value="1.0"/>'
        if extraer_viajes
        else '        <device.emissions.probability value="0.0"/>'
    )

    cfg_xml = f"""<configuration>
    <input>
        <net-file value="jp_aviacion.net.xml"/>
        <route-files value="{rou_name}"/>
        <additional-files value="{add_file}"/>
    </input>
    <output>
{output_block}
    </output>
    <processing>
{proc_block}
    </processing>
    <time>
        <begin value="0"/>
        <end value="{duracion_s}"/>
    </time>
    <random_number>
        <seed value="{semilla}"/>
    </random_number>
</configuration>
"""
    cfg_path = dir_sumo / f"sim_{tag_run}.sumocfg"
    cfg_path.write_text(cfg_xml, encoding="utf-8")

    # Accesos monitoreados para el dataset ML (aristas de entrada / aproximación + puente)
    accesos_edges = {
        "JP_BAJA_EO":  ["jp_baja_norte_2"],
        "JP_SUBE_OE":  ["jp_sube_sur"],
        "AVI_IZQ_OE":  ["avi_izq_in"],
        "AVI_DER_EO":  ["avi_der_in"],
        "RAMPA_BNP":   ["rampa_bnp"],
    }
    upstream_edges = ["jp_baja_norte_1", "salida_tunel_teatro"]
    puente_edges = ["puente_a_der", "puente_a_izq"]

    tc = traci.constants
    sub_vars_acc = [
        tc.LAST_STEP_VEHICLE_ID_LIST,
        tc.LAST_STEP_OCCUPANCY,
        tc.LAST_STEP_MEAN_SPEED,
        tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
        tc.VAR_WAITING_TIME,
    ]

    bin_name = "sumo-gui" if usar_gui else "sumo"
    sumo_cmd = [
        sumolib.checkBinary(bin_name),
        "-c", str(cfg_path),
        "--no-step-log", "true",
        "--no-warnings", "true" if modo_rapido_paralelo else "false",
    ]
    label = f"run_{tag_run}"
    traci.start(sumo_cmd, label=label)
    conn = traci.getConnection(label)

    # Suscribir todas las aristas en una sola configuración inicial (1 RPC por paso)
    for edges in accesos_edges.values():
        for e in edges:
            conn.edge.subscribe(e, sub_vars_acc)
    for e in upstream_edges:
        conn.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_ID_LIST])
    for e in puente_edges:
        conn.edge.subscribe(e, [tc.LAST_STEP_OCCUPANCY])

    def _nuevo_acum():
        return {
            acc: {
                "veh_vistos": {},  # vid -> vtype
                "speed_sum": 0.0,
                "occ_sum": 0.0,
                "halt_sum": 0.0,
                "wait_sum": 0.0,
                "steps": 0,
            }
            for acc in accesos_edges
        }

    acum = _nuevo_acum()
    puente_occ_sum = 0.0
    puente_steps = 0
    up_veh_vistos: dict[str, str] = {}
    filas = []

    hora_base_min = {
        "dia_completo": 6 * 60 + 30,
        "manana": 6 * 60 + 30,
        "mediodia": 12 * 60,
        "tarde_noche": 17 * 60,
    }[periodo]

    try:
        for step in range(1, duracion_s + 1):
            conn.simulationStep()
            subs = conn.edge.getAllSubscriptionResults()

            for acc, edges in accesos_edges.items():
                st = acum[acc]
                occ_step = 0.0
                spd_step = 0.0
                halt_step = 0
                wait_step = 0.0
                for e in edges:
                    d = subs[e]
                    for vid in d[tc.LAST_STEP_VEHICLE_ID_LIST]:
                        if vid not in st["veh_vistos"]:
                            st["veh_vistos"][vid] = _inferir_vtype(vid)
                    occ_step += d[tc.LAST_STEP_OCCUPANCY] * 100.0
                    spd_step += d[tc.LAST_STEP_MEAN_SPEED]
                    halt_step += d[tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                    wait_step += d[tc.VAR_WAITING_TIME]
                n_e = len(edges)
                st["occ_sum"] += occ_step / n_e
                st["speed_sum"] += spd_step / n_e
                st["halt_sum"] += halt_step
                st["wait_sum"] += wait_step
                st["steps"] += 1

            p_occ = sum(subs[e][tc.LAST_STEP_OCCUPANCY] * 100.0 for e in puente_edges) / len(puente_edges)
            puente_occ_sum += p_occ
            puente_steps += 1
            for e in upstream_edges:
                for vid in subs[e][tc.LAST_STEP_VEHICLE_ID_LIST]:
                    if vid not in up_veh_vistos:
                        up_veh_vistos[vid] = _inferir_vtype(vid)

            if step % ventana_s == 0:
                inicio_s = step - ventana_s
                minuto_dia = hora_base_min + inicio_s // 60
                hora_str = f"{minuto_dia // 60:02d}:{minuto_dia % 60:02d}"
                up_ucp = sum(VTYPE_UCP.get(vt, 1.0) for vt in up_veh_vistos.values())
                puente_occ_med = puente_occ_sum / max(puente_steps, 1)

                for acc, st in acum.items():
                    conteos = {vt: 0 for vt in VTYPE_UCP}
                    for vt in st["veh_vistos"].values():
                        if vt in conteos:
                            conteos[vt] += 1
                    n_tot = sum(conteos.values())
                    carga_ucp = sum(conteos[vt] * VTYPE_UCP[vt] for vt in conteos)
                    n_steps = max(st["steps"], 1)
                    v_med = st["speed_sum"] / n_steps
                    v_max = 11.11 if acc == "RAMPA_BNP" else 13.89

                    filas.append({
                        "dia_semana": dia_semana,
                        "periodo": periodo,
                        "semilla": semilla,
                        "inicio_s": inicio_s,
                        "fin_s": step,
                        "hora_reloj": hora_str,
                        "minuto_dia": minuto_dia,
                        "acceso": acc,
                        "n_auto": conteos["auto"],
                        "n_camioneta": conteos["camioneta"],
                        "n_moto": conteos["moto"],
                        "n_corredor": conteos["corredor"],
                        "n_bus_aviacion": conteos["bus_aviacion"],
                        "n_camion": conteos["camion"],
                        "n_total": n_tot,
                        "carga_ucp": round(carga_ucp, 2),
                        "vel_media_ms": round(v_med, 3),
                        "vel_media_kmh": round(v_med * 3.6, 2),
                        "speed_ratio": round(v_med / v_max, 3),
                        "ocupacion_pct": round(st["occ_sum"] / n_steps, 2),
                        "cola_detenidos_med": round(st["halt_sum"] / n_steps, 2),
                        "espera_acum_med_s": round(st["wait_sum"] / n_steps, 2),
                        "puente_ocupacion_pct": round(puente_occ_med, 2),
                        "upstream_jp_ucp": round(up_ucp, 2),
                    })

                acum = _nuevo_acum()
                puente_occ_sum = 0.0
                puente_steps = 0
                up_veh_vistos = {}
    finally:
        conn.close()

    trip_path = dir_sumo / tripinfo_rel
    viajes = []
    if extraer_viajes and trip_path.exists():
        root = ET.parse(trip_path).getroot()
        for t in root.findall("tripinfo"):
            em = t.find("emissions")
            viajes.append({
                "id": t.attrib["id"],
                "vType": t.attrib["vType"],
                "depart": float(t.attrib["depart"]),
                "duration": float(t.attrib["duration"]),
                "waitingTime": float(t.attrib["waitingTime"]),
                "timeLoss": float(t.attrib["timeLoss"]),
                "departDelay": float(t.attrib["departDelay"]),
                "CO2_mg": float(em.attrib.get("CO2_abs", 0.0)) if em is not None else 0.0,
                "fuel_mg": float(em.attrib.get("fuel_abs", 0.0)) if em is not None else 0.0,
            })

    if limpiar_temp:
        for p in [rou_path, cfg_path, trip_path, dir_sumo / summary_rel]:
            if p.exists():
                p.unlink()

    return pd.DataFrame(filas), pd.DataFrame(viajes)


if __name__ == "__main__":
    raiz = Path(__file__).resolve().parents[1]
    df_af = construir_dataframe_aforo()
    dir_s = raiz / "sumo"
    compilar_red_sumo(dir_s)
    df_v, df_t = ejecutar_simulacion_y_extraer(dir_s, df_af, periodo="manana", dia_semana="Jueves", semilla=42)
    print("Ventanas extraídas:", df_v.shape, "| Viajes:", df_t.shape)
    print(df_v.groupby("acceso")[["n_total", "carga_ucp", "vel_media_kmh", "ocupacion_pct", "cola_detenidos_med"]].mean().round(2))
