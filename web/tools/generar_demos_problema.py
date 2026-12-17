"""
generar_demos_problema.py — Genera 4 micro-simulaciones reales en SUMO (90 s c/u)
para ilustrar visualmente en la presentación web por qué fracasa un semáforo fijo:
  1. 'fluido':     Días fluidos (muy pocos autos, ciclo fijo 42/42 s -> esperas frente a pistas vacías)
  2. 'desbalance': Puntas desbalanceadas (primero domina Javier Prado vertical, luego Av. Aviación horizontal)
  3. 'pesado':     Días pesados con ciclo muy corto (10/10 s -> amarillo y arranques bloquean ambos ejes)
  4. 'imprevisto': Imprevisto asimétrico (desvío masivo en Javier Prado mientras Aviación está casi libre)

Usa la misma red SUMO real (`sumo/jp_aviacion.net.xml`) y exporta `web/data/demos_problema.js`
con IDs de vehículo para animación fluida en `Vista` (`web/js/nucleo.js`).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import sumolib
import traci

WEB = Path(__file__).resolve().parents[1]
RAIZ = WEB.parent
sys.path.insert(0, str(RAIZ / "src"))

from exportar_web_json import _extraer_geometria, _luz_eje  # noqa: E402
from simulador_sumo import _inferir_vtype, compilar_red_sumo  # noqa: E402


VTYPES_Y_RUTAS = """    <vType id="auto"         vClass="passenger" accel="2.6" decel="4.5" sigma="0.5" length="4.5" minGap="2.2" maxSpeed="13.89" color="0.8,0.8,0.8"/>
    <vType id="camioneta"    vClass="passenger" accel="2.3" decel="4.2" sigma="0.5" length="5.2" minGap="2.4" maxSpeed="13.89" color="0.6,0.6,0.6"/>
    <vType id="moto"         vClass="motorcycle" accel="3.2" decel="5.0" sigma="0.5" length="2.2" minGap="1.4" maxSpeed="15.00" color="0.3,0.3,0.3"/>
    <vType id="corredor"     vClass="bus" accel="1.2" decel="3.5" sigma="0.4" length="12.0" minGap="3.0" maxSpeed="11.11" color="0.8,0.2,0.2"/>
    <vType id="bus_aviacion" vClass="bus" accel="1.3" decel="3.5" sigma="0.4" length="10.5" minGap="2.8" maxSpeed="11.11" color="0.2,0.4,0.7"/>
    <vType id="camion"       vClass="truck" accel="1.1" decel="3.2" sigma="0.4" length="7.5" minGap="3.0" maxSpeed="10.50" color="0.4,0.4,0.4"/>

    <route id="r_jp_baja"       edges="jp_baja_norte_1 jp_baja_norte_2 jp_baja_sur"/>
    <route id="r_jp_sube"       edges="jp_sube_sur jp_sube_norte"/>
    <route id="r_avi_hacia_der" edges="avi_izq_in puente_a_der avi_der_out"/>
    <route id="r_avi_hacia_izq" edges="avi_der_in puente_a_izq avi_izq_out"/>
"""


def _flow_line(fid: str, vtype: str, route: str, begin: int, end: int, vph: float, stop: str | None = None, dur: int = 16) -> str:
    if vph <= 1:
        return ""
    if stop:
        return (
            f'    <flow id="{fid}" type="{vtype}" route="{route}" begin="{begin}" end="{end}" '
            f'vehsPerHour="{vph:.0f}" departLane="best" departSpeed="max">\n'
            f'        <stop busStop="{stop}" duration="{dur}"/>\n'
            f'    </flow>'
        )
    return (
        f'    <flow id="{fid}" type="{vtype}" route="{route}" begin="{begin}" end="{end}" '
        f'vehsPerHour="{vph:.0f}" departLane="best" departSpeed="max"/>'
    )


def _construir_rutas(demo_id: str) -> tuple[str, int, int, int, int, int]:
    """
    Retorna (rou_xml, g_avi, g_jp, clip_ini, clip_fin, dur_sim).
    """
    lines = ["<routes>", VTYPES_Y_RUTAS]

    if demo_id == "fluido":
        # Día muy fluido (pistas casi vacías) bajo semáforo fijo 42/42 s
        lines += [
            _flow_line("fl_jpb_a", "auto", "r_jp_baja", 0, 260, 140),
            _flow_line("fl_jps_a", "auto", "r_jp_sube", 0, 260, 120),
            _flow_line("fl_avi_a", "auto", "r_avi_hacia_der", 0, 260, 110),
            _flow_line("fl_avd_a", "auto", "r_avi_hacia_izq", 0, 260, 110),
            _flow_line("fl_jpb_m", "moto", "r_jp_baja", 0, 260, 35),
        ]
        g_avi, g_jp, clip_ini, clip_fin, dur_sim = 42, 42, 120, 210, 215

    elif demo_id == "desbalance":
        # Tramo 1 (0..220 s): domina fuerte Javier Prado (vertical) vs Aviación ligera
        # Tramo 2 (220..440 s): se invierte -> domina fuerte Av. Aviación (horizontal) vs JP ligera
        lines += [
            # Mañana: Javier Prado (vertical) saturada, Aviación tranquila
            _flow_line("d1_jpb_a", "auto",     "r_jp_baja",       0, 220, 1450),
            _flow_line("d1_jpb_b", "corredor", "r_jp_baja",       0, 220, 90, "paradero_teatro", 14),
            _flow_line("d1_jps_a", "auto",     "r_jp_sube",       0, 220, 1150),
            _flow_line("d1_jps_b", "corredor", "r_jp_sube",       0, 220, 70, "paradero_rambla", 14),
            _flow_line("d1_avi_a", "auto",     "r_avi_hacia_der", 0, 220, 180),
            _flow_line("d1_avd_a", "auto",     "r_avi_hacia_izq", 0, 220, 180),
            # Tarde/noche: Av. Aviación (horizontal) saturada, Javier Prado tranquila
            _flow_line("d2_jpb_a", "auto",     "r_jp_baja",       220, 460, 180),
            _flow_line("d2_jps_a", "auto",     "r_jp_sube",       220, 460, 180),
            _flow_line("d2_avi_a", "auto",     "r_avi_hacia_der", 220, 460, 1350),
            _flow_line("d2_avi_b", "bus_aviacion", "r_avi_hacia_der", 220, 460, 95, "paradero_cultura", 14),
            _flow_line("d2_avd_a", "auto",     "r_avi_hacia_izq", 220, 460, 1350),
            _flow_line("d2_avd_b", "bus_aviacion", "r_avi_hacia_izq", 220, 460, 95, "paradero_tambo", 14),
        ]
        # Grabamos 150 s (140..290) o 2 mitades limpias: grabamos 130..360 s (muestreado cada 1 s = 180 s? No: 2 ventanas de 50 s pegadas en el worker!)
        g_avi, g_jp, clip_ini, clip_fin, dur_sim = 42, 42, 130, 385, 390

    elif demo_id == "pesado":
        # Día pesado (alta congestión en ambos ejes) con ciclo DEMASIADO CORTO (10 s verde / 3 s amarillo)
        lines += [
            _flow_line("p_jpb_a", "auto",         "r_jp_baja",       0, 260, 1450),
            _flow_line("p_jpb_b", "corredor",     "r_jp_baja",       0, 260, 110, "paradero_teatro", 18),
            _flow_line("p_jps_a", "auto",         "r_jp_sube",       0, 260, 1450),
            _flow_line("p_jps_b", "corredor",     "r_jp_sube",       0, 260, 110, "paradero_rambla", 18),
            _flow_line("p_avi_a", "auto",         "r_avi_hacia_der", 0, 260, 1300),
            _flow_line("p_avi_b", "bus_aviacion", "r_avi_hacia_der", 0, 260, 100, "paradero_cultura", 18),
            _flow_line("p_avd_a", "auto",         "r_avi_hacia_izq", 0, 260, 1300),
            _flow_line("p_avd_b", "bus_aviacion", "r_avi_hacia_izq", 0, 260, 100, "paradero_tambo", 18),
        ]
        g_avi, g_jp, clip_ini, clip_fin, dur_sim = 10, 10, 120, 210, 215

    else:  # imprevisto
        # Desvío masivo solo en Javier Prado (E->O y O->E) mientras Aviación está casi vacía, ciclo fijo 42/42 s
        lines += [
            _flow_line("i_jpb_a", "auto",     "r_jp_baja",       0, 260, 2100),
            _flow_line("i_jpb_b", "corredor", "r_jp_baja",       0, 260, 130, "paradero_teatro", 18),
            _flow_line("i_jpb_m", "moto",     "r_jp_baja",       0, 260, 260),
            _flow_line("i_jps_a", "auto",     "r_jp_sube",       0, 260, 900),
            _flow_line("i_avi_a", "auto",     "r_avi_hacia_der", 0, 260, 120),
            _flow_line("i_avd_a", "auto",     "r_avi_hacia_izq", 0, 260, 120),
        ]
        g_avi, g_jp, clip_ini, clip_fin, dur_sim = 42, 42, 120, 210, 215

    lines.append("</routes>\n")
    return "\n".join([l for l in lines if l]), g_avi, g_jp, clip_ini, clip_fin, dur_sim


def _aplicar_fijo(conn, tl_id: str, g_avi: int, g_jp: int, amarillo: int = 3) -> None:
    logics = conn.trafficlight.getAllProgramLogics(tl_id)
    base = logics[0]
    f = base.phases
    nuevas = [
        traci.trafficlight.Phase(g_avi, f[0].state),
        traci.trafficlight.Phase(amarillo, f[1].state),
        traci.trafficlight.Phase(g_jp, f[2].state),
        traci.trafficlight.Phase(amarillo, f[3].state),
    ]
    prog = traci.trafficlight.Logic(
        programID=base.programID, type=base.type, currentPhaseIndex=0, phases=nuevas
    )
    conn.trafficlight.setProgramLogic(tl_id, prog)
    conn.trafficlight.setPhase(tl_id, 0)


def _simular_demo(args: tuple[str, float, float]) -> tuple[str, list[dict]]:
    demo_id, cx, cy = args
    dir_sumo = RAIZ / "sumo"
    rou_xml, g_avi, g_jp, clip_ini, clip_fin, dur_sim = _construir_rutas(demo_id)

    tag = f"probdemo_{demo_id}_p{os.getpid()}"
    rou_name = f"demanda_{tag}.rou.xml"
    rou_path = dir_sumo / rou_name
    cfg_path = dir_sumo / f"sim_{tag}.sumocfg"
    rou_path.write_text(rou_xml, encoding="utf-8")
    cfg_path.write_text(
        f"""<configuration>
    <input>
        <net-file value="jp_aviacion.net.xml"/>
        <route-files value="{rou_name}"/>
        <additional-files value="paraderos.add.xml"/>
    </input>
    <processing>
        <device.emissions.probability value="0.0"/>
    </processing>
    <time>
        <begin value="0"/>
        <end value="{dur_sim}"/>
    </time>
    <random_number>
        <seed value="77"/>
    </random_number>
</configuration>
""",
        encoding="utf-8",
    )

    accesos = ["jp_baja_norte_2", "jp_sube_sur", "avi_izq_in", "avi_der_in"]
    cmd = [sumolib.checkBinary("sumo"), "-c", str(cfg_path), "--no-step-log", "true", "--no-warnings", "true"]
    traci.start(cmd, label=tag)
    conn = traci.getConnection(tag)

    if g_avi != 42 or g_jp != 42:
        for tl_id in ("J_IZQ", "J_DER"):
            _aplicar_fijo(conn, tl_id, g_avi=g_avi, g_jp=g_jp)

    frames = []
    _ids: dict[str, int] = {}
    try:
        for step in range(1, dur_sim + 1):
            conn.simulationStep()
            # En 'desbalance', tomamos dos tramos nítidos:
            #   130..185 (55 s: Javier Prado vertical llena) y 330..385 (55 s: Av. Aviación horizontal llena)
            if demo_id == "desbalance":
                en_tramo1 = 130 <= step <= 184
                en_tramo2 = 330 <= step <= 384
                if not (en_tramo1 or en_tramo2):
                    continue
                etapa = "Mañana: domina Javier Prado (vertical)" if en_tramo1 else "Tarde/Noche: domina Av. Aviación (horizontal)"
                hora_str = f"07:{30 + (step - 130) // 60:02d}:{(step - 130) % 60:02d}" if en_tramo1 else f"18:{30 + (step - 330) // 60:02d}:{(step - 330) % 60:02d}"
            else:
                if not (clip_ini <= step <= clip_fin):
                    continue
                etapa = ""
                s_rel = step - clip_ini
                hora_str = f"08:{s_rel // 60:02d}:{s_rel % 60:02d}"

            luz_avi, luz_jp = _luz_eje(conn.trafficlight.getRedYellowGreenState("J_IZQ"))
            cola = sum(int(conn.edge.getLastStepHaltingNumber(e)) for e in accesos)
            veh_list = []
            for vid in conn.vehicle.getIDList():
                xr, yr = conn.vehicle.getPosition(vid)
                x, y = xr - cx, yr - cy
                if -210.0 <= x <= 210.0 and -165.0 <= y <= 165.0:
                    ang = int(round(conn.vehicle.getAngle(vid)))
                    veh_list.append([round(x, 1), round(y, 1), ang, _inferir_vtype(vid), _ids.setdefault(vid, len(_ids))])
            fr = {
                "hora": hora_str,
                "luz_avi": luz_avi,
                "luz_jp": luz_jp,
                "verde_avi_s": g_avi,
                "verde_jp_s": g_jp,
                "cola_veh": cola,
                "veh": veh_list,
            }
            if etapa:
                fr["etapa"] = etapa
            frames.append(fr)
    finally:
        conn.close()
        for p in (rou_path, cfg_path):
            if p.exists():
                p.unlink()

    return demo_id, frames


def main() -> None:
    t0 = time.perf_counter()
    net_path = RAIZ / "sumo" / "jp_aviacion.net.xml"
    if not net_path.exists():
        compilar_red_sumo(RAIZ / "sumo")
    _, cx, cy = _extraer_geometria(net_path)

    orden = ["fluido", "desbalance", "pesado", "imprevisto"]
    resultados: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_simular_demo, (d, cx, cy)) for d in orden]
        for fut in as_completed(futs):
            did, frs = fut.result()
            resultados[did] = frs
            q_med = sum(f["cola_veh"] for f in frs) / max(len(frs), 1)
            print(f"  Demo '{did:10s}': {len(frs):3d} cuadros | cola media={q_med:5.1f} veh", flush=True)

    meta = {
        "fluido": {
            "titulo": "Días fluidos",
            "chip": "Tiempo fijo 42 / 42 s",
            "vel": 2.0,
            "resumen": "Pistas casi vacías, pero los pocos autos quedan detenidos hasta 42 s frente a una avenida transversal sin carros.",
        },
        "desbalance": {
            "titulo": "Puntas desbalanceadas",
            "chip": "Tiempo fijo 42 / 42 s · x4",
            "vel": 4.0,
            "resumen": "En una franja se satura Javier Prado (vertical) y horas después se satura Av. Aviación (horizontal); el semáforo fijo nunca cambia su 50/50.",
        },
        "pesado": {
            "titulo": "Días pesados (ciclo muy corto)",
            "chip": "Ciclo 10 / 10 s (colapso)",
            "vel": 2.0,
            "resumen": "Tampoco basta acortar siempre: con 10 s de verde en alta congestión, el tiempo se va en amarillos y arranques y nadie logra despejar el cruce.",
        },
        "imprevisto": {
            "titulo": "Imprevistos (desbalance extremo)",
            "chip": "Tiempo fijo 42 / 42 s",
            "vel": 2.5,
            "resumen": "Un desvío del túnel colapsa Javier Prado mientras Av. Aviación sigue casi libre, pero el semáforo fijo le sigue regalando 42 s de verde.",
        },
    }

    payload = {k: {**meta[k], "frames": resultados[k]} for k in orden}
    out_js = WEB / "data" / "demos_problema.js"
    out_js.write_text(
        "// Generado por web/tools/generar_demos_problema.py — 4 micro-demos reales en SUMO\n"
        f"window.DEMOS_PROBLEMA = {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))};\n",
        encoding="utf-8",
    )
    print(f"Listo: {out_js} ({out_js.stat().st_size / 1024:.1f} KB) en {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
