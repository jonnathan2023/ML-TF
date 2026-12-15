"""
json_a_js.py — Envuelve datos_simulacion_web.json (exportado desde SUMO con exportar_web_json.py)
en web/data/datos_simulacion.js, para que index.html funcione abriéndolo con doble clic.

¿Por qué? Los navegadores bloquean fetch() de archivos locales (file://), pero sí cargan <script src>.
El contenido NO se modifica: solo se antepone `window.DATOS_SIM = ` y se valida que sea JSON.

Uso (desde la raíz del repo), cada vez que se regenere el JSON:
    python web/tools/json_a_js.py
    python web/tools/json_a_js.py --json ruta/a/datos_simulacion_web.json

Busca el JSON, en este orden, en: data/ (donde lo deja exportar_web_json.py), la raíz del repo, web/.
(En GitHub Pages o con un servidor local la web también puede leer el .json directamente.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
RAIZ = WEB.parent
NOMBRE = "datos_simulacion_web.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--out", type=Path, default=WEB / "data" / "datos_simulacion.js")
    a = ap.parse_args()

    src = a.json or next((p for p in (RAIZ / "data" / NOMBRE, RAIZ / NOMBRE, WEB / NOMBRE) if p.exists()), None)
    if not src or not src.exists():
        raise SystemExit(f"No encuentro {NOMBRE} (pásalo con --json)")
    texto = src.read_text(encoding="utf-8")
    datos = json.loads(texto)  # valida
    faltan = [k for k in ("geometria", "escenarios") if k not in datos]
    if faltan:
        raise SystemExit(f"Al JSON le faltan claves que usa la web: {faltan}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(f"// Generado por web/tools/json_a_js.py desde {src.resolve().relative_to(RAIZ).as_posix() if src.resolve().is_relative_to(RAIZ) else src.name} — no editar a mano\n"
                     f"window.DATOS_SIM = {texto.strip()};\n", encoding="utf-8")
    clips = [k for k, e in datos["escenarios"].items() if e.get("tiene_clip_vivo")]
    print(f"Leído: {src}")
    print(f"OK {a.out} ({a.out.stat().st_size / 1e6:.1f} MB) · {len(datos['escenarios'])} escenarios, clips: {', '.join(clips)}")


if __name__ == "__main__":
    main()
