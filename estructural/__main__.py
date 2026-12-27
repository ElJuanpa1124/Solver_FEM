"""Línea de comandos: ejecuta un modelo escrito en Python o la validación."""

from __future__ import annotations

import argparse
import runpy
import sys
import traceback
from pathlib import Path

from . import ErrorModelo, __version__, validacion


def main(argv=None):
    for salida in (sys.stdout, sys.stderr):
        if hasattr(salida, "reconfigure"):
            salida.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--trabajador"]:  # lo usa la ventana para calcular en otro proceso
        from .aplicacion.trabajador import main as trabajador

        return trabajador(argv[1:])
    p = argparse.ArgumentParser(prog="estructural", description="Análisis estructural estático lineal de vigas y sólidos")
    p.add_argument("modelo", nargs="?", help="archivo .py que define y resuelve el modelo")
    p.add_argument("--validar", action="store_true", help="compara el motor con soluciones conocidas")
    p.add_argument("--detalle", action="store_true", help="con --validar, muestra cada valor")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    if a.modelo:
        archivo = Path(a.modelo).resolve()
        if not archivo.is_file():
            print(f"No existe el archivo {a.modelo}", file=sys.stderr)
            return 1
        # Como hace Python: el modelo puede importar archivos de su carpeta.
        sys.path.insert(0, str(archivo.parent))
        try:
            runpy.run_path(str(archivo), run_name="__main__")
        except ErrorModelo as e:
            print(f"Error en el modelo: {e}", file=sys.stderr)
            return 1
        except Exception:
            traceback.print_exc()
            return 1
        return 0
    if a.validar:
        texto, bien = validacion.reporte(a.detalle)
        print(texto)
        return 0 if bien else 1
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
