"""Línea de comandos: ejecuta un modelo escrito en Python o la validación."""

from __future__ import annotations

import argparse
import runpy
import sys
import traceback
from pathlib import Path

from . import ModelError, __version__, validacion
from .conversion import admitir_importacion, convertir


def main(argv=None):
    for salida in (sys.stdout, sys.stderr):
        if hasattr(salida, "reconfigure"):
            salida.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--trabajador"]:  # lo usa la ventana para calcular en otro proceso
        from .aplicacion.trabajador import main as trabajador

        return trabajador(argv[1:])
    p = argparse.ArgumentParser(prog="myonx", description="Linear static structural and thermal finite element analysis")
    p.add_argument("model", nargs="?", help=".py file that defines and solves the model")
    p.add_argument("--validate", action="store_true", help="compare the solver with known solutions")
    p.add_argument("--detail", action="store_true", help="with --validate, show every value")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    if a.model:
        file = Path(a.model).resolve()
        if not file.is_file():
            print(f"File not found: {a.model}", file=sys.stderr)
            return 1
        # Como hace Python: el modelo puede importar archivos de su carpeta.
        sys.path.insert(0, str(file.parent))
        admitir_importacion()  # otros archivos suyos pueden usar los nombres de la versión 0.5
        try:
            codigo = file.read_text(encoding="utf-8-sig")
            nuevo = convertir(codigo)
            if nuevo == codigo:
                runpy.run_path(str(file), run_name="__main__")
            else:
                print("Note: this script uses the Spanish commands of version 0.5; it runs converted to English")
                exec(compile(nuevo, str(file), "exec"), {"__name__": "__main__", "__file__": str(file)})
        except ModelError as e:
            print(f"Error in the model: {e}", file=sys.stderr)
            return 1
        except Exception:
            traceback.print_exc()
            return 1
        return 0
    if a.validate:
        texto, bien = validacion.reporte(a.detail)
        print(texto)
        return 0 if bien else 1
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
