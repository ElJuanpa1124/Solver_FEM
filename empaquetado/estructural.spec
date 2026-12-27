# Uso, desde la carpeta del proyecto: pyinstaller empaquetado/estructural.spec
import os
import sysconfig
from pathlib import Path

raiz = os.path.dirname(SPECPATH)
# Los modelos son scripts del usuario: PyInstaller no puede ver qué módulos importan.
modulos = ["csv", "dataclasses", "datetime", "itertools", "json", "random", "statistics"]
modulos += ["estructural." + m for m in ("geometria", "validacion_solidos", "validacion_termica")] + ["gmsh", "pyamg"]
# La biblioteca de Gmsh no está junto a gmsh.py sino en la carpeta lib (Lib en Windows).
base = Path(sysconfig.get_path("data"))
gmsh = [p for d in ("lib", "Lib") for p in (base / d).glob("*gmsh*") if p.suffix == ".dll" or ".so" in p.name]
if not gmsh:
    raise SystemExit("no se encontró la biblioteca de Gmsh")
binarios = [(str(p), ".") for p in dict.fromkeys(p.resolve() for p in gmsh)]
a = Analysis(
    ["lanzador.py"], pathex=[raiz], hiddenimports=modulos, binaries=binarios, excludes=["tkinter", "pytest"]
)
exe = EXE(PYZ(a.pure), a.scripts, a.binaries, a.datas, name="estructural", console=True, upx=False)
