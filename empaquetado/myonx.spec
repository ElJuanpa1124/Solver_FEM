# Uso, desde la carpeta del proyecto: pyinstaller empaquetado/myonx.spec
# Deja en dist/Myon-X la aplicación de ventana y el programa de consola, que además hace
# los cálculos de la ventana.
import os
import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata, get_package_paths

raiz = os.path.dirname(SPECPATH)
# Los modelos son scripts del usuario: PyInstaller no puede ver qué módulos importan.
modulos = ["csv", "dataclasses", "datetime", "itertools", "json", "random", "statistics"]
modulos += ["myonx." + m for m in ("geometria", "validacion_solidos", "validacion_termica", "validacion_mallado", "validacion_uniones")]
modulos += ["myonx.aplicacion.trabajador", "gmsh", "pyamg"]
# OpenCASCADE para Python: sus módulos se importan unos a otros desde código compilado.
modulos += collect_submodules("OCP")
licencias = os.path.join(os.path.dirname(get_package_paths("OCP")[1]), "cadquery_ocp_novtk")
# La biblioteca de Gmsh no está junto a gmsh.py sino en la carpeta lib (Lib en Windows).
base = Path(sysconfig.get_path("data"))
gmsh = [p for d in ("lib", "Lib") for p in (base / d).glob("*gmsh*") if p.suffix == ".dll" or ".so" in p.name]
if not gmsh:
    raise SystemExit("no se encontró la biblioteca de Gmsh")
binarios = [(str(p), ".") for p in dict.fromkeys(p.resolve() for p in gmsh)]

perfiles = [(os.path.join(raiz, "myonx", "perfiles.csv"), "myonx")]  # el catálogo se lee junto a perfiles.py

consola = Analysis(
    ["lanzador.py"], pathex=[raiz], hiddenimports=modulos, binaries=binarios,
    # PyAMG lee su propia versión al importarse. OpenCASCADE (LGPL) pide distribuir sus avisos.
    datas=copy_metadata("pyamg") + [(licencias, "licenses/opencascade")] + perfiles,
    excludes=["tkinter", "pytest", "PySide6", "pyvista", "vtk", "vtkmodules"],
)
# VTK importa esos módulos por su nombre al usarlos.
ventana = Analysis(
    ["lanzador_app.py"], pathex=[raiz],
    datas=perfiles + [(os.path.join(raiz, "ejemplos", "*.py"), "ejemplos")] + [(os.path.join(raiz, d), d) for d in ("docs", "recursos")],
    hiddenimports=collect_submodules("vtkmodules.util") + collect_submodules("vtkmodules.numpy_interface"),
    excludes=["tkinter", "pytest", "gmsh", "pyamg", "OCP", "IPython"],
)


def programa(a, nombre, con_consola):
    return EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name=nombre, console=con_consola, upx=False,
               icon=os.path.join(raiz, "recursos", "logo.ico"))


COLLECT(
    programa(consola, "myonx", True), consola.binaries, consola.datas,
    programa(ventana, "Myon-X", False), ventana.binaries, ventana.datas,
    name="Myon-X", upx=False,
)
