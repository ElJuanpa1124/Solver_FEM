# Uso, desde la carpeta del proyecto: pyinstaller empaquetado/estructural.spec
import os

raiz = os.path.dirname(SPECPATH)
# Los modelos son scripts del usuario: PyInstaller no puede ver qué módulos importan.
modulos = ["csv", "dataclasses", "datetime", "itertools", "json", "random", "statistics"]
a = Analysis(["lanzador.py"], pathex=[raiz], hiddenimports=modulos, excludes=["tkinter", "pytest"])
exe = EXE(PYZ(a.pure), a.scripts, a.binaries, a.datas, name="estructural", console=True, upx=False)
