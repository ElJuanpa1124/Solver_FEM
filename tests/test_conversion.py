"""Los scripts de la versión 0.5, con los comandos en español, siguen funcionando."""

import subprocess
import sys
from pathlib import Path

import pytest

from myonx.conversion import METODOS, convertir, es_viejo

VIEJOS = Path(__file__).parent / "scripts_0_5"


@pytest.mark.parametrize("ruta", sorted(VIEJOS.glob("*.py")), ids=lambda r: r.stem)
def test_scripts_de_la_version_anterior(ruta):
    codigo = ruta.read_text(encoding="utf-8")
    nuevo = convertir(codigo)
    assert es_viejo(codigo) and not es_viejo(nuevo) and convertir(nuevo) == nuevo
    assert len(nuevo.split("\n")) == len(codigo.split("\n"))
    p = subprocess.run([sys.executable, "-m", "myonx", str(ruta)], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0 and "converted to English" in p.stdout, p.stderr


def test_todos_los_comandos_viejos_llevan_a_uno_que_existe():
    from myonx import FrameModel, SolidModel, geometria, mesh, resultados, solidos, termico

    clases = [FrameModel, SolidModel, resultados.FrameResults, solidos.SolidResults, termico.ThermalResults]
    clases += [geometria.Body, geometria.Selection, geometria.GeometryResults, mesh.Malla]
    clases = [c for c in clases if c]
    modelos = [FrameModel(), SolidModel()]
    existe = {n for c in (*clases, *modelos) for n in dir(c)}
    assert set(METODOS.values()) - existe <= {
        "model", "name", "is_transient", "nodal_heat", "times", "warnings", "reactions"  # se crean al resolver
    }


def test_no_cambia_lo_que_no_es_del_programa():
    codigo = (
        "import numpy as np\nfrom estructural import ModeloSolido\n"
        "# m.caja va aquí\ncaja = 'm.caja(radio=1)'\nm = ModeloSolido()\n"
        "class Pieza:\n    def mover(self, radio): return radio\n"
        "p = Pieza()\np.mover(radio=2)\nm.material('caja', densidad=1, conductividad=[(20, 1)])\n"
        "c = m.cilindro((0, 0, 0), 'z', radio=1, altura=2)\nm.apoyo(m.caras(c, z='min'), 'fijo')\n"
    )
    nuevo = convertir(codigo)
    assert "# m.caja va aquí\ncaja = 'm.caja(radio=1)'" in nuevo and "def mover(self, radio)" in nuevo
    assert "p.mover(radio=2)" in nuevo and "m.material('caja', density=1, conductivity=[(20, 1)])" in nuevo
    assert "m.cylinder((0, 0, 0), 'z', radius=1, height=2)" in nuevo and "m.support(m.faces(c, z='min'), 'fixed')" in nuevo
    assert convertir("x = 1\n") == "x = 1\n" and convertir("from estructural import (\n") == "from estructural import (\n"


BARRA = (
    "from estructural import ModeloSolido\nm = ModeloSolido()\nc = m.caja((0, 0, 0), (10, 1, 1))\n"
    "m.material('a', 200e3, 0.3)\nm.mallado(1)\nm.fuerza(m.caras(x='max'), (0, 0, -10))\n"
)


@pytest.mark.parametrize(
    "codigo",
    [
        # Una opción en una variable, que además se compara.
        BARRA + "x = 'fijo'\nm.apoyo(m.caras(x='min'), x)\nif x == 'fijo':\n    m.apoyo(m.caras(x='max'), 'uz')\n"
        "r = m.resolver()\nassert abs(r.campo('uz')).max() < 0.1\n",
        BARRA + "def poner(z, tipo='fijo'):\n    m.apoyo(z, tipo)\nponer(m.caras(x='min'))\nm.resolver()\n",
        BARRA + "for z, tipo in {'min': 'fijo'}.items():\n    m.apoyo(m.caras(x=z), tipo)\nm.resolver().esfuerzos_elemento\n",
        # Una clase del usuario con un método que se llama como un comando.
        BARRA + "m.apoyo(m.caras(x='min'), 'fijo')\nclass P:\n    def __init__(self, m): self.m = m\n"
        "    def resolver(self): return self.m.resolver()\nP(m).resolver().resumen()\n",
        BARRA + "d = {'densidad': 1, 'conductividad': 2}\nm.material('b', **d)\nm.apoyo(m.caras(x='min'), 'fijo')\n"
        "m.mallar()\nassert all(m.calidad()[k] > 0 for k in ('minima', 'media'))\n",
        "from collections import namedtuple\nA = namedtuple('A', 'centro radio')\na = A((0, 0, 0), 1)\n"
        + BARRA + "m.esfera(a.centro, a.radio)\n",
        "from estructural import Modelo as M\nassert M('plano').kind == 'plane'\n",
        "import math, estructural\nestructural.Modelo('emparrillado')\n",
        "from ayudas import crear\nfrom estructural import ErrorModelo\nm = crear()\ntry:\n    m.apoyo(m.caras(x=9), 'fijo'), m.resolver()\n"
        "except ErrorModelo:\n    pass\nelse:\n    raise AssertionError\n",
    ],
)  # fmt: skip
def test_lo_que_solo_se_sabe_al_ejecutar(tmp_path, codigo):
    (tmp_path / "ayudas.py").write_text(BARRA.replace("m = ", "def crear():\n  m = ", 1).replace("\nc = ", "\n  c = ")
                                        .replace("\nm.", "\n  m.") + "  return m\n")  # fmt: skip
    (tmp_path / "s.py").write_text(codigo)
    p = subprocess.run([sys.executable, "-m", "myonx", str(tmp_path / "s.py")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
