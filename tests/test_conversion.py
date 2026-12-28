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
