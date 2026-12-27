import pickle
from pathlib import Path

import numpy as np
import pytest

from estructural.aplicacion.trabajador import ejecutar
from estructural.geometria import ModeloSolido

EJEMPLOS = Path(__file__).parent.parent / "ejemplos"


def correr(tmp_path, codigo, modo="resolver"):
    guion = tmp_path / "modelo ñ.py"
    guion.write_text(codigo, encoding="utf-8")
    bien = ejecutar(guion, tmp_path / "escena", modo)
    escena = pickle.loads((tmp_path / "escena").read_bytes())
    assert bien == (escena["error"] is None)
    return escena


@pytest.mark.parametrize("nombre", ["mensula_solida", "bloque_partido", "disco_de_freno"])
def test_cada_expresion_elige_solo_esa_entidad(tmp_path, nombre):
    codigo = (EJEMPLOS / f"{nombre}.py").read_text(encoding="utf-8")
    modelos = []
    original = ModeloSolido.__init__
    ModeloSolido.__init__ = lambda self, *a, **k: (original(self, *a, **k), modelos.append(self))[0]
    try:
        escena = correr(tmp_path, codigo, "geometria")
    finally:
        ModeloSolido.__init__ = original
    (dibujo,), (m,) = escena["modelos"], modelos
    espacio = {dibujo["variable"]: m}
    for c in dibujo["cuerpos"]:
        espacio[c["variable"]] = next(x for x in m.cuerpos if x.nombre == c["nombre"])
    assert len(dibujo["expresiones"]) == len(dibujo["medidas"]) + len(dibujo["vertices"])
    for (_, i), texto in dibujo["expresiones"].items():
        assert eval(texto, espacio).ids == {i}, texto
    assert set(dibujo["cara"]) == {i for d, i in dibujo["medidas"] if d == 2}


CUBO = """
from estructural import ModeloSolido
m = ModeloSolido()
c = m.caja((0, 0, 0), (1, 1, 1))
m.material("acero", 200e9, 0.3)
m.mallado(0.5)
m.apoyo(m.caras(x="min"))
m.fuerza(m.caras(x="max"), (1e6, 0, 0))
r = m.resolver()
print("fin")
"""


def test_modos(tmp_path, capsys):
    e = correr(tmp_path, CUBO, "geometria")
    assert e["modelos"][0]["malla"] is None and not e["resultados"]
    assert [x["clase"] for x in e["modelos"][0]["marcas"]] == ["apoyo", "carga"]
    e = correr(tmp_path, CUBO, "malla")
    assert e["modelos"][0]["malla"] and e["modelos"][0]["calidad"]["minima"] > 0 and not e["resultados"]
    assert "fin" not in capsys.readouterr().out
    e = correr(tmp_path, CUBO)
    (r,) = e["resultados"]
    assert r["titulo"] == "r" and r["campos"]["ux"].max() == pytest.approx(5e-6, rel=0.1)
    assert "fin" in capsys.readouterr().out


@pytest.mark.parametrize(
    "malo, texto",
    [("m.redondear(c, m.aristas(x=5), 1)", "vacía"), ("1 / 0", "ZeroDivisionError"), ("m.caja(", "error de sintaxis")],
)
def test_error_con_su_linea(tmp_path, malo, texto):
    e = correr(tmp_path, "\n".join([*CUBO.splitlines()[:4], malo, ""]))
    assert e["error"]["linea"] == 5 and texto in e["error"]["texto"]


def test_barras(tmp_path):
    e = correr(tmp_path, (EJEMPLOS / "portico_3d.py").read_text(encoding="utf-8"))
    r = e["resultados"][0]
    assert r["clase"] == "barras" and len(r["puntos"]) == 21 * len(e["modelos"][0]["elementos"])
    assert np.isfinite(r["u"]).all()


@pytest.mark.parametrize(
    "cuerpo",
    [
        "c = m.cilindro((0, 0, 0), 'z', 2, 5)\nm.restar(c, m.cilindro((0, 0, -1), 'z', 1, 7))",
        "c = m.esfera((0, 0, 0), 1)\nd = m.toro((5, 0, 0), 2, 0.5)\ne = m.cono((0, 9, 0), (0, 0, 2), 1, 0)",
        "a = m.caja((0, 0, 0), (1, 1, 1))\nb = m.caja((1, 0, 0), (1, 1, 1))",
        "a = m.caja((0, 0, 0), (1, 1, 1))\np = m.partir(a, (0.3, 0, 0), 'x')",
        "a = m.caja((0, 0, 0), (1, 2, 3))\nm.girar(a, punto=(0, 0, 0), eje=(1, 1, 0), angulo=33)",
    ],
)
def test_expresiones_en_formas_variadas(tmp_path, cuerpo):
    codigo = f"from estructural import ModeloSolido\nm = ModeloSolido()\n{cuerpo}\n"
    escena = correr(tmp_path, codigo, "geometria")
    assert escena["error"] is None
    (g,) = escena["modelos"]
    assert len(g["expresiones"]) == len(g["medidas"]) + len(g["vertices"])
    espacio = {}
    exec(codigo, espacio)
    for (_, i), texto in g["expresiones"].items():
        assert eval(texto, espacio).ids == {i}, texto
    espacio["m"].cerrar()


def test_las_aristas_de_una_caja_siguen_a_sus_medidas(tmp_path):
    g = correr(tmp_path, "\n".join(CUBO.splitlines()[:4]), "geometria")["modelos"][0]
    assert not any("cerca" in e for e in g["expresiones"].values())


def test_sys_exit_con_mensaje_es_un_error(tmp_path):
    assert "malos" in correr(tmp_path, "import sys\nsys.exit('datos malos')")["error"]["texto"]
    assert correr(tmp_path, "import sys\nsys.exit()")["error"] is None
