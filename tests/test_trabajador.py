import os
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
    assert e["modelos"][0]["mallas"] == {} and not e["resultados"]
    assert [x["clase"] for x in e["modelos"][0]["marcas"]] == ["apoyo", "carga"]
    e = correr(tmp_path, CUBO, "malla")
    assert e["modelos"][0]["mallas"][""]["calidad"]["minima"] > 0 and not e["resultados"]
    assert "\nfin\n" not in capsys.readouterr().out
    e = correr(tmp_path, CUBO)
    (r,) = e["resultados"]
    assert r["titulo"] == "r" and r["campos"]["ux"].max() == pytest.approx(5e-6, rel=0.1)
    assert "\nfin\n" in capsys.readouterr().out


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


# ---- dos análisis, cada uno con su malla ---------------------------------------------
PLACA = """from estructural import ModeloSolido
m = ModeloSolido()
c = m.caja((0, 0, 0), (4, 1, 1))
m.material("x", 200e9, 0.3, conductividad=50, dilatacion=1e-5)
m.analisis("termico")
m.mallado(0.6)
m.temperatura(m.caras(x="min"), 100)
m.temperatura(m.caras(x="max"), 20)
termico = m.resolver_termico()
print(f"media {termico}")
m.analisis("estructural")
m.mallado(0.35)
m.apoyo(m.caras(x="min"))
m.aplicar_temperatura(termico, sin_esfuerzos=20)
r = m.resolver()
"""


def correr_apartado(tmp_path, codigo, modo, apartado):
    guion, salida = tmp_path / "placa.py", tmp_path / "escena"
    guion.write_text(codigo, encoding="utf-8")
    ejecutar(guion, salida, modo, None, apartado, tmp_path / "guardados")
    with open(salida, "rb") as f:
        e = pickle.load(f)
    assert e["error"] is None, e["error"]
    return e


def resumen(e):
    return set(e["modelos"][0]["mallas"]), [r["titulo"] for r in e["resultados"]]


def test_cada_analisis_con_su_malla(tmp_path, capsys):
    e = correr_apartado(tmp_path, PLACA, "geometria", "")
    assert resumen(e) == (set(), []) and len(e["modelos"][0]["marcas"]) == 3
    assert resumen(correr_apartado(tmp_path, PLACA, "malla", "termico")) == ({"termico"}, [])
    # La malla estructural no obliga a resolver el térmico.
    assert resumen(correr_apartado(tmp_path, PLACA, "malla", "estructural")) == ({"estructural"}, [])
    assert not list((tmp_path / "guardados").iterdir())
    assert resumen(correr_apartado(tmp_path, PLACA, "resolver", "termico")) == ({"termico"}, ["termico"])
    capsys.readouterr()
    e = correr_apartado(tmp_path, PLACA, "temperaturas", "estructural")
    assert resumen(e) == ({"estructural"}, ["termico", "Temperatura interpolada"])
    T = e["resultados"][1]
    assert T["campos"]["T"] == pytest.approx(100 - 20 * T["malla"]["puntos"][:, 0])
    assert len(T["malla"]["puntos"]) != len(e["resultados"][0]["malla"]["puntos"])
    salida = capsys.readouterr().out
    assert "temperaturas ya calculadas" in salida and "Rigidez" not in salida
    e = correr_apartado(tmp_path, PLACA, "resolver", "estructural")
    todo = correr_apartado(tmp_path, PLACA, "resolver", "")
    assert resumen(todo) == ({"termico", "estructural"}, ["termico", "r"])
    assert e["resultados"][1]["campos"]["vm"] == pytest.approx(todo["resultados"][1]["campos"]["vm"], rel=1e-6)


def test_las_temperaturas_guardadas_caducan(tmp_path, capsys):
    (tmp_path / "dato.txt").write_text("100")
    codigo = PLACA.replace('"min"), 100)', '"min"), float(open("dato.txt").read()))')
    aqui = os.getcwd()
    os.chdir(tmp_path)
    try:
        def maxima(c):
            return correr_apartado(tmp_path, c, "resolver", "estructural")["resultados"][0]["campos"]["T"].max()

        assert maxima(codigo) == pytest.approx(100)
        capsys.readouterr()
        # Un cambio en la parte estructural no las toca; uno en lo térmico o en un archivo leído, sí.
        maxima(codigo.replace("0.35", "0.4"))
        assert "ya calculadas" in capsys.readouterr().out
        (tmp_path / "dato.txt").write_text("1500")
        assert maxima(codigo) == pytest.approx(1500)
        assert maxima(codigo.replace("), 20)", "), 3000)")) == pytest.approx(3000)
        assert "ya calculadas" not in capsys.readouterr().out
    finally:
        os.chdir(aqui)


def test_un_script_que_usa_los_numeros_del_termico(tmp_path):
    codigo = PLACA.replace("m.mallado(0.35)", "m.mallado(0.35 if termico.T.max() > 50 else 0.9)")
    e = correr_apartado(tmp_path, codigo, "malla", "estructural")
    assert len(e["modelos"][0]["mallas"]["estructural"]["puntos"]) > 400
    # Sin temperaturas, la geometría se dibuja hasta donde se puede.
    e = correr_apartado(tmp_path, codigo.replace("0.6", "0.7"), "geometria", "")
    assert len(e["modelos"][0]["triangulos"]) and len(e["modelos"][0]["marcas"]) == 2


def test_no_escribe_archivos_con_resultados_que_faltan(tmp_path):
    archivo = tmp_path / "salida.txt"
    codigo = PLACA.replace("print(", f"open({str(archivo)!r}, 'w').write(")
    archivo.write_text("lo que había")
    correr_apartado(tmp_path, codigo, "geometria", "")
    assert archivo.read_text() == "lo que había"
    correr_apartado(tmp_path, codigo, "resolver", "termico")
    assert archivo.read_text() != "lo que había"


def test_la_consola_cuenta_cada_comando(tmp_path, capsys):
    codigo = PLACA + "for i in range(8):\n    m.caras(x=0), m.refinar(m.caras(x='min'), 0.1 + i)\nm.asignar('no', c)\n"
    guion, salida = tmp_path / "placa.py", tmp_path / "escena"
    guion.write_text(codigo, encoding="utf-8")
    assert not ejecutar(guion, salida, "resolver")
    texto = capsys.readouterr()
    for esperado in (
        "[línea 3] m.caja((0, 0, 0), (4, 1, 1))  ✓", "[línea 9] m.resolver_termico()", "Malla estructural lista:", "Temperaturas llevadas",
        "Rigidez:", "Solución lista", "y 5 veces más  ✓", "[línea 18] m.asignar('no', c)  ✗ falló",
    ):  # fmt: skip
        assert esperado in texto.out, esperado
    assert "✗ Línea 18: no existe el material" in texto.err


# ---- scripts que mezclan los cálculos --------------------------------------------------
BASE = PLACA[: PLACA.index("m.analisis")]
CARGAS = 'm.temperatura(m.caras(x="min"), 100), m.temperatura(m.caras(x="max"), 20), m.apoyo(m.caras(x="min"))\n'


def tmax(e):
    return [round(float(r["campos"]["T"].max())) for r in e["resultados"] if r["clase"] == "termico"]


def test_el_termico_se_alcanza_despues_de_un_calculo_estructural(tmp_path):
    codigo = BASE + CARGAS + "m.mallado(0.9)\nr = m.resolver()\nt = m.resolver_termico()\n"
    e = correr_apartado(tmp_path, codigo, "resolver", "termico")
    assert [r["titulo"] for r in e["resultados"]] == ["t"]
    # Aunque el script use en medio los números de los esfuerzos.
    e = correr_apartado(tmp_path, codigo.replace("t =", "print(r.maximo('vm'))\nt ="), "resolver", "termico")
    assert tmax(e) == [100]
    codigo += "m.aplicar_temperatura(t, 20)\nr2 = m.resolver()\n"
    e = correr_apartado(tmp_path, codigo, "temperaturas", "estructural")
    assert tmax(e) == [100, 100] and e["resultados"][1]["titulo"] == "Temperatura interpolada"


def test_ciclos_y_varios_modelos(tmp_path):
    codigo = BASE + "m.mallado(0.9), m.apoyo(m.caras(x='min'))\n"
    codigo += (
        "def paso(T):\n    m.quitar_cargas_termicas()\n    m.temperatura(m.caras(x='max'), 0)\n    m.temperatura(m.caras(x='min'), T)\n    t = m.resolver_termico()\n"
        "    m.aplicar_temperatura(t, 20)\n    return t, m.resolver()\nfor T in (100, 200, 300):\n    t, r = paso(T)\n"
    )
    assert tmax(correr_apartado(tmp_path, codigo, "resolver", "termico")) == [100, 200, 300]
    assert tmax(correr_apartado(tmp_path, codigo, "temperaturas", "estructural"))[-1] == 300
    otro = PLACA.replace("m = ", "n = ").replace("m.", "n.").replace("100)", "500)")
    e = correr_apartado(tmp_path, PLACA + otro, "resolver", "termico")
    assert tmax(e) == [100, 500] and [r["modelo"] for r in e["resultados"]] == [0, 1]


def test_la_malla_estructural_no_es_la_termica(tmp_path):
    codigo = BASE + CARGAS + "m.mallado(0.9)\n{0}t = m.resolver_termico()\n{1}m.mallado(0.4)\n{0}r = m.resolver()\n"
    tamanos = set()
    for a in ("", "m.mallar()\n"):
        for b in ("", "x = round(t.T.max(), 1) // 2\n", "try:\n    x = float(t.T.max())\nexcept:\n    x = 0\n"):
            e = correr_apartado(tmp_path, codigo.format(a, b), "malla", "estructural")
            tamanos.add(len(e["modelos"][0]["mallas"][""]["puntos"]))
    assert len(tamanos) == 1 and tamanos.pop() > 700
    e = correr_apartado(tmp_path, codigo.format("m.mallar()\n", ""), "malla", "termico")
    assert len(e["modelos"][0]["mallas"][""]["puntos"]) < 300


def test_no_guarda_numeros_falsos_si_el_script_atrapa_todo(tmp_path):
    codigo = PLACA.replace(
        'm.analisis("estructural")\n',
        'm.analisis("estructural")\ntry:\n    L = float(termico.T.max())\nexcept:\n    L = 0\nd = m.caja((9, 0, 0), (1 + L, 1, 1))\n',
    )
    e = correr_apartado(tmp_path, codigo, "malla", "estructural")
    assert e["modelos"][0]["cuerpos"][1]["volumen"] == pytest.approx(101)
