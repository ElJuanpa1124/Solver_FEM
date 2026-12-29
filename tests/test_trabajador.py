import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from myonx.aplicacion.trabajador import ejecutar
from myonx.aplicacion.vigia import Guardados
from myonx.geometria import SolidModel
from myonx.mallador import Mallador

EJEMPLOS = Path(__file__).parent.parent / "ejemplos"


def correr(tmp_path, codigo, modo="solve"):
    guion = tmp_path / "modelo ñ.py"
    guion.write_text(codigo, encoding="utf-8")
    bien = ejecutar(guion, tmp_path / "escena", modo)
    escena = pickle.loads((tmp_path / "escena").read_bytes())
    assert bien == (escena["error"] is None)
    return escena


@pytest.mark.parametrize("nombre", ["solid_bracket", "split_block", "brake_disk"])
def test_cada_expresion_elige_solo_esa_entidad(tmp_path, nombre):
    codigo = (EJEMPLOS / f"{nombre}.py").read_text(encoding="utf-8")
    modelos = []
    original = SolidModel.__init__
    SolidModel.__init__ = lambda self, *a, **k: (original(self, *a, **k), modelos.append(self))[0]
    try:
        escena = correr(tmp_path, codigo, "geometria")
    finally:
        SolidModel.__init__ = original
    (dibujo,), (m,) = escena["modelos"], modelos
    espacio = {dibujo["variable"]: m}
    for c in dibujo["bodies"]:
        espacio[c["variable"]] = next(x for x in m.bodies if x.name == c["name"])
    assert len(dibujo["expresiones"]) == len(dibujo["dimensions"]) + len(dibujo["vertices"])
    for (_, i), texto in dibujo["expresiones"].items():
        assert eval(texto, espacio).ids == {i}, texto
    assert set(dibujo["cara"]) == {i for d, i in dibujo["dimensions"] if d == 2}


CUBO = """
from myonx import SolidModel
m = SolidModel()
c = m.box((0, 0, 0), (1, 1, 1))
m.material("acero", 200e9, 0.3)
m.mesh_settings(0.5)
m.support(m.faces(x="min"))
m.force(m.faces(x="max"), (1e6, 0, 0))
r = m.solve()
print("fin")
"""


def test_modos(tmp_path, capsys):
    e = correr(tmp_path, CUBO, "geometria")
    assert e["modelos"][0]["mallas"] == {} and not e["resultados"]
    assert [x["clase"] for x in e["modelos"][0]["marcas"]] == ["support", "load"]
    e = correr(tmp_path, CUBO, "mesh")
    assert e["modelos"][0]["mallas"][""]["quality"]["minimum"] > 0 and not e["resultados"]
    assert "\nfin\n" not in capsys.readouterr().out
    e = correr(tmp_path, CUBO)
    (r,) = e["resultados"]
    assert r["titulo"] == "r" and r["campos"]["ux"].max() == pytest.approx(5e-6, rel=0.1)
    assert "\nfin\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    "malo, texto",
    [("m.fillet(c, m.edges(x=5), 1)", "is empty"), ("1 / 0", "ZeroDivisionError"), ("m.box(", "syntax error")],
)
def test_error_con_su_linea(tmp_path, malo, texto):
    e = correr(tmp_path, "\n".join([*CUBO.splitlines()[:4], malo, ""]))
    assert e["error"]["linea"] == 5 and texto in e["error"]["texto"]


def test_barras(tmp_path):
    e = correr(tmp_path, (EJEMPLOS / "space_frame.py").read_text(encoding="utf-8"))
    r = e["resultados"][0]
    assert r["clase"] == "barras" and len(r["points"]) == 21 * len(e["modelos"][0]["elements"])
    assert np.isfinite(r["u"]).all()


@pytest.mark.parametrize(
    "cuerpo",
    [
        "c = m.cylinder((0, 0, 0), 'z', 2, 5)\nm.subtract(c, m.cylinder((0, 0, -1), 'z', 1, 7))",
        "c = m.sphere((0, 0, 0), 1)\nd = m.torus((5, 0, 0), 2, 0.5)\ne = m.cone((0, 9, 0), (0, 0, 2), 1, 0)",
        "a = m.box((0, 0, 0), (1, 1, 1))\nb = m.box((1, 0, 0), (1, 1, 1))",
        "a = m.box((0, 0, 0), (1, 1, 1))\np = m.split(a, (0.3, 0, 0), 'x')",
        "a = m.box((0, 0, 0), (1, 2, 3))\nm.rotate(a, point=(0, 0, 0), axis=(1, 1, 0), angle=33)",
    ],
)
def test_expresiones_en_formas_variadas(tmp_path, cuerpo):
    codigo = f"from myonx import SolidModel\nm = SolidModel()\n{cuerpo}\n"
    escena = correr(tmp_path, codigo, "geometria")
    assert escena["error"] is None
    (g,) = escena["modelos"]
    assert len(g["expresiones"]) == len(g["dimensions"]) + len(g["vertices"])
    espacio = {}
    exec(codigo, espacio)
    for (_, i), texto in g["expresiones"].items():
        assert eval(texto, espacio).ids == {i}, texto
    espacio["m"].close()


def test_las_aristas_de_una_caja_siguen_a_sus_medidas(tmp_path):
    g = correr(tmp_path, "\n".join(CUBO.splitlines()[:4]), "geometria")["modelos"][0]
    assert not any("near" in e for e in g["expresiones"].values())


def test_sys_exit_con_mensaje_es_un_error(tmp_path):
    assert "datos malos" in correr(tmp_path, "import sys\nsys.exit('datos malos')")["error"]["texto"]
    assert correr(tmp_path, "import sys\nsys.exit()")["error"] is None


# ---- dos análisis, cada uno con su malla ---------------------------------------------
PLACA = """from myonx import SolidModel
m = SolidModel()
c = m.box((0, 0, 0), (4, 1, 1))
m.material("x", 200e9, 0.3, conductivity=50, expansion=1e-5)
m.analysis("thermal")
m.mesh_settings(0.6)
m.temperature(m.faces(x="min"), 100)
m.temperature(m.faces(x="max"), 20)
termico = m.solve_thermal()
print(f"media {termico}")
m.analysis("structural")
m.mesh_settings(0.35)
m.support(m.faces(x="min"))
m.apply_temperature(termico, stress_free=20)
r = m.solve()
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
    assert resumen(correr_apartado(tmp_path, PLACA, "mesh", "thermal")) == ({"thermal"}, [])
    # La malla estructural no obliga a resolver el térmico.
    assert resumen(correr_apartado(tmp_path, PLACA, "mesh", "structural")) == ({"structural"}, [])
    assert not list((tmp_path / "guardados").glob("termico-*"))
    assert resumen(correr_apartado(tmp_path, PLACA, "solve", "thermal")) == ({"thermal"}, ["termico"])
    capsys.readouterr()
    e = correr_apartado(tmp_path, PLACA, "temperaturas", "structural")
    assert resumen(e) == ({"structural"}, ["termico", "Mapped temperature"])
    T = e["resultados"][1]
    assert T["campos"]["T"] == pytest.approx(100 - 20 * T["mesh"]["points"][:, 0])
    assert len(T["mesh"]["points"]) != len(e["resultados"][0]["mesh"]["points"])
    salida = capsys.readouterr().out
    assert "temperatures already computed" in salida and "Stiffness" not in salida
    e = correr_apartado(tmp_path, PLACA, "solve", "structural")
    todo = correr_apartado(tmp_path, PLACA, "solve", "")
    assert resumen(todo) == ({"thermal", "structural"}, ["termico", "r"])
    assert e["resultados"][1]["campos"]["vm"] == pytest.approx(todo["resultados"][1]["campos"]["vm"], rel=1e-6)


@pytest.fixture
def mallados(monkeypatch):
    """Cuántas veces se malló de verdad."""
    veces, generar = [], Mallador.generar
    monkeypatch.setattr(Mallador, "generar", lambda *a: (veces.append(1), generar(*a))[1])
    return veces


PIEZA = """
from myonx import SolidModel
d = 0.3
m = SolidModel()
a = m.box((0, 0, 0), (1, 1, 1))
m.subtract(a, m.cylinder((0.5, 0.5, -1), "z", d, 3))
b = m.box((1, 0, 0), (1, 1, 1))
m.bond(a, b)
m.material("steel", 200e9, 0.3)
m.mesh_settings(0.4)
m.refine(m.faces(radius=d), 0.2)
m.mapped_mesh(b, 2, 2, 2)
m.support(m.faces(x="min"))
m.force(m.faces(x="max"), (1e6, 0, 0))
r = m.solve()
"""


def test_resolver_no_repite_la_malla(tmp_path, mallados, capsys):
    malla = correr_apartado(tmp_path, PIEZA, "mesh", "structural")["modelos"][0]["mallas"]
    assert len(mallados) == 1
    capsys.readouterr()
    e = correr_apartado(tmp_path, PIEZA, "solve", "structural")
    salida = capsys.readouterr().out
    assert len(mallados) == 1 and "already generated" in salida and "Info" not in salida
    (m1,), (m2,) = malla.values(), e["modelos"][0]["mallas"].values()
    assert np.array_equal(m1["points"], m2["points"])
    # Las cargas, los apoyos y los materiales no tocan la malla.
    otro = correr_apartado(tmp_path, PIEZA.replace("1e6", "2e6").replace("200e9", "100e9"), "solve", "structural")
    assert len(mallados) == 1
    assert otro["resultados"][0]["u"] == pytest.approx(4 * e["resultados"][0]["u"], rel=1e-6, abs=1e-15)
    # Y resolver con la malla guardada da lo mismo que mallar otra vez.
    for r in (tmp_path / "guardados").iterdir():
        r.unlink()
    de_nuevo = correr_apartado(tmp_path, PIEZA, "solve", "structural")
    assert len(mallados) == 2
    assert np.array_equal(de_nuevo["resultados"][0]["u"], e["resultados"][0]["u"])


@pytest.mark.parametrize(
    "antes, despues",
    [
        ("d = 0.3", "d = 0.31"),
        ("settings(0.4)", "settings(0.4, order=1)"),
        ("settings(0.4)", "settings(0.35)"),
        ("d), 0.2)", "d), 0.15)"),
        ("faces(radius=d), 0.2", "faces(z='min'), 0.2"),
        ("b, 2, 2, 2)", "b, 3, 2, 2)"),
        ("m.support", "m.inflation(m.faces(a, x=0), 0.05, 2)\nm.support"),
        ("m.support", "m.divide_edges(m.edges(a, x=0, y=0), 7)\nm.support"),
        ("m.support", "m.move(a, b, vector=(1, 0, 0))\nm.support"),
    ],
)
def test_lo_que_cambia_la_malla_la_repite(tmp_path, mallados, antes, despues):
    correr_apartado(tmp_path, PIEZA, "mesh", "structural")
    assert antes in PIEZA
    correr_apartado(tmp_path, PIEZA.replace(antes, despues), "mesh", "structural")
    assert len(mallados) == 2


def test_mallas_por_partes_y_archivo_de_malla(tmp_path, mallados):
    fin = PIEZA.index("m.support")
    codigo = PIEZA[:fin] + "m.generate_mesh(b)\nm.generate_mesh(a)\nm.export_cad('uno.msh')\n" + PIEZA[fin:]

    def contenido():
        """Posiciones de los nodos; sus números sí pueden cambiar."""
        return np.array([x.split() for x in Path("uno.msh").read_text().split("\n") if x.count(" ") == 2 and "." in x], float)

    aqui = os.getcwd()
    os.chdir(tmp_path)
    try:
        correr_apartado(tmp_path, codigo, "solve", "structural")
        uno, n = contenido(), len(mallados)
        Path("uno.msh").unlink()
        correr_apartado(tmp_path, codigo, "solve", "structural")
        # Gmsh no hizo la malla en esta corrida, pero el archivo sale igual.
        assert len(mallados) == n == 2 and len(uno) > 1000 and np.array_equal(contenido(), uno)
    finally:
        os.chdir(aqui)


def test_resolver_todo_reutiliza_las_dos_mallas(tmp_path, mallados):
    # Con caras curvas y el tamaño automático, mallar cambia un poco las cajas que mide Gmsh.
    codigo = PLACA.replace("m.mesh_settings(0.35)\n", "m.refine(m.faces(x='min'), 0.1)\n")
    codigo = codigo.replace("m.analysis(\"thermal\")", "m.fillet(c, m.edges(c, direction='z'), 0.2)\nm.analysis(\"thermal\")")
    assert "fillet" in codigo and "refine" in codigo
    correr_apartado(tmp_path, codigo, "solve", "")
    assert len(mallados) == 2
    correr_apartado(tmp_path, codigo, "solve", "")
    assert len(mallados) == 2


def test_una_malla_guardada_que_no_se_lee_se_repite(tmp_path, mallados):
    correr_apartado(tmp_path, PIEZA, "mesh", "structural")
    for r in (tmp_path / "guardados").iterdir():
        r.write_bytes(b"nada")
    correr_apartado(tmp_path, PIEZA, "mesh", "structural")
    assert len(mallados) == 2


def test_si_no_se_puede_guardar_se_malla_como_siempre(tmp_path, mallados, monkeypatch):
    def no(*a, **k):
        raise PermissionError("locked")

    with monkeypatch.context() as mp:
        mp.setattr("myonx.aplicacion.vigia.os.replace", no)
        mp.setattr(Path, "unlink", no)
        g = Guardados(tmp_path)
        g.guardar("malla-1", 3)
        assert g.leer("malla-1") is None
    with monkeypatch.context() as mp:
        mp.setattr("myonx.huella.tempfile.TemporaryDirectory", no)
        correr_apartado(tmp_path, PIEZA, "solve", "structural")
    assert len(mallados) == 1


def test_un_modulo_que_usa_gmsh_por_su_cuenta(tmp_path, mallados, monkeypatch):
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "ayuda_gmsh_x.py").write_text("import gmsh\ngmsh.option.setNumber('Mesh.Smoothing', 1)\n")
    codigo = "import ayuda_gmsh_x\n" + PIEZA
    try:
        correr_apartado(tmp_path, codigo, "mesh", "structural")
        correr_apartado(tmp_path, codigo, "mesh", "structural")
        assert len(mallados) == 2
    finally:
        sys.modules.pop("ayuda_gmsh_x", None)


def test_las_temperaturas_guardadas_caducan(tmp_path, capsys):
    (tmp_path / "dato.txt").write_text("100")
    codigo = PLACA.replace('"min"), 100)', '"min"), float(open("dato.txt").read()))')
    aqui = os.getcwd()
    os.chdir(tmp_path)
    try:
        def maxima(c):
            return correr_apartado(tmp_path, c, "solve", "structural")["resultados"][0]["campos"]["T"].max()

        assert maxima(codigo) == pytest.approx(100)
        capsys.readouterr()
        # Un cambio en la parte estructural no las toca; uno en lo térmico o en un archivo leído, sí.
        maxima(codigo.replace("0.35", "0.4"))
        assert "already computed" in capsys.readouterr().out
        (tmp_path / "dato.txt").write_text("1500")
        assert maxima(codigo) == pytest.approx(1500)
        assert maxima(codigo.replace("), 20)", "), 3000)")) == pytest.approx(3000)
        assert "already computed" not in capsys.readouterr().out
    finally:
        os.chdir(aqui)


def test_un_script_que_usa_los_numeros_del_termico(tmp_path):
    codigo = PLACA.replace("m.mesh_settings(0.35)", "m.mesh_settings(0.35 if termico.T.max() > 50 else 0.9)")
    e = correr_apartado(tmp_path, codigo, "mesh", "structural")
    assert len(e["modelos"][0]["mallas"]["structural"]["points"]) > 400
    # Sin temperaturas, la geometría se dibuja hasta donde se puede.
    e = correr_apartado(tmp_path, codigo.replace("0.6", "0.7"), "geometria", "")
    assert len(e["modelos"][0]["triangles"]) and len(e["modelos"][0]["marcas"]) == 2


def test_no_escribe_archivos_con_resultados_que_faltan(tmp_path):
    archivo = tmp_path / "salida.txt"
    codigo = PLACA.replace("print(", f"open({str(archivo)!r}, 'w').write(")
    archivo.write_text("lo que había")
    correr_apartado(tmp_path, codigo, "geometria", "")
    assert archivo.read_text() == "lo que había"
    correr_apartado(tmp_path, codigo, "solve", "thermal")
    assert archivo.read_text() != "lo que había"


def test_la_consola_cuenta_cada_comando(tmp_path, capsys):
    codigo = PLACA + "for i in range(8):\n    m.faces(x=0), m.refine(m.faces(x='min'), 0.1 + i)\nm.assign('no', c)\n"
    guion, salida = tmp_path / "placa.py", tmp_path / "escena"
    guion.write_text(codigo, encoding="utf-8")
    assert not ejecutar(guion, salida, "solve")
    texto = capsys.readouterr()
    for esperado in (
        "[line 3] m.box((0, 0, 0), (4, 1, 1))  ✓", "[line 9] m.solve_thermal()", "Structural mesh ready:", "Temperatures mapped",
        "Stiffness:", "Solution ready", "and 5 more times  ✓", "[line 18] m.assign('no', c)  ✗ failed",
    ):  # fmt: skip
        assert esperado in texto.out, esperado
    assert "✗ Line 18: material 'no' does not exist" in texto.err


# ---- scripts que mezclan los cálculos --------------------------------------------------
BASE = PLACA[: PLACA.index("m.analysis")]
CARGAS = 'm.temperature(m.faces(x="min"), 100), m.temperature(m.faces(x="max"), 20), m.support(m.faces(x="min"))\n'


def tmax(e):
    return [round(float(r["campos"]["T"].max())) for r in e["resultados"] if r["clase"] == "thermal"]


def test_el_termico_se_alcanza_despues_de_un_calculo_estructural(tmp_path):
    codigo = BASE + CARGAS + "m.mesh_settings(0.9)\nr = m.solve()\nt = m.solve_thermal()\n"
    e = correr_apartado(tmp_path, codigo, "solve", "thermal")
    assert [r["titulo"] for r in e["resultados"]] == ["t"]
    # Aunque el script use en medio los números de los esfuerzos.
    e = correr_apartado(tmp_path, codigo.replace("t =", "print(r.maximum('vm'))\nt ="), "solve", "thermal")
    assert tmax(e) == [100]
    codigo += "m.apply_temperature(t, 20)\nr2 = m.solve()\n"
    e = correr_apartado(tmp_path, codigo, "temperaturas", "structural")
    assert tmax(e) == [100, 100] and e["resultados"][1]["titulo"] == "Mapped temperature"


def test_ciclos_y_varios_modelos(tmp_path):
    codigo = BASE + "m.mesh_settings(0.9), m.support(m.faces(x='min'))\n"
    codigo += (
        "def paso(T):\n    m.clear_thermal_loads()\n    m.temperature(m.faces(x='max'), 0)\n    m.temperature(m.faces(x='min'), T)\n    t = m.solve_thermal()\n"
        "    m.apply_temperature(t, 20)\n    return t, m.solve()\nfor T in (100, 200, 300):\n    t, r = paso(T)\n"
    )
    assert tmax(correr_apartado(tmp_path, codigo, "solve", "thermal")) == [100, 200, 300]
    assert tmax(correr_apartado(tmp_path, codigo, "temperaturas", "structural"))[-1] == 300
    otro = PLACA.replace("m = ", "n = ").replace("m.", "n.").replace("100)", "500)")
    e = correr_apartado(tmp_path, PLACA + otro, "solve", "thermal")
    assert tmax(e) == [100, 500] and [r["model"] for r in e["resultados"]] == [0, 1]


def test_la_malla_estructural_no_es_la_termica(tmp_path):
    codigo = BASE + CARGAS + "m.mesh_settings(0.9)\n{0}t = m.solve_thermal()\n{1}m.mesh_settings(0.4)\n{0}r = m.solve()\n"
    tamanos = set()
    for a in ("", "m.generate_mesh()\n"):
        for b in ("", "x = round(t.T.max(), 1) // 2\n", "try:\n    x = float(t.T.max())\nexcept:\n    x = 0\n"):
            e = correr_apartado(tmp_path, codigo.format(a, b), "mesh", "structural")
            tamanos.add(len(e["modelos"][0]["mallas"][""]["points"]))
    assert len(tamanos) == 1 and tamanos.pop() > 700
    e = correr_apartado(tmp_path, codigo.format("m.generate_mesh()\n", ""), "mesh", "thermal")
    assert len(e["modelos"][0]["mallas"][""]["points"]) < 300


def test_no_guarda_numeros_falsos_si_el_script_atrapa_todo(tmp_path):
    codigo = PLACA.replace(
        'm.analysis("structural")\n',
        'm.analysis("structural")\ntry:\n    L = float(termico.T.max())\nexcept:\n    L = 0\nd = m.box((9, 0, 0), (1 + L, 1, 1))\n',
    )
    e = correr_apartado(tmp_path, codigo, "mesh", "structural")
    assert e["modelos"][0]["bodies"][1]["volume"] == pytest.approx(101)


# ---- archivos de salida ------------------------------------------------------------------
def test_carpeta_de_salida(tmp_path, capsys):
    guion, escena, carpeta = tmp_path / "placa ñ.py", tmp_path / "escena", tmp_path / "placa ñ_results"
    guion.write_text(PLACA, encoding="utf-8")

    def resolver(apartado, codigo=PLACA, modo="solve"):
        guion.write_text(codigo, encoding="utf-8")
        return ejecutar(guion, escena, modo, None, apartado, tmp_path / "guardados", carpeta)

    assert resolver("", modo="mesh") and not carpeta.exists()
    assert resolver("thermal")
    termicos = {"files.json", "thermal.out", "thermal_termico.myx", "thermal_termico.vtk", "thermal_termico.csv"}
    assert {p.name for p in carpeta.iterdir()} == termicos
    texto = (carpeta / "thermal.out").read_text(encoding="utf-8")
    assert "m.solve_thermal()" in texto and "Steady state:" in texto and "Temperature: 20 to 100" in texto
    assert resolver("structural", PLACA.replace("r = m", "caso_1 = m"))
    assert {p.name for p in carpeta.iterdir()} == termicos | {
        "structural.out", "structural_caso_1.myx", "structural_caso_1.vtk", "structural_caso_1.csv",
    }  # fmt: skip
    # Un resultado que ya no está en el script no se queda, y un error conserva su consola.
    assert resolver("structural") and not (carpeta / "structural_caso_1.vtk").exists()
    assert (carpeta / "structural_r.vtk").exists()
    capsys.readouterr()
    assert not resolver("", PLACA + "m.force(m.faces(x=9), (1, 0, 0))\nm.solve()\n")
    assert "is empty" in (carpeta / "solve.out").read_text(encoding="utf-8") and "is empty" in capsys.readouterr().err


def test_archivos_que_lee_el_script(tmp_path):
    from myonx.archivos import plantilla

    (tmp_path / "k.csv").write_text(plantilla("conductivity"))
    codigo = PLACA.replace("conductivity=50", 'conductivity="k.csv"')
    e = correr_apartado(tmp_path, codigo, "solve", "structural")
    # Las temperaturas guardadas caducan si cambia el archivo del material.
    (tmp_path / "k.csv").write_text(plantilla("conductivity").replace("47", "4700"))
    otro = correr_apartado(tmp_path, codigo, "solve", "structural")
    assert abs(otro["resultados"][0]["campos"]["T"] - e["resultados"][0]["campos"]["T"]).max() > 1
    codigo = BASE + "m.mesh_settings(0.5), m.support(m.faces(x='min'))\nm.apply_temperature('thermal_t.myx', 20)\nr = m.solve()\n"
    termico = BASE + CARGAS + "m.mesh_settings(0.8)\nt = m.solve_thermal()\n"
    (tmp_path / "otro.py").write_text(termico)
    assert ejecutar(tmp_path / "otro.py", tmp_path / "e", "solve", None, "", None, tmp_path)
    (T,) = correr_apartado(tmp_path, codigo, "temperaturas", "structural")["resultados"]
    assert T["interpolada"] and T["campos"]["T"] == pytest.approx(100 - 20 * T["mesh"]["points"][:, 0], abs=0.3)


def test_la_carpeta_de_salida_respeta_lo_ajeno(tmp_path, capsys, monkeypatch):
    import os
    import shutil

    from myonx.salida import leer_termico

    guion, carpeta = tmp_path / "s.py", tmp_path / "s_results"

    def resolver(apartado, codigo):
        guion.write_text(codigo, encoding="utf-8")
        return ejecutar(guion, tmp_path / "e", "solve", None, apartado, None, carpeta)

    termico = BASE + CARGAS + "m.mesh_settings(0.8)\nt = m.solve_thermal()\n"
    assert resolver("thermal", termico)
    # Una copia del usuario se queda, y también el archivo que el script lee.
    shutil.copy(carpeta / "thermal_t.myx", carpeta / "thermal_t_100C.myx")
    lee = BASE + "m.support(m.faces(x='min'))\nm.apply_temperature('s_results/thermal_t.myx', 20)\nr = m.solve()\n"
    assert resolver("", lee) and resolver("", lee)
    assert (carpeta / "thermal_t.myx").exists() and (carpeta / "structural_r.csv").exists()
    # Si otro programa tiene abierto un archivo, los demás se actualizan y el mensaje dice cuál falta.
    reemplazar = os.replace

    def ocupado(a, b):
        if str(b).endswith("thermal_t.csv"):
            raise PermissionError(13, "in use")
        reemplazar(a, b)

    monkeypatch.setattr(os, "replace", ocupado)
    capsys.readouterr()
    assert resolver("thermal", termico.replace("100)", "900)"))
    assert "is using thermal_t.csv" in capsys.readouterr().out
    assert leer_termico(carpeta / "thermal_t.myx").T.max() == pytest.approx(900)
    assert leer_termico(carpeta / "thermal_t_100C.myx").T.max() == pytest.approx(100)
    assert not [p for p in carpeta.iterdir() if p.is_dir()]


def test_temperaturas_guardadas_caducan_si_cambia_un_myx(tmp_path):
    guion = tmp_path / "otro.py"

    def fuente(T):
        guion.write_text(BASE + CARGAS.replace("100", str(T)) + "m.mesh_settings(0.8)\nt = m.solve_thermal()\n")
        assert ejecutar(guion, tmp_path / "e", "solve", None, "", None, tmp_path)

    codigo = (
        BASE + "m.mesh_settings(0.8)\nm.support(m.faces(x='min'))\nm.apply_temperature(source='thermal_t.myx')\nr = m.solve()\n"
        "m.temperature(m.faces(x='min'), float(r.T.max())), m.temperature(m.faces(x='max'), 0)\nt = m.solve_thermal()\n"
        "m.apply_temperature(t, 20)\nr2 = m.solve()\n"
    )
    maximos = []
    for T in (100, 900):
        fuente(T)
        e = correr_apartado(tmp_path, codigo, "solve", "structural")
        maximos.append(e["resultados"][-1]["campos"]["T"].max())
    assert maximos == pytest.approx([100, 900])
