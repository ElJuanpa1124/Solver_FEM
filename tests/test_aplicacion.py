import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from myonx.aplicacion import catalogo, guion
from myonx.errores import ModelError
from myonx.geometria import SolidModel
from myonx.model import FrameModel

EJEMPLOS = Path(__file__).parent.parent / "ejemplos"


# ---- cambios al texto del script ------------------------------------------------------
def test_parametros_se_leen_y_se_cambian():
    codigo = 'ñ = "á"\nlargo, b = 1.5, -2  # ñandú\nn = 3\nx = largo * 2\nk = True\n'
    p = guion.parametros(codigo)
    assert [(x.nombre, x.texto) for x in p] == [("largo", "1.5"), ("b", "-2"), ("n", "3")]
    nuevo = guion.cambiar_parametro(codigo, p[1], "7e3")
    assert nuevo.split("\n")[1] == "largo, b = 1.5, 7e3  # ñandú"


def test_insertar_antes_del_calculo():
    codigo = "m = X()\nm.box()\n\n# Cálculo\nr = m.solve()\nprint(r)\n"
    nuevo, linea = guion.insertar(codigo, "m.support()")
    assert nuevo.split("\n")[linea - 1] == "m.support()" and linea == 4
    assert guion.insertar(codigo, "z", "final")[0].endswith("print(r)\nz\n")
    codigo = "m = X()\nt = m.solve_thermal()\nm.mesh_settings(1)\nr = m.solve()\n"
    assert guion.insertar(codigo, "a", "acoplar")[1] == 4
    assert guion.insertar(codigo, "a", "model")[1] == 2


@pytest.mark.parametrize(
    "codigo, variable, linea, texto",
    [
        ("def calcular(q):\n    return q.solve()\n\nm = X()\nr = calcular(m)\n", "m", 5, "a"),
        ("if __name__ == '__main__':\n    m = X()\n    m.b()\n    r = m.solve()\n", "m", 4, "    a"),
        ("for L in (1, 2):\n    m = X(L)\n    m.b()\nprint(1)\n", "m", 4, "    a"),
        ("def crear():\n    m = X()\n    return m\n\nq = crear()\nq.solve()\n", "q", 6, "a"),
        ("t = X()\nt.solve_thermal()\ne = X()\ne.b()\ne.solve()\n", "e", 5, "a"),
        ("m = X()\nm.b(1,\n    2)\nr = [m.solve(\n)]\n", "m", 4, "a"),
    ],
)
def test_insertar_en_scripts_con_bloques(codigo, variable, linea, texto):
    nuevo, n = guion.insertar(codigo, "a", "model", variable)
    assert (n, nuevo.split("\n")[n - 1]) == (linea, texto)
    compile(nuevo, "x", "exec")


def test_no_inserta_donde_no_puede():
    for codigo in ("def f():\n    m = X()\nf()\n", "m = (", ""):
        with pytest.raises(ModelError):
            guion.insertar(codigo, "a")


def test_nombres_y_modelo():
    assert guion.nombre_libre("box = 1\nbox2 = 3", "box") == "box3"
    assert guion.nombre_libre('m.analysis("box")  # box', "box") == "box"
    assert guion.variable_del_modelo("from e import FrameModel\nq = FrameModel('plane')") == ("q", "barras")
    assert guion.variable_del_modelo("a = (") is None


# ---- catálogo -------------------------------------------------------------------------------
@pytest.mark.parametrize("lista, clase", [(catalogo.SOLIDO, SolidModel), (catalogo.BARRAS, FrameModel)])
def test_los_comandos_existen_y_aceptan_sus_campos(lista, clase):
    for k in lista:
        firma = inspect.signature(getattr(clase, k.metodo))
        firma.bind(None, *(1 for c in k.campos if not c.clave), **{c.clave: 1 for c in k.campos if c.clave and not c.al_confirmar})
        relleno = {"body": "a", "bodies": "a, b", "faces": "m.faces()", "propiedad": "1", "edges": "m.edges()",
                   "points": "m.points()", "region": "m.faces()", "material": '"acero"', "termico": "t", "resultados": "a.myx", "nombre_material": "a", "section": '"viga"', "perfil": "IPE200", "elementos": "1, 2",
                   "file": r"C:\nuevo\pieza.step"}  # fmt: skip
        orden = catalogo.escribir(k, [c.defecto or relleno.get(c.tipo, "") for c in k.campos], "m", k.base)

        class Doble:
            faces = edges = points = lambda self: 1

            def __getattr__(self, nombre):
                assert nombre == k.metodo
                return lambda *a, **kw: firma.bind(None, *a, **kw)

        exec(orden, {"m": Doble(), "a": 1, "b": 2, "t": 4, "thermal": 3})


def test_formulario_rechaza_lo_que_no_se_entiende():
    k = next(k for k in catalogo.SOLIDO if k.metodo == "box")
    assert catalogo.escribir(k, ["0, 0, 0", "(a, b, 2*c)"], "m", "x") == "x = m.box((0, 0, 0), (a, b, 2*c))"
    assert catalogo.escribir(k, ["(1+1), 0, 0", "x"], "m") == "m.box(((1+1), 0, 0), x)"
    for malo in ("", "1, 2,, 3", "1; import os", "f(x=1, x=2)", "1) + (2"):
        with pytest.raises(ModelError):
            catalogo.escribir(k, ["0, 0, 0", malo], "m")


# ---- ventana ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ventana(tmp_path_factory):
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from myonx.aplicacion.ventana import Ventana

    app = QApplication.instance() or QApplication([])
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("ajustes")))
    v = Ventana()
    v.app = app
    v.show()
    esperar(v)
    yield v
    v.editor.document().setModified(False)
    v.close()


def esperar(v, segundos=60):
    fin = time.time() + segundos
    v.app.processEvents()
    while v._proceso is not None:
        assert time.time() < fin, "el cálculo no terminó"
        v.app.processEvents()
        time.sleep(0.005)
    v.app.processEvents()


def comando(v, titulo, **campos):
    lista = catalogo.SOLIDO if v.comandos.tipo == "solido" else catalogo.BARRAS
    k = next(k for k in lista if k.titulo == titulo)
    if v.comandos.tipo == "solido" and v.apartado not in k.apartados:
        v.poner_apartado(k.apartados[0])
    v.comandos.elegir(k)
    for c, e in zip(v.comandos.comando.campos, v.comandos.entradas):
        if c.etiqueta in campos:
            (e.setCurrentText if hasattr(e, "setCurrentText") else e.setText)(campos[c.etiqueta])


def test_modelar_y_resolver_con_la_ventana(ventana):
    v = ventana
    comando(v, "Box", Dimensions="4, 1, 1")
    v.comandos._agregar(), esperar(v)
    comando(v, "Define or edit a material")
    d = editar(v, "Young's modulus E")
    d.valor.setText("200e9")
    d.aceptar()
    v.comandos._agregar(), esperar(v)
    # Clic en la cara de enfrente: la vista mira desde +x.
    v.vista.view_yz()
    v.vista.render()
    comando(v, "Total force")
    w, h = v.vista.render_window.GetSize()
    v.vista.clic(w // 2, h // 2)
    assert v.comandos.entradas[0].text() == 'm.faces(x="max")'
    v.comandos._agregar(), esperar(v)
    comando(v, "Support", Region='m.faces(x="min")')
    v.comandos._agregar(), esperar(v)
    comando(v, "Structural analysis")
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    (r,) = v.escena["resultados"]
    assert r["campos"]["uz"].min() < 0 and v.que.currentText() == "Result: result"
    for k in range(v.campo.count()):
        v.campo.setCurrentIndex(k)
    v.corte.setCurrentIndex(2)
    v.bordes.setChecked(True)
    v.vista.clic(w // 2, h // 2)
    assert " at (" in v.estado.text()
    v.corte.setCurrentIndex(0)


def test_cambiar_un_parametro_y_deshacer(ventana):
    v = ventana
    v._cargar("from myonx import SolidModel\nL = 2.0\nm = SolidModel()\nc = m.box((0, 0, 0), (L, 1, 1))\n", None)
    esperar(v)
    v.tabla.item(0, 1).setText("5")
    esperar(v)
    assert "L = 5\n" in v.editor.codigo()
    assert v.escena["modelos"][0]["bodies"][0]["volume"] == pytest.approx(5)
    v.editor.undo()
    assert "L = 2.0\n" in v.editor.codigo()


def test_error_marca_la_linea_y_conserva_la_vista(ventana):
    v = ventana
    v.editor.poner(v.editor.codigo() + "m.fillet(c, m.edges(x=99), 1)\n")
    v.ejecutar("geometria"), esperar(v)
    assert v.editor.linea_error == 5 and "empty" in v.estado.text()


def test_la_seleccion_no_pasa_a_otra_vista(ventana):
    v = ventana
    v._cargar(
        "from myonx import SolidModel\np = 10\nm = SolidModel()\nc = m.box((0, 0, 0), (100, 20, 5))\n"
        "for i in range(3):\n    m.subtract(c, m.cylinder((15 + p * i, 10, -1), 'z', 2, 7))\n",
        None,
    )
    esperar(v)
    comando(v, "Pressure")
    esperar(v)
    v.vista.elegir([next(x for x, e in v._modelo()["expresiones"].items() if "((35, 10, 2.5)" in e)])
    v._selecciono()
    assert "((35, 10, 2.5)" in v.comandos.entradas[0].text() and "fixed coordinates" in v.estado.text()
    v.tabla.item(0, 1).setText("20")
    esperar(v)
    assert v.comandos.entradas[0].text() == ""
    v.editor.poner(v.editor.codigo().replace("p = 20", "p = 25"))
    assert v.aviso.isVisible()
    v.vista.elegir([(2, 1)])
    v._selecciono()
    assert v.vista.seleccion == [] and v.comandos.entradas[0].text() == ""


def test_malla_sin_calculo_y_varios_modelos(ventana):
    v = ventana
    v._cargar(
        "from myonx import SolidModel, FrameModel\na = SolidModel()\nc = a.box((0, 0, 0), (1, 1, 1))\n"
        "b = FrameModel()\nb.node(0)\n",
        None,
    )
    v.ejecutar("mesh"), esperar(v)
    assert v.que.currentText() == "Mesh of a"
    v.que.setCurrentText("Structure of b")
    assert v.comandos.modelo == "b" and v.comandos.tipo == "barras"
    v.ejecutar("solve"), esperar(v)
    assert "no analysis" in v.estado.text()


def test_guardar_sin_perder_nada(ventana, tmp_path, monkeypatch):
    v = ventana
    ruta = tmp_path / "ñu.py"
    original = "# dato:\u00a0uno\r\nx = 'a\u2028b'\r\n".encode()
    ruta.write_bytes(original)
    v.abrir(ruta), esperar(v)
    assert v.guardar() and ruta.read_bytes() == original
    respuestas = []
    monkeypatch.setattr(v, "_acepta", lambda p: (respuestas.append(p), False)[1])
    ruta.write_text("otro")
    assert not v.guardar() and ruta.read_text() == "otro" and "Another program" in respuestas[0]
    monkeypatch.setattr("myonx.aplicacion.ventana.QFileDialog.getSaveFileName", lambda *a: (str(tmp_path / "ñu"), ""))
    assert not v.guardar(True) and "already exists" in respuestas[1]
    assert [p.name for p in tmp_path.iterdir()] == ["ñu.py"]


def test_archivos_del_usuario_con_nombres_de_modulos(ventana, tmp_path):
    v = ventana
    (tmp_path / "myonx.py").write_text("raise RuntimeError\n")
    ruta = tmp_path / "random.py"
    ruta.write_text("from myonx import FrameModel\nm = FrameModel()\n")
    v.abrir(ruta), esperar(v)
    assert v.escena["error"] is None and v._modelo()["variable"] == "m"


def test_sonda_en_cuerpos_que_solo_se_tocan(ventana):
    v = ventana
    v._cargar(
        "from myonx import SolidModel\nm = SolidModel()\na = m.box((0, 0, 0), (1, 1, 1))\n"
        "b = m.box((1, 0, 0), (1, 1, 1))\nm.material('x', conductivity=1)\n"
        "m.temperature(m.faces(a), 100), m.temperature(m.faces(b), 0)\nr = m.solve_thermal()\n",
        None,
    )
    v.ejecutar("solve"), esperar(v)
    v.vista.view_xz()
    v.vista.render()
    px, _ = v.vista._proyectar(np.array([[0.97, 0, 0.5], [1.03, 0, 0.5]]))
    for p, valor in zip(px, ("100", "0")):
        v.vista.clic(*p)
        assert v.estado.text().startswith(f"Temperature = {valor} at"), v.estado.text()


def test_no_elige_lo_que_esta_tapado(ventana):
    v = ventana
    v._cargar("from myonx import SolidModel\nm = SolidModel()\nc = m.box((0, 0, 0), (100, 100, 2))\n", None)
    esperar(v)
    # Las del fondo: detrás de cada una, a pocos píxeles, está la de abajo, tapada por la placa.
    g = v._modelo()
    for modo, punto, esperado in (
        ("edges", (0, 50, 2), 'm.edges(x="min", z="max")'),
        ("points", (0, 0, 2), 'm.points(x="min", y="min", z="max")'),
    ):
        v.vista.modo_seleccion = modo
        p = v.vista._proyectar(np.array([punto], float))[0][0]
        for dx, dy in ((0, 0), (0, 3), (0, -3), (3, 0)):
            v.vista.elegir([])
            v.vista.clic(p[0] + dx, p[1] + dy)
            assert [g["expresiones"][x] for x in v.vista.seleccion] == [esperado], (dx, dy)
    v.vista.modo_seleccion = "faces"


def test_detener(ventana):
    v = ventana
    v._cargar("while True: pass\n", None)
    inicio = time.time()
    while time.time() - inicio < 0.5:
        v.app.processEvents()
    v.parar(), esperar(v, 10)
    assert v.estado.text() == "Stopped"


@pytest.mark.parametrize("nombre", ["brake_disk", "space_frame", "parametric_truss", "split_block", "mesh_methods"])
def test_ejemplos_en_la_ventana(ventana, nombre):
    v = ventana
    v.abrir(EJEMPLOS / f"{nombre}.py", ejemplo=True)
    v.ejecutar("solve"), esperar(v)
    assert v.escena["error"] is None and v.escena["resultados"]
    for i in range(v.que.count()):
        v.que.setCurrentIndex(i)
    v.instante.setValue(1)
    v._pintar()


def test_termico_y_estructural_por_separado(ventana):
    v = ventana
    v._cargar(
        "from myonx import SolidModel\nm = SolidModel()\nc = m.box((0, 0, 0), (4, 1, 1))\n"
        "m.material('x', 200e9, 0.3, conductivity=50, expansion=1e-5)\n",
        None,
    )
    esperar(v)
    assert not v.mallar.isEnabled()
    for titulo, campos in (
        ("General settings", {"Element size": "0.6"}),
        ("Prescribed temperature", {"Region": 'm.faces(x="min")', "Temperature": "100"}),
        ("Prescribed temperature", {"Region": 'm.faces(x="max")', "Temperature": "20"}),
    ):
        v.poner_apartado("thermal")
        comando(v, titulo, **campos)
        v.comandos._agregar(), esperar(v)
    v.mallar.trigger(), esperar(v)
    assert v.que.currentText() == "Mesh" and not v.hecho["structural"]["mallas"]
    comando(v, "Steady-state thermal")
    v.comandos._agregar(), esperar(v)
    assert v.que.currentText() == "Result: thermal" and not v.aviso.isVisible()
    v.poner_apartado("structural")
    comando(v, "General settings", **{"Element size": "0.35"})
    v.comandos._agregar(), esperar(v)
    comando(v, "Support", Region='m.faces(x="min")')
    v.comandos._agregar(), esperar(v)
    # La acción abre la sección, que escribe el paso en el script, interpola y lo muestra en la otra malla.
    v.pasar.trigger()
    assert v.apartado == "structural" and v.comandos.comando.grupo == catalogo.ACOPLAR
    e = dict(zip((c.etiqueta for c in v.comandos.comando.campos), v.comandos.entradas))
    assert e["Thermal result"].currentText() == "thermal"
    e["Stress-free temperature"].setText("frío (")
    v.comandos._agregar()
    assert v._proceso is None and "apply_temperature" not in v.editor.codigo()
    e["Stress-free temperature"].setText("20")
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None and v.que.currentText() == "Result: Mapped temperature"
    (r,) = v.hecho["structural"]["resultados"]
    assert r["campos"]["T"] == pytest.approx(100 - 20 * r["mesh"]["points"][:, 0])
    comando(v, "Structural analysis")
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None and "already computed" in v._texto_corrida
    codigo = v.editor.codigo()
    exec(compile(codigo, "x", "exec"), {"__name__": "x"})
    # Cambiar lo estructural no invalida lo térmico; cambiar lo térmico, sí.
    v.editor.poner(codigo.replace("0.35", "0.4"))
    assert v.aviso.isVisible()
    v.poner_apartado("thermal")
    assert v.que.currentText() == "Result: thermal" and not v.aviso.isVisible()
    v.editor.poner(codigo.replace(", 100)", ", 90)"))
    assert v.aviso.isVisible()


def test_barras_solido_y_termicos_en_una_lista(ventana):
    v = ventana
    v._cargar(
        "from myonx import SolidModel, FrameModel\nb = FrameModel('plane')\nb.material('x', 200e9)\n"
        "b.rectangular_section('s', 0.1, 0.1)\nb.node(0), b.node(1)\nb.beam(1, 2, 'x', 's')\nb.support(1)\n"
        "b.load(2, fy=-1)\nrb = b.solve()\n"
        "s = SolidModel()\nc = s.box((0, 0, 0), (4, 1, 1))\ns.material('x', 200e9, 0.3, conductivity=50, expansion=1e-5)\n"
        "s.mesh_settings(0.9)\ns.temperature(s.faces(x='min'), 100), s.temperature(s.faces(x='max'), 20)\n"
        "ts = []\nts.append(s.solve_thermal())\ns.mesh_settings(0.7)\ns.support(s.faces(x='min'))\n"
        "s.apply_temperature(ts[0], 20)\nrs = s.solve()\n",
        None,
    )
    v.ejecutar("solve"), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    for texto in ("Structure of b", "Geometry of s", "Structure of b", "Result: rb", "Geometry of s"):
        v.que.setCurrentText(texto)
        assert v.que.currentText() == texto
    for a in ("thermal", "structural", "geometria"):
        v.poner_apartado(a)
        for k in range(v.que.count()):
            if k < v.que.count():
                v.que.setCurrentIndex(k)
        if v.comandos.tipo == "barras":
            v.que.setCurrentText("Geometry of s")
    assert not v.fallos and not v.aviso.isVisible()
    termica, myonx = (v.hecho[a]["mallas"][1]["points"] for a in ("thermal", "structural"))
    assert len(termica) < len(myonx)
    v.pasar.trigger()
    assert v.comandos.entradas[0].currentText() == "ts[0]" and v.comandos.entradas[2].text() == "20"
    # Con dos modelos, cualquier cambio en el script marca como viejo lo calculado.
    v.poner_apartado("thermal")
    v.editor.poner(v.editor.codigo() + "\nx = 1\n")
    assert v.aviso.isVisible()


def test_resaltar_filtrar_y_contar_cuerpos(ventana):
    v = ventana
    v._cargar(
        "from myonx import SolidModel\nm = SolidModel()\nplaca = m.box((0, 0, 0), (4, 4, 1))\n"
        "perno1 = m.cylinder((1, 1, 1), 'z', 0.3, 2)\nperno2 = m.cylinder((3, 3, 1), 'z', 0.3, 2)\n"
        "m.material('acero', 200e9, 0.3)\nm.material('bronce', 100e9, 0.3)\n"
        "m.assign('acero', placa, perno1)\nm.assign('bronce', perno2)\n",
        None,
    )
    esperar(v)
    comando(v, "Subtract")
    filas = v._rama_cuerpos()
    filas[1].setSelected(True)
    assert v.vista.seleccion == [(3, 1)] and v.vista._actores["faces"].prop.opacity < 1
    assert "Body perno1 (volume 0.56" in v.mensajes.toPlainText().split("\n")[-2]
    assert v.comandos.entradas[0].currentText() == "perno1"
    v.filtro.setText("PERNO")
    assert [f.isHidden() for f in filas] == [True, False, False]
    v.todos.click()
    assert v.vista.seleccion == [(3, 1), (3, 2)]
    v.filtro.setText("bronce")
    v.todos.click()
    assert v.vista.seleccion == [(3, 2)] and "perno1" in v.mensajes.toPlainText().split("\n")[-2]
    v.filtro.setText("")
    # Un clic en la vista elige el cuerpo y lo marca en la lista.
    v.limpiar.click()
    assert v.vista._actores["faces"].prop.opacity == 1 and not v.arbol.selectedItems()
    v.vista.view_xy()
    v.vista.render()
    p = v.vista._proyectar(np.array([[2.0, 2, 1], [3, 3, 3]]))[0]
    v.vista.clic(*p[0]), v.vista.clic(*p[1])
    assert v.vista.seleccion == [(3, 0), (3, 2)] and filas[0].isSelected() and filas[2].isSelected()
    # En un comando de caras, un cuerpo vale por todas sus caras.
    v.poner_apartado("structural")
    comando(v, "Pressure")
    filas = v._rama_cuerpos()
    filas[2].setSelected(True)
    assert v.comandos.entradas[0].text() == "m.faces(perno2)"
    v.seleccionar.setCurrentText("Faces")
    v.vista.clic(*p[0])
    assert v.vista.seleccion[0][0] == 2 and not v.arbol.selectedItems()
    assert "Face m.faces(" in v.mensajes.toPlainText() and "of placa" in v.mensajes.toPlainText()


# ---- malla de un solo sólido --------------------------------------------------------------------
TRES = (
    "from myonx import SolidModel\nm = SolidModel()\na = m.box((0, 0, 0), (1, 1, 1))\n"
    "b = m.box((1, 0, 0), (1, 1, 1))\nm.box((2, 0, 0), (1, 1, 1))\nm.bond(*m.bodies)\n"
)


def test_mallas_aparte_en_el_script():
    codigo = "m = X()\na = m.box()\nm.analysis('thermal')\nm.mesh_settings(1)\nr = m.solve_thermal()\n"
    uno, _ = guion.insertar(codigo, "m.generate_mesh(a)", "model", "m", "thermal")
    dos, _ = guion.insertar(uno, "m.mesh_settings(2)", "model", "m", "thermal")
    tres, _ = guion.insertar(dos, "m.generate_mesh(b, m.bodies[2])", "model", "m", "thermal")
    assert [x for x in tres.split("\n") if "_mesh(" in x or "mesh_settings" in x] == [
        "m.mesh_settings(1)", "m.generate_mesh(a)", "m.mesh_settings(2)", "m.generate_mesh(b, m.bodies[2])",
    ]  # fmt: skip
    assert guion.mallas_aparte(tres, "m", "thermal") == ["a", "b", "m.bodies[2]"]
    assert guion.mallas_aparte(tres, "m", "structural") == []
    # La geometría nueva va antes de cualquier malla.
    nuevo, linea = guion.insertar(tres, "c = m.box()", "model", "m", "geometria")
    assert linea == 3, nuevo


def test_volver_a_mallar_un_solido_conserva_a_los_demas():
    def mallas(codigo):
        return [x[2:] for x in codigo.split("\n") if "generate_mesh" in x or "clear_mesh" in x]

    base = "m = X()\na = m.box()\nm.analysis('thermal')\n"
    c = base
    for solidos in (["b"], ["b"], ["a"], ["b"]):
        c, _ = guion.mallar_aparte(c, solidos, "m", "thermal")
    # La primera de b se queda: a usa sus nodos. Repetirla sin nada en medio sí la reemplaza.
    assert mallas(c) == ["generate_mesh(b)", "generate_mesh(a)", "generate_mesh(b)"]
    c, _ = guion.quitar_malla(c, ["b"], "m", "thermal")
    assert mallas(c) == ["generate_mesh(b)", "generate_mesh(a)", "clear_mesh(b)"] and guion.mallas_aparte(c, "m", "thermal") == ["a"]
    c, _ = guion.quitar_malla(c, ["a"], "m", "thermal")
    assert guion.mallas_aparte(c, "m", "thermal") == []
    # Lo demás del renglón y los comentarios se quedan.
    c = base + "m.mesh_settings(5); m.generate_mesh(a); m.refine(b, 1)  # fino\n"
    assert guion.quitar_malla(c, ["a"], "m", "thermal")[0] == base + "m.mesh_settings(5); m.refine(b, 1)  # fino\n"
    c = base + "m.mesh_settings(5); m.generate_mesh(a)  # nota\nr = m.solve_thermal()\n"
    assert "m.mesh_settings(5)  # nota\n" in guion.quitar_malla(c, ["a"], "m", "thermal")[0]
    # Lo que está antes de los apartados también vale para el otro análisis.
    c = "m = X()\nm.generate_mesh(a)\nm.analysis('thermal')\nm.mesh_settings(1)\nm.analysis('structural')\nm.mesh_settings(2)\n"
    nuevo, _ = guion.mallar_aparte(c, ["a"], "m", "structural")
    assert nuevo == c + "m.generate_mesh(a)\n"
    nuevo, _ = guion.quitar_malla(c, ["a"], "m", "structural")
    assert guion.mallas_aparte(nuevo, "m", "thermal") == ["a"] and not guion.mallas_aparte(nuevo, "m", "structural")
    with pytest.raises(ModelError, match="shares the line"):
        guion.mallar_aparte("m = X()\nm.analysis('thermal'); t = m.solve_thermal()\n", ["a"], "m", "thermal")


def opciones(menu):
    return {a.text(): a for a in menu.actions() if a.text() and not a.isSeparator()}


def volumenes(v):
    return {b[2] for b in v._calculado()["mallas"][0]["bloques"]}


def test_clic_derecho_malla_solo_ese_solido(ventana):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    v = ventana
    v._cargar(TRES, None), esperar(v)
    v.poner_apartado("structural")
    v.vista.view_xz()
    v.vista.render()

    def derecho(punto, mover=0):
        escala, alto = v.vista.devicePixelRatioF(), v.vista.render_window.GetSize()[1]
        x, y = v.vista._proyectar(np.array([punto], float))[0][0]
        p = QPointF(x / escala, (alto - 1 - y) / escala)
        v.menu = None
        for tipo, q in ((QEvent.MouseButtonPress, p), (QEvent.MouseButtonRelease, p + QPointF(mover, 0))):
            boton = Qt.RightButton if tipo == QEvent.MouseButtonPress else Qt.NoButton
            v.app.sendEvent(
                v.vista, QMouseEvent(tipo, q, v.vista.mapToGlobal(q), Qt.RightButton, boton, Qt.NoModifier)
            )
        return v.menu

    assert derecho((0.5, 0, 0.5), 30) is None  # arrastrar no abre el menú
    v.vista.view_xz()
    v.vista.render()
    menu = derecho((1.5, 0, 0.5))
    assert "senalado" in v.vista.renderer.actors
    menu.close(), v.app.processEvents()
    assert "senalado" not in v.vista.renderer.actors
    opciones(menu)["Mesh only this solid"].trigger(), esperar(v)
    assert v.escena["error"] is None and "m.generate_mesh(b)\n" in v.editor.codigo()
    assert v.que.currentText() == "Mesh" and len(volumenes(v)) == 1 and not v.aviso.isVisible()
    # Desde la vista de la malla: el que sigue, que no tiene variable, y luego quitar el primero.
    v.vista.view_xz()
    v.vista.render()
    antes = v._calculado()["mallas"][0]
    opciones(derecho((2.5, 0, 0.5)))["Mesh only this solid"].trigger(), esperar(v)
    assert "m.generate_mesh(m.bodies[2])\n" in v.editor.codigo() and len(volumenes(v)) == 2
    ahora = v._calculado()["mallas"][0]
    ids = v._modelo()["bodies"][1]["ids"]

    def puntos(malla):
        nodos = np.unique(np.concatenate([c.ravel() for _, c, k in malla["bloques"] if k in ids]))
        return np.sort(malla["points"][nodos].round(9), axis=0)

    assert np.array_equal(puntos(antes), puntos(ahora))
    # Mallar otra vez b no cambia al vecino, que usa sus nodos; quitarle la malla, tampoco.
    ids = v._modelo()["bodies"][2]["ids"]
    comando(v, "Refine a region", Region="b", Size="0.1")
    v.comandos._agregar(), esperar(v)
    v.mallar_solidos(["b"], "structural"), esperar(v)
    otra = v._calculado()["mallas"][0]
    assert v.escena["error"] is None and len(otra["points"]) > 1.5 * len(ahora["points"])
    assert np.array_equal(puntos(otra), puntos(ahora))
    v.vista.view_xz()
    v.vista.render()
    menu = derecho((1.5, 0, 0.5))
    opciones(menu)["Remove mesh"].trigger(), esperar(v)
    assert "m.clear_mesh(b)" in v.editor.codigo() and volumenes(v) == set(ids)
    assert np.array_equal(puntos(v._calculado()["mallas"][0]), puntos(ahora))
    # Malla completa los que faltan.
    v.mallar.trigger(), esperar(v)
    assert len(volumenes(v)) == 3 and "The mesh of 1" in v._texto_corrida
    menu.close()


def test_menu_en_el_arbol_y_formularios_con_el_solido(ventana):
    v = ventana
    v._cargar(TRES, None), esperar(v)
    v.poner_apartado("thermal")
    v._rama_cuerpos()[0].setSelected(True)
    v._menu_del_arbol(v.arbol.visualItemRect(v._rama_cuerpos()[0]).center())
    m = opciones(v.menu)
    v.menu.close()
    assert "Remove mesh" not in m
    m["Element size..."].trigger()
    assert v.comandos.entradas[0].text() == "a" and v.lado.currentWidget() is v.pila
    v.comandos.entradas[1].setText("0.2")
    v.comandos._agregar(), esperar(v)
    v._abrir_menu([0], v.pos())
    metodos = next(a.menu() for a in v.menu.actions() if a.menu())
    next(a for a in metodos.actions() if a.text().startswith("Mapped hexahedra")).trigger()
    v.menu.close()
    assert v.comandos.entradas[0].currentText() == "a"
    v.comandos._agregar(), esperar(v)
    v._abrir_menu([0], v.pos())
    opciones(v.menu)["Mesh only this solid"].trigger(), esperar(v)
    v.menu.close()
    assert v.escena["error"] is None and {t for t, _, _ in v._calculado()["mallas"][0]["bloques"]} == {25}
    # Un ajuste nuevo no toca lo ya mallado, y volver a mallar el sólido sí lo usa.
    comando(v, "Edge divisions", Edges='m.edges(a, y="min", z="min")', Divisions="3")
    v.comandos._agregar(), esperar(v)
    assert "keep their existing mesh: a." in v.mensajes.toPlainText()
    exec(compile(v.editor.codigo(), "x", "exec"), {"__name__": "x"})
    # En la pestaña Geometría se escoge para qué análisis.
    v.poner_apartado("geometria")
    v._abrir_menu([0, 1], v.pos())
    m = opciones(v.menu)
    v.menu.close()
    assert "Remove mesh from the thermal analysis" in m and "Remove mesh from the structural analysis" not in m
    m["Mesh only these 2 solids (structural analysis)"].trigger(), esperar(v)
    assert v.apartado == "structural" and len(volumenes(v)) == 2
    v.poner_apartado("thermal")
    v.quitar_malla(["a"], "thermal"), esperar(v)
    assert "m.generate_mesh(a)" not in v.editor.codigo() and not v._calculado()["mallas"]


def test_malla_mezclada_se_dibuja_con_piramides(ventana):
    v = ventana
    v._cargar(TRES + "m.mesh_settings(0.5)\nm.mapped_mesh(a, 2, 2, 2)\nm.tetrahedra(b)\nm.generate_mesh(b)\n", None), esperar(v)
    v.poner_apartado("structural")
    v.mallar.trigger(), esperar(v)
    assert {25, 27, 24} <= {t for t, _, _ in v._calculado()["mallas"][0]["bloques"]}
    assert v.vista._actores["solido"].mapper.dataset.n_cells and v.vista.cuerpo_en(5, 5) is None


# ---- materiales, archivos y carpeta de salida ------------------------------------------------
def campo(v, etiqueta):
    return next(e for c, e in zip(v.comandos.comando.campos, v.comandos.entradas) if c.etiqueta == etiqueta)


def test_poner_material_reemplaza_o_agrega():
    codigo = "m = X()\nm.material('a', E=1,\n    nu=0.3)\nc = m.box()\nm.analysis('thermal')\nt = m.solve_thermal()\n"
    assert guion.leer_material(codigo, "m", "a") == {"E": "1", "nu": "0.3"}
    nuevo, linea = guion.poner_material(codigo, 'm.material("a", E=2)', "m", "a")
    assert linea == 2 and nuevo.count("material") == 1 and "c = m.box()" in nuevo
    nuevo, linea = guion.poner_material(codigo, 'm.material("b", E=2)', "m", "b")
    renglones = nuevo.split("\n")
    assert renglones[linea - 1] == 'm.material("b", E=2)' and linea <= renglones.index("m.analysis('thermal')")
    assert guion.leer_material(codigo, "m", "b") is None


def editar(v, etiqueta):
    """Abre la ventana de una propiedad desde su renglón."""
    campo(v, etiqueta).editar.click()
    assert v.comandos.dialogo.isVisible()
    return v.comandos.dialogo


def test_material_constante_y_desde_archivo(ventana, tmp_path, monkeypatch):
    v = ventana
    (tmp_path / "datos").mkdir()
    archivo = tmp_path / "datos" / "E.csv"
    archivo.write_text("# MYONX_PROPERTY: YOUNGS_MODULUS\n# UNITS: degC, Pa\n20, 200e9\n400, 170e9\n")
    ruta = tmp_path / "modelo.py"
    ruta.write_text("from myonx import SolidModel\nm = SolidModel()\nc = m.box((0, 0, 0), (1, 1, 1))\n")
    v.abrir(ruta), esperar(v)
    comando(v, "Define or edit a material")
    # Los materiales solo se definen en Geometría.
    assert v.comandos.comando.apartados == ("geometria",)
    e = campo(v, "Young's modulus E")
    assert e.text() == "" and e.marca.text() == ""
    v.comandos._agregar()
    assert "at least one property" in v.comandos.error.text()
    d = editar(v, "Young's modulus E")
    assert "steel" in d.windowTitle() and not d.quitar.isEnabled()
    d.modo.setCurrentText("From file")
    d.aceptar()
    assert d.isVisible() and "Enter the property" in d.error.text()
    monkeypatch.setattr("myonx.aplicacion.propiedad.QFileDialog.getOpenFileName", lambda *a: (str(archivo), ""))
    d.buscar.click()
    assert d.ruta.text() == "datos/E.csv" and not d.error.isVisible()
    assert d.puntos.rowCount() == 2 and d.puntos.horizontalHeaderItem(1).text() == "Value [Pa]"
    assert d.grafica.curva.y == (200e9, 170e9)
    v.app.processEvents()
    d.aceptar()
    assert not d.isVisible() and e.text() == '"datos/E.csv"' and e.marca.text() == "✓"
    # Un archivo de otra propiedad se rechaza con una explicación, y cancelar no cambia nada.
    otra = campo(v, "Density")
    d = editar(v, "Density")
    d.modo.setCurrentText("From file")
    d.ruta.setText("datos/E.csv")
    d.aceptar()
    assert d.isVisible() and "YOUNGS_MODULUS" in d.error.text()
    d.reject()
    assert otra.text() == "" and otra.marca.text() == ""
    # La plantilla se puede leer tal como se guarda.
    plantilla = tmp_path / "rho.csv"
    monkeypatch.setattr("myonx.aplicacion.propiedad.QFileDialog.getSaveFileName", lambda *a: (str(plantilla), ""))
    d = editar(v, "Density")
    d.modo.setCurrentText("From file")
    d.muestra.click()
    assert d.puntos.rowCount() == 3
    d.aceptar()
    assert otra.text() == '"rho.csv"'
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    assert 'm.material("steel", E="datos/E.csv", density="rho.csv")\n' in v.editor.codigo()
    # Editarlo desde el modelo parte de lo que tiene y reemplaza su línea.
    v._editar_material("steel")
    d = editar(v, "Young's modulus E")
    assert d.modo.currentText() == "From file" and d.ruta.text() == "datos/E.csv"
    d.modo.setCurrentText("Constant")
    d.valor.setText("-210e9")
    d.aceptar()
    assert d.isVisible() and "greater than zero" in d.error.text()
    d.valor.setText("210e9")
    d.aceptar()
    v.comandos._agregar(), esperar(v)
    codigo = v.editor.codigo()
    assert codigo.count("m.material(") == 1 and 'E=210e9, density="rho.csv"' in codigo
    # Si el archivo desaparece, la palomita cambia por un aviso.
    plantilla.unlink()
    v.ejecutar("geometria"), esperar(v)
    assert campo(v, "Density").marca.text() == "⚠" and campo(v, "Young's modulus E").marca.text() == "✓"


def test_propiedad_en_tabla(ventana):
    from PySide6.QtWidgets import QTableWidgetItem

    v = ventana
    base = "from myonx import SolidModel\nm = SolidModel()\nT1 = 400\nc = m.box((0, 0, 0), (1, 1, 1))\n"
    v._cargar(base + 'm.material("steel", E=[(20, 2e11), (T1, 1.7e11)], nu=0.3)\n', None), esperar(v)
    v._editar_material("steel")
    e = campo(v, "Young's modulus E")
    # Una tabla con variables del script se conserva como está escrita.
    d = editar(v, "Young's modulus E")
    assert d.modo.currentText() == "Table" and d.puntos.item(1, 0).text() == "T1" and not d.error.isVisible()
    d.aceptar()
    assert e.text() == "[(20, 2e11), (T1, 1.7e11)]" and e.marca.text() == "✓"
    d = editar(v, "Young's modulus E")
    d.puntos.setItem(1, 0, QTableWidgetItem("10"))
    assert "increasing order" in d.error.text()
    d.aceptar()
    assert d.isVisible()
    d.puntos.setItem(1, 0, QTableWidgetItem("300"))
    assert d.grafica.curva.T == (20, 300) and d.puntos.rowCount() == 3
    d.puntos.setItem(2, 0, QTableWidgetItem("500"))
    d.aceptar()
    assert d.isVisible() and "Every row" in d.error.text()
    d.puntos.setItem(2, 1, QTableWidgetItem("1.5e11"))
    d.aceptar()
    assert e.text() == "[(20, 2e11), (300, 1.7e11), (500, 1.5e11)]"
    # Una coma decimal no se convierte en dos valores, ni un comentario se come el resto de la línea.
    d = editar(v, "Young's modulus E")
    d.puntos.setItem(0, 0, QTableWidgetItem("T1"))
    d.puntos.setItem(0, 1, QTableWidgetItem("1,5"))
    d.aceptar()
    assert d.isVisible() and "'1,5'" in d.error.text()
    d.modo.setCurrentText("Constant")
    d.valor.setText("2e11 # acero")
    d.aceptar()
    assert d.isVisible() and "cannot interpret" in d.error.text()
    d.reject()
    # Lo que no se puede leer se marca, sin perder las demás propiedades.
    for malo in ('"\\0E.csv"', "1j", "9" * 400, "{[]: 1}"):
        e.poner(malo)
        assert e.marca.text() == "⚠" and e.text() == malo
    e.poner("[(20, 2e11), (300, 1.7e11), (500, 1.5e11)]")
    # Quitar la deja sin definir.
    d = editar(v, "Poisson's ratio")
    assert d.valor.text() == "0.3"
    d.quitar.click()
    assert campo(v, "Poisson's ratio").marca.text() == ""
    v.comandos._agregar(), esperar(v)
    assert 'm.material("steel", E=[(20, 2e11), (300, 1.7e11), (500, 1.5e11)])' in v.editor.codigo()


def test_no_reemplaza_un_material_sin_mostrarlo(ventana):
    v = ventana
    base = "from myonx import SolidModel\nm = SolidModel()\nc = m.box((0, 0, 0), (1, 1, 1))\n"
    v._cargar(base + "m.material('steel', 210e3, nu=0.28,  # nota\n    expansion=[(20, 1e-5),  # frío\n    (90, 2e-5)])\n", None)
    esperar(v)
    comando(v, "Define or edit a material")
    assert campo(v, "Young's modulus E").text() == "210e3"
    assert campo(v, "Thermal expansion").text() == "[(20, 1e-5), (90, 2e-5)]"
    campo(v, "Specific heat").poner("460")
    v.comandos._agregar(), esperar(v)
    assert 'm.material("steel", E=210e3, nu=0.28, specific_heat=460, expansion=[(20, 1e-5), (90, 2e-5)])' in v.editor.codigo()
    # Si cambió en el script después de cargarlo, primero se muestra.
    antes = v.editor.codigo().replace("210e3", "190e3")
    v.editor.poner(antes)
    v.comandos._agregar()
    assert "already exists" in v.comandos.error.text() and v.editor.codigo() == antes
    assert campo(v, "Young's modulus E").text() == "190e3"
    # Uno definido en un ciclo no se puede reemplazar desde el formulario.
    v._cargar(base + "for n, E in (('alu', 70e9), ('cu', 110e9)):\n    m.material(n, E)\n", None), esperar(v)
    antes = v.editor.codigo()
    v._editar_material("alu")
    assert campo(v, "Young's modulus E").text() == ""
    campo(v, "Young's modulus E").poner("1")
    v.comandos._agregar()
    assert v.editor.codigo() == antes and "edit it there" in v.comandos.error.text()


def test_guardar_en_otra_carpeta_conserva_los_archivos(ventana, tmp_path, monkeypatch):
    v = ventana
    (tmp_path / "E.csv").write_text("# MYONX_PROPERTY: YOUNGS_MODULUS\n20, 200e9\n")
    (tmp_path / "otra").mkdir()
    ruta = tmp_path / "s.py"
    ruta.write_text("from myonx import SolidModel\nm = SolidModel()\nc = m.box((0, 0, 0), (1, 1, 1))\nm.material('E.csv', E='E.csv')\n")
    v.abrir(ruta), esperar(v)
    monkeypatch.setattr("myonx.aplicacion.ventana.QFileDialog.getSaveFileName", lambda *a: (str(tmp_path / "otra" / "s.py"), ""))
    assert v.guardar(True) and not v.editor.document().isModified()
    v.ejecutar("geometria"), esperar(v)
    assert v.escena["error"] is None and f'E="{(tmp_path / "E.csv").as_posix()}"' in (tmp_path / "otra" / "s.py").read_text()


def test_carpeta_de_resultados_y_archivo_termico(ventana, tmp_path):
    v = ventana
    base = "from myonx import SolidModel\nm = SolidModel()\nc = m.box((0, 0, 0), (4, 1, 1))\nm.mesh_settings(0.6)\n"
    ruta = tmp_path / "barra.py"
    ruta.write_text(
        base + "m.material('x', conductivity=5)\nm.temperature(m.faces(x='min'), 100), m.temperature(m.faces(x='max'), 20)\n"
        "thermal = m.solve_thermal()\n"
    )
    v.abrir(ruta), esperar(v)
    v.poner_apartado("thermal")
    v.ejecutar("solve", "thermal"), esperar(v)
    carpeta = tmp_path / "barra_results"
    assert {p.name for p in carpeta.iterdir()} == {
        "files.json", "thermal.out", "thermal_thermal.myx", "thermal_thermal.vtk", "thermal_thermal.csv",
    }, v.mensajes.toPlainText()  # fmt: skip
    # Otro modelo de la misma pieza, con otra malla, usa ese archivo.
    v._cargar(base.replace("0.6", "0.4") + "m.material('x', 200e9, 0.3, expansion=1e-5)\n", None), esperar(v)
    comando(v, "From a thermal results file (.myx)")
    campo(v, "Results file").setText((carpeta / "thermal_thermal.myx").as_posix())
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    assert v.que.currentText() == "Result: Mapped temperature"
    (r,) = v.hecho["structural"]["resultados"]
    assert r["campos"]["T"] == pytest.approx(100 - 20 * r["mesh"]["points"][:, 0])
    # La acción F8 abre el formulario del archivo con lo que ya dice el script.
    v.poner_apartado("geometria")
    v.pasar.trigger()
    assert campo(v, "Results file").text().endswith("thermal_thermal.myx")


def test_descripciones_al_dejar_el_cursor(ventana):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QAbstractButton, QStyle

    from myonx.aplicacion.ventana import Estilo

    v = ventana
    assert Estilo().styleHint(QStyle.SH_ToolTip_WakeUpDelay) == 500
    acciones = [a for a in v.findChildren(QAction) if a.text() and not a.isSeparator() and a.parent() is v]
    assert len(acciones) > 20 and not [a.text() for a in acciones if a.toolTip() in ("", a.text(), a.text().strip("."))]
    for lista in (catalogo.SOLIDO, catalogo.BARRAS):
        assert not [k.titulo for k in lista if not k.nota] and not [k.grupo for k in lista if k.grupo not in catalogo.AYUDA_GRUPOS]
    for k in catalogo.SOLIDO:
        v.comandos.elegir(k)
        assert not [b.text() for b in v.comandos.campos.findChildren(QAbstractButton) if b.text() and not b.toolTip()], k.titulo
    propios = [b for b in v.findChildren(QAbstractButton) if b.text() and b.isVisible()]
    assert not [b.text() for b in propios if not b.toolTip()]


def test_probar_no_se_queda_esperando_si_falta_el_archivo(ventana, tmp_path):
    from myonx.aplicacion.ventana import _probar

    assert _probar(None, ventana, str(tmp_path / "no.py"), str(tmp_path / "a.png")) == 1
    assert "not found" in (tmp_path / "a.txt").read_text(encoding="utf-8")


# ---- revisión de una búsqueda --------------------------------------------------------------
ENSAMBLE = """from myonx import SolidModel
m = SolidModel()
base = m.box((0, 0, 0), (100, 60, 10))
for x in (15, 85):
    m.subtract(base, m.cylinder((x, 30, -1), "z", 5, 12))
left = m.box((30, 10, 10), (15, 40, 30))
right = m.box((60, 10, 10), (15, 40, 30))
lid = m.box((30, 10, 40.2), (45, 40, 5))
"""


def buscar(v, titulo, codigo=ENSAMBLE, **campos):
    v._cargar(codigo, None), esperar(v)
    comando(v, titulo, **campos)
    v.comandos._agregar(), esperar(v)


def pixel_de(v, punto):
    (p,), _ = v.vista._proyectar(np.array([punto], float))
    return p


def test_unir_contactos_eligiendo_en_la_vista(ventana):
    v = ventana
    buscar(v, "Bond contacts")
    assert v.pila.currentWidget() is v.panel_revision and v.panel_revision.lista.count() == 2
    assert v.editor.codigo() == ENSAMBLE  # buscar no escribe nada
    assert v.vista._actores["faces"].prop.opacity < 0.3
    assert set(v.vista.renderer.actors) >= {"hallados"} and "confirmados" not in v.vista.renderer.actors
    assert not v.panel_revision.boton.isEnabled()
    # Los contactos quedan dentro del ensamble: se eligen a través de los cuerpos transparentes.
    v.vista.view_xy(negative=True)
    v.vista.render()
    v.vista.clic(*pixel_de(v, (37, 30, 10)))
    assert len(v.panel_revision.elegidos()) == 1 and "confirmados" in v.vista.renderer.actors
    v.vista.clic(*pixel_de(v, (37, 30, 10)))
    assert v.panel_revision.elegidos() == set()
    v.vista.clic(*pixel_de(v, (67, 30, 10)))
    v.vista.clic(*pixel_de(v, (5, 5, 0)))  # una cara que no se encontró no cuenta
    assert v.panel_revision.boton.text() == "Bond (1)"
    v.panel_revision.boton.click(), esperar(v)
    assert v.editor.codigo() == ENSAMBLE + "m.bond(base, right)\n"
    assert v.escena["error"] is None and v.pila.currentWidget() is v.comandos
    assert v.vista._actores["faces"].prop.opacity == 1


def test_elegir_en_la_lista_y_cancelar(ventana):
    v = ventana
    buscar(v, "Bond contacts")
    v.panel_revision.todos.click()
    assert v.panel_revision.boton.text() == "Bond (2)" and "hallados" not in v.vista.renderer.actors
    v.panel_revision.cerrar.click()
    assert v.editor.codigo() == ENSAMBLE and v.revision is None and v.pila.currentWidget() is v.comandos
    assert "confirmados" not in v.vista.renderer.actors and not v.seleccionar.isHidden()


@pytest.mark.parametrize("salir", ["texto", "pestana", "ejecutar"])
def test_la_revision_termina_si_cambia_otra_cosa(ventana, salir):
    v = ventana
    buscar(v, "Bond contacts")
    if salir == "texto":
        v.editor.poner(v.editor.codigo() + "# x\n")
    elif salir == "pestana":
        v.poner_apartado("thermal")
    else:
        v.ejecutar("geometria"), esperar(v)
    assert v.revision is None and v.pila.currentWidget() is v.comandos and v.vista._revision is None
    v.poner_apartado("geometria")


@pytest.mark.parametrize(
    "titulo, campos, espera",
    [
        ("Clearance", {"Maximum gap": "0.5"}, ["m.close_gap(left, lid)", "m.close_gap(lid, right)"]),
        ("Fill holes", {}, ["m.remove_faces(base, ", "m.remove_faces(base, "]),
        ("Imprint contacts", {}, ["m.imprint(base, left)", "m.imprint(base, right)"]),
    ],
)
def test_confirmar_todo(ventana, titulo, campos, espera):
    v = ventana
    buscar(v, titulo, **campos)
    v.panel_revision.todos.click()
    v.panel_revision.boton.click(), esperar(v)
    nuevas = v.editor.codigo()[len(ENSAMBLE):].splitlines()
    assert v.escena["error"] is None, v.escena["error"]
    assert len(nuevas) == len(espera)
    assert all(any(n.startswith(e) for n in nuevas) for e in espera), nuevas
    if titulo == "Fill holes":
        assert v.escena["modelos"][0]["bodies"][0]["volume"] == pytest.approx(60000)


def test_interferencia_desde_la_ventana(ventana):
    v = ventana
    codigo = ENSAMBLE + "pin = m.box((35, 20, 5), (5, 5, 10))\nm.box((60, 10, 10), (15, 40, 30))\n"
    buscar(v, "Interference", codigo)
    textos = [h["texto"] for h in v.revision[1]["hallazgos"]]
    assert any("base and pin: overlapping volume 125" in t for t in textos), textos
    assert any("right and m.bodies[" in t for t in textos), textos
    v.panel_revision.todos.click()
    v.panel_revision.boton.click(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    comando(v, "Interference")
    v.comandos._agregar(), esperar(v)
    assert v.revision is None and "nothing found" in v.estado.text()


def test_ver_las_uniones_no_ofrece_cambios(ventana):
    v = ventana
    buscar(v, "Show bonded bodies", ENSAMBLE + "m.bond(base, left)\n")
    assert v.panel_revision.boton.isHidden() and v.panel_revision.cerrar.text() == "Close"
    assert [h["cuerpos"] for h in v.revision[1]["hallazgos"]] == [["base", "left"]]


def test_un_valor_malo_en_la_busqueda_se_explica(ventana):
    v = ventana
    buscar(v, "Clearance", **{"Maximum gap": "-1"})
    assert v.revision is None and "max_gap must be greater than zero" in v.comandos.error.text()


def _dato(parejas, uniones=(), encimados=(), volumenes=None, clase="contact"):
    v = volumenes or {}
    h = [{"cuerpos": list(p), "clase": clase, "volumenes": [v.get(c, 1) for c in p]} for p in parejas]
    return {"hallazgos": h, "uniones": [list(p) for p in uniones], "encimados": [list(p) for p in encimados]}


def test_unir_un_grupo_avisa_de_lo_que_no_puede():
    from myonx.aplicacion.revisor import ordenes

    d = _dato(["ab", "bc", "ac", "de"])
    assert ordenes("bond", d, {0, 1, 2, 3}, "m") == ["m.bond(a, b, c)", "m.bond(d, e)"]
    assert ordenes("bond", d, {0}, "m") == ["m.bond(a, b)"]
    with pytest.raises(ModelError, match="a and c also touch"):
        ordenes("bond", d, {0, 1}, "m")
    with pytest.raises(ModelError, match="b and c also touch"):
        ordenes("bond", _dato(["ac", "bc"], uniones=["ab"]), {0}, "m")
    assert ordenes("bond", _dato(["ac", "bc"], uniones=["ab"]), {0, 1}, "m") == ["m.bond(a, c, b)"]
    with pytest.raises(ModelError, match="c and d overlap"):
        ordenes("bond", _dato(["ac", "ad"], encimados=["cd"]), {0, 1}, "m")


def test_cerrar_holguras_en_cadena_mueve_cada_cuerpo_una_vez():
    from myonx.aplicacion.revisor import ordenes

    d = _dato(["as", "sb", "ab"], volumenes={"a": 125, "s": 25, "b": 125}, clase="gap")
    assert ordenes("close", d, {0, 1}, "m") == ["m.close_gap(a, s)", "m.close_gap(s, b)"]
    with pytest.raises(ModelError, match="move twice"):
        ordenes("close", d, {0, 1, 2}, "m")
    d = _dato(["ab"], uniones=["bc"], volumenes={"a": 2, "b": 1}, clase="gap")
    assert ordenes("close", d, {0}, "m") == ["m.close_gap(a, b)"]


def test_confirmar_casos_con_uniones_previas(ventana):
    v = ventana
    codigo = (
        "from myonx import SolidModel\nm = SolidModel()\na = m.box((0, 0, 0), (1, 1, 1))\nb = m.box((1, 0, 0), (1, 1, 1))\n"
        "m.bond(a, b)\nc = m.box((0, 1, 0), (2, 1, 1))\n"
    )
    buscar(v, "Bond contacts", codigo)
    v.panel_revision.poner({0})
    v.panel_revision.boton.click()
    assert "also touch each other" in v.panel_revision.error.text() and v.editor.codigo() == codigo and v.revision
    v.panel_revision.todos.click()
    v.panel_revision.boton.click(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    buscar(v, "Imprint contacts", codigo.replace("m.bond(a, b)\n", "").replace("(2, 1, 1)", "(1, 1, 1)"))
    assert v.revision is None and "nothing found" in v.estado.text()  # ya coinciden


def test_un_agujero_que_no_se_puede_llenar_no_se_elige(ventana):
    v = ventana
    buscar(v, "Fill holes", ENSAMBLE + "m.bond(base, left)\n")
    assert "before splitting or bonding" in v.panel_revision.lista.item(0).text()
    v.panel_revision.todos.click()
    assert v.panel_revision.elegidos() == set() and not v.panel_revision.boton.isEnabled()


ESCALON = """from myonx import SolidModel
m = SolidModel()
part = m.box((0, 0, 0), (100, 100, 10))
m.unite(part, m.box((0, 0, 10), (50, 100, 0.1)))
"""
CORTADA = """from myonx import SolidModel
m = SolidModel()
part = m.extrude([(0, 0), (100, 0), (100, 50), (99.9, 50.1), (50, 80), (0, 50)], (0, 0, 20))
"""
IMPRESA = """from myonx import SolidModel
m = SolidModel()
part = m.box((0, 0, 0), (100, 100, 10))
top = m.box((20, 20, 10), (20, 20, 10))
m.imprint(part, top)
m.delete(top)
"""
TECHO = """from myonx import SolidModel
m = SolidModel()
part = m.extrude([(0, 0), (100, 0), (100, 20), (50, 21), (0, 20)], (0, 0, 40))
"""


@pytest.mark.parametrize(
    "titulo, codigo, espera, caras",
    [
        ("Small faces", ESCALON, "m.remove_small_faces(part, ", 7),
        ("Short edges", CORTADA, "m.collapse_edges(part, ", 7),
        ("Extra edges", IMPRESA, "m.remove_edges(part, ", 6),
        ("Merge faces", TECHO, "m.merge_faces(part, ", 6),
    ],
)
def test_reparar_desde_la_ventana(ventana, titulo, codigo, espera, caras):
    v = ventana
    buscar(v, titulo, codigo)
    assert v.panel_revision.lista.count() >= 1 and v.editor.codigo() == codigo
    v.panel_revision.todos.click()
    v.panel_revision.boton.click(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    (nueva,) = v.editor.codigo()[len(codigo):].splitlines()
    assert nueva.startswith(espera) and len(v.escena["modelos"][0]["bodies"][0]["faces"]) == caras


def test_lo_diminuto_se_senala_con_un_punto_y_se_elige_en_la_vista(ventana):
    v = ventana
    buscar(v, "Short edges", CORTADA)
    assert {"hallados lineas", "hallados puntos"} <= set(v.vista.renderer.actors)
    v.vista.view_isometric(), v.vista.render()
    x, y = pixel_de(v, (99.95, 50.05, 20))
    v.vista.clic(x + 6, y)  # basta con hacer clic cerca
    assert len(v.panel_revision.elegidos()) == 1 and "confirmados puntos" in v.vista.renderer.actors
    v.panel_revision.cerrar.click()
    assert not [a for a in v.vista.renderer.actors if a.startswith(("hallados", "confirmados"))]


def test_coser_superficies_desde_la_ventana(ventana, tmp_path):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location

    from myonx import SolidModel
    from myonx import reparacion as r

    k = SolidModel()
    a = k.box((0, 0, 0), (100, 50, 20))
    fs = [BRepBuilderAPI_Copy(f).Shape() for f in r.partes(r.Pieza(next(iter(a.ids))).solido, r.CARA)]
    k.close()
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(0, 0, 0.1))
    alta = max(range(6), key=lambda i: r.medida(fs[i], 2)[1][2])
    fs[alta] = fs[alta].Moved(TopLoc_Location(t))
    ruta = tmp_path / "part.brep"
    BRepTools.Write_s(r.juntar([*fs, BRepBuilderAPI_Copy(fs[0]).Shape()]), str(ruta))
    v = ventana
    codigo = f"from myonx import SolidModel\nm = SolidModel()\npart = m.import_cad({str(ruta)!r})\n"
    buscar(v, "Duplicate faces", codigo)
    m = v.escena["modelos"][0]
    assert m["surfaces"] == [{"name": "part", "faces": 7}] and (m["cara"] < 0).all() and not m["bodies"]
    v.vista.clic(*pixel_de(v, (50, 25, 0)))  # en la geometría normal estas caras no se eligen
    assert v.vista.seleccion == []
    for titulo in ("Duplicate faces", "Stitch", "Gaps between surfaces", "Inexact edges"):
        comando(v, titulo)
        v.comandos._agregar(), esperar(v)
        assert v.revision, (titulo, v.estado.text())
        v.panel_revision.todos.click()
        v.panel_revision.boton.click(), esperar(v)
        assert v.escena["error"] is None, v.escena["error"]
    nuevas = v.editor.codigo()[len(codigo):].splitlines()
    assert nuevas[0].startswith("m.remove_surfaces(m.surfaces[0], [") and nuevas[1].startswith("m.stitch(m.surfaces[0], [")
    assert nuevas[2].startswith("solid = m.stitch(m.surfaces[0], [") and "tolerance=0.105" in nuevas[2]
    assert nuevas[3].startswith("m.refine_edges(solid[0], ")
    (b,) = v.escena["modelos"][0]["bodies"]
    assert b["volume"] == pytest.approx(100 * 50 * 20.1) and v.escena["modelos"][0]["surfaces"] == []


SOLDADO = """from myonx import SolidModel

m = SolidModel()
plate = m.box((0, 0, 0), (100, 80, 10))
tube = m.cylinder((50, 40, 10), "z", 20, 60)
m.subtract(tube, m.cylinder((50, 40, 9), "z", 16, 62))
m.material("steel", E=200e3, nu=0.3)
"""
TRASLAPE = """from myonx import SolidModel

m = SolidModel()
lower = m.box((0, 0, 0), (100, 40, 2))
upper = m.box((60, 0, 2.2), (100, 40, 2))
m.material("steel", E=200e3, nu=0.3)
"""
MARCO = """from myonx import SolidModel

m = SolidModel()
column = m.box((-10, -10, 0), (20, 20, 390))
beam = m.box((-10, -10, 390), (500, 20, 20))
m.material("steel", E=200e3, nu=0.3)
"""


def confirmar(v, cuales=None):
    if cuales is None:
        v.panel_revision.todos.click()
    else:
        v.panel_revision.poner(cuales)
    v.panel_revision.boton.click(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]


def test_extraer_volumen_eligiendolo_en_la_vista(ventana):
    v = ventana
    buscar(v, "Volume extract", SOLDADO)
    assert v.panel_revision.lista.count() == 1 and "hallados dibujo" in v.vista.renderer.actors
    assert v.vista._actores["faces"].prop.opacity < 0.3
    v.vista.clic(*pixel_de(v, (50, 40, 40)))
    assert v.panel_revision.elegidos() == {0}
    assert "confirmados dibujo" in v.vista.renderer.actors and "hallados dibujo" not in v.vista.renderer.actors
    confirmar(v, {0})
    assert "volume = m.extract_volume(tube, inside=(50, 40, 40))\n" in v.editor.codigo()
    c = next(c for c in v.escena["modelos"][0]["bodies"] if c["variable"] == "volume")
    assert c["volume"] == pytest.approx(np.pi * 16**2 * 60)


def test_puntos_de_soldadura_desde_la_ventana(ventana):
    v = ventana
    buscar(v, "Spot welds", TRASLAPE, Diameter="6", Spacing="14")
    n = v.panel_revision.lista.count()
    assert n >= 4
    confirmar(v, {0, 1})
    assert v.editor.codigo().count("m.spot_weld(lower, upper, [(") == 1 and "], 6)" in v.editor.codigo()
    assert len(v.escena["modelos"][0]["uniones"]) == 2
    ramas = [v.arbol.topLevelItem(k) for k in range(v.arbol.topLevelItemCount())]
    juntas = next(r for r in ramas if r.text(0) == "Joints")
    juntas.child(0).setSelected(True)  # señala las caras que junta
    assert [d for d, _ in v.vista.seleccion] == [2, 2]


def test_cordon_de_soldadura_desde_la_ventana(ventana):
    v = ventana
    buscar(v, "Fillet weld", SOLDADO, **{"Bead size": "4"})
    textos = [h["texto"] for h in v.revision[1]["hallazgos"]]
    assert len(textos) == 2 and all(t.startswith("tube on plate") for t in textos), textos
    confirmar(v)
    assert v.editor.codigo().count("weld = m.weld(") == 1 and ", plate, 4)" in v.editor.codigo()
    cordon = next(c for c in v.escena["modelos"][0]["bodies"] if c["variable"] == "weld")
    # Cada triángulo de 4 por 4 gira alrededor del tubo a la distancia de su centroide.
    assert cordon["volume"] == pytest.approx(8 * 2 * np.pi * (20 + 4 / 3 + 16 - 4 / 3))
    # Lo ya soldado no se vuelve a ofrecer.
    comando(v, "Fillet weld"), v.comandos._agregar(), esperar(v)
    assert v.revision is None


def test_unir_lo_que_no_se_toca(ventana):
    v = ventana
    buscar(v, "Force share", TRASLAPE, **{"Maximum gap": "0.5"})
    confirmar(v)
    assert v.editor.codigo().endswith("m.tie(lower, upper, max_gap=0.5)\n")
    comando(v, "Force share"), v.comandos._agregar(), esperar(v)
    assert v.revision is None and "nothing found" in v.estado.text()


def test_unir_dos_selecciones(ventana):
    """Cada campo recibe su propia selección de la vista."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtWidgets import QApplication

    v = ventana
    v._cargar(TRASLAPE, None), esperar(v)
    v.show()
    comando(v, "Join selected faces or edges")
    g = v.escena["modelos"][0]
    una, otra = (next(k for k, e in g["expresiones"].items() if e == x) for x in ('m.faces(lower, z="max")', 'm.faces(upper, z="min")'))
    v.vista.elegir([una]), v._selecciono()
    QApplication.sendEvent(v.comandos.entradas[1], QFocusEvent(QEvent.FocusIn))
    assert v.vista.seleccion == [] and "apartado" in v.vista.renderer.actors
    v.vista.elegir([otra]), v._selecciono()
    assert [e.text() for e in v.comandos.entradas] == ['m.faces(lower, z="max")', 'm.faces(upper, z="min")', ""]
    v.comandos._agregar(), esperar(v)
    assert v.editor.codigo().endswith('m.tie(m.faces(lower, z="max"), m.faces(upper, z="min"))\n')
    assert v.escena["error"] is None
    # La siguiente selección vuelve al primer campo.
    v.vista.elegir([una]), v._selecciono()
    assert [e.text() for e in v.comandos.entradas] == ['m.faces(lower, z="max")', "", ""]


def test_de_solidos_a_vigas_y_un_perfil_del_catalogo(ventana):
    v = ventana
    buscar(v, "Convert to beams", MARCO)
    assert v.panel_revision.lista.count() == 2
    confirmar(v)
    assert "frame = m.to_beams(column, beam)" in v.editor.codigo()
    # Se pasa solo a la estructura nueva, y ahí se queda al agregar cosas.
    assert v.comandos.tipo == "barras" and v.comandos.modelo == "frame" and v._modelo()["variable"] == "frame"
    v.real.setChecked(True)
    assert "vigas" in v.vista.renderer.actors and "barras" not in v.vista.renderer.actors
    comando(v, "Standard profile", Name="rolled")
    assert v.comandos.entradas[2].currentText() == '"mm"'  # por el módulo E del acero
    perfil = v.comandos.entradas[0]
    perfil.setText("IPE200")
    assert "A = 2851 mm²" in perfil.datos.text(), perfil.datos.text()
    v.comandos._agregar(), esperar(v)
    assert v.editor.codigo().endswith('frame.standard_section("IPE200", name="rolled", units="mm", shear=False)\n')
    assert v._modelo()["variable"] == "frame" and "rolled" in v._modelo()["sections"]
    comando(v, "Change the section of beams", Section='"rolled"', Elements="1, 2")
    v.comandos._agregar(), esperar(v)
    assert v._modelo()["seccion_de"] == ["rolled", "rolled"]
    for titulo, campos in (("Support", {"Node": "1"}), ("Nodal load", {"Node": "3", "fz": "-100"}), ("Structural analysis", {})):
        comando(v, titulo, **campos)
        v.comandos._agregar(), esperar(v)
        assert v.escena["error"] is None, v.escena["error"]
    assert v.que.currentText() == "Result: result" and v.comandos.tipo == "barras"
    assert {"vigas", "solido"} <= set(v.vista.renderer.actors)
    v.real.setChecked(False)
    assert "vigas" not in v.vista.renderer.actors
    # Al volver al sólido y cambiar de pestaña no se salta a la estructura.
    v.que.setCurrentIndex(v.que.findText("Geometry of m"))
    for apartado in ("thermal", "geometria", "structural", "geometria"):
        v.poner_apartado(apartado)
        assert (v.que.currentText(), v.comandos.modelo, v.comandos.tipo) == ("Geometry of m", "m", "solido"), apartado


def test_un_solido_sin_material_no_se_convierte(ventana):
    v = ventana
    buscar(v, "Convert to beams", MARCO.replace("m.material", "# m.material"))
    v.panel_revision.todos.click()
    assert v.panel_revision.elegidos() == set() and "assign a material" in v.panel_revision.lista.item(0).text()


def test_la_forma_real_cubre_la_seccion_con_sus_huecos():
    from myonx.aplicacion import trabajador
    from myonx.aplicacion.vista import _vigas_reales

    m = FrameModel()
    a, b = m.node(0, 0, 0), m.node(2, 0, 0)
    m.material("s", 1.0)
    m.box_section("box", 0.2, 0.1, 0.01, 0.02)
    m.angle_section("angle", 0.1, 0.06, 0.01)
    m.section("plain", 0.01, 1e-5, 1e-5, 1e-5)
    for s in ("box", "angle", "plain"):
        m.beam(a, b, "s", s)
    dato = trabajador._forma_real(m)
    forma, sin = _vigas_reales(dato, np.array([[0, 0, 0], [2, 0, 0]] * 3, float), 2)
    assert sin == [2]
    partes = forma.clean().split_bodies()
    # La orientación de las caras no es la misma en todas: el volumen sale de las tapas.
    tapas = [f for f in forma.regular_faces if np.ptp(forma.points[f][:, 0]) == 0]
    x = forma.points[np.array(tapas)]
    area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum() / 2
    assert area == pytest.approx(2 * (m.sections["box"].A + m.sections["angle"].A), rel=1e-6)
    assert len(partes) >= 1


def test_la_guia_cabe_y_se_cierra_con_la_ventana(ventana):
    ventana._guia()
    g = ventana._ventana_guia
    pantalla = g.screen().availableSize()
    assert g.isVisible() and g.height() <= pantalla.height() and g.width() <= pantalla.width()
    assert g.horizontalScrollBar().maximum() == 0
    ventana.editor.document().setModified(False)
    ventana.close()
    assert not g.isVisible()


# ---- apartados del script ---------------------------------------------------------------
def test_cada_orden_va_en_su_apartado():
    codigo = "m = X()\nc = m.box()\n"
    for orden, lugar, apartado in (
        ("r = m.solve()", "final", "structural"),
        ("t = m.solve_thermal()", "final", "thermal"),
        ("m.mesh_settings(1)", "model", "thermal"),
        ("m.mesh_settings(2)", "model", "structural"),
        ("d = m.sphere()", "model", "geometria"),
    ):
        codigo, n = guion.insertar(codigo, orden, lugar, "m", apartado)
        assert codigo.split("\n")[n - 1] == orden
    for sin_esfuerzos in (20, 30):
        codigo, n = guion.poner_temperatura(codigo, f"m.apply_temperature(t, {sin_esfuerzos})", "m")
        assert codigo.split("\n")[n - 1].endswith(f"{sin_esfuerzos})")
    ordenes = [x for x in codigo.split("\n") if x and not x.startswith("#")]
    assert ordenes == [
        "m = X()", "c = m.box()", "d = m.sphere()",
        'm.analysis("thermal")', "m.mesh_settings(1)", "t = m.solve_thermal()",
        'm.analysis("structural")', "m.mesh_settings(2)", "m.apply_temperature(t, 30)", "r = m.solve()",
    ]  # fmt: skip
    assert guion.temperatura_actual(codigo) == {"source": "t", "stress_free": "30"}
    assert guion.resultados_termicos(codigo) == [("t", False)]
    assert "m.solve()" not in guion.sin_estructural(codigo) and "solve_thermal" in guion.sin_estructural(codigo)


@pytest.mark.parametrize(
    "resto",
    [
        "r = calcular(m)\n",
        "for i in (1, 2):\n    t = m.solve_thermal()\n    r = m.solve()\n",
        "r = m.solve()\nt = m.solve_thermal()\n",
        "t = m.solve_thermal()\nr = calcular(m)\n",
    ],
)
def test_una_carga_siempre_va_antes_de_su_calculo(resto):
    codigo = "def calcular(q):\n    return q.solve()\nm = X()\nm.b()\n" + resto
    lineas = guion.insertar(codigo, "a", "model", "m", "structural")[0].split("\n")
    calculo = next(k for k, x in enumerate(lineas) if "= calcular(" in x or ("m.solve()" in x and "return" not in x))
    assert lineas.index("a") <= calculo
    if "thermal" in resto and "calcular" not in resto:
        with pytest.raises(ModelError, match="by hand"):
            guion.poner_temperatura(codigo, "m.apply_temperature(t)", "m")


def test_agregar_el_termico_a_un_script_estructural():
    codigo = "m = X()\nm.mesh_settings(1)\n# Cálculo\nr = m.solve()\n"
    for orden, lugar in (("m.mesh_settings(5)", "model"), ("t = m.solve_thermal()", "final"), ("m.temperature()", "model")):
        codigo, n = guion.insertar(codigo, orden, lugar, "m", "thermal")
        assert codigo.split("\n")[n - 1] == orden
    codigo, _ = guion.poner_temperatura(codigo, "m.apply_temperature(t)", "m")
    assert [x for x in codigo.split("\n") if x and x[0] != "#"] == [
        "m = X()", "m.mesh_settings(1)", 'm.analysis("thermal")', "m.mesh_settings(5)", "m.temperature()", "t = m.solve_thermal()",
        'm.analysis("structural")', "m.apply_temperature(t)", "r = m.solve()",
    ]  # fmt: skip
