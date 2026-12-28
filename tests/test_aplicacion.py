import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from estructural.aplicacion import catalogo, guion
from estructural.errores import ErrorModelo
from estructural.geometria import ModeloSolido
from estructural.modelo import Modelo

EJEMPLOS = Path(__file__).parent.parent / "ejemplos"


# ---- cambios al texto del script ------------------------------------------------------
def test_parametros_se_leen_y_se_cambian():
    codigo = 'ñ = "á"\nlargo, b = 1.5, -2  # ñandú\nn = 3\nx = largo * 2\nk = True\n'
    p = guion.parametros(codigo)
    assert [(x.nombre, x.texto) for x in p] == [("largo", "1.5"), ("b", "-2"), ("n", "3")]
    nuevo = guion.cambiar_parametro(codigo, p[1], "7e3")
    assert nuevo.split("\n")[1] == "largo, b = 1.5, 7e3  # ñandú"


def test_insertar_antes_del_calculo():
    codigo = "m = X()\nm.caja()\n\n# Cálculo\nr = m.resolver()\nprint(r)\n"
    nuevo, linea = guion.insertar(codigo, "m.apoyo()")
    assert nuevo.split("\n")[linea - 1] == "m.apoyo()" and linea == 4
    assert guion.insertar(codigo, "z", "final")[0].endswith("print(r)\nz\n")
    codigo = "m = X()\nt = m.resolver_termico()\nm.mallado(1)\nr = m.resolver()\n"
    assert guion.insertar(codigo, "a", "acoplar")[1] == 4
    assert guion.insertar(codigo, "a", "modelo")[1] == 2


@pytest.mark.parametrize(
    "codigo, variable, linea, texto",
    [
        ("def calcular(q):\n    return q.resolver()\n\nm = X()\nr = calcular(m)\n", "m", 5, "a"),
        ("if __name__ == '__main__':\n    m = X()\n    m.b()\n    r = m.resolver()\n", "m", 4, "    a"),
        ("for L in (1, 2):\n    m = X(L)\n    m.b()\nprint(1)\n", "m", 4, "    a"),
        ("def crear():\n    m = X()\n    return m\n\nq = crear()\nq.resolver()\n", "q", 6, "a"),
        ("t = X()\nt.resolver_termico()\ne = X()\ne.b()\ne.resolver()\n", "e", 5, "a"),
        ("m = X()\nm.b(1,\n    2)\nr = [m.resolver(\n)]\n", "m", 4, "a"),
    ],
)
def test_insertar_en_scripts_con_bloques(codigo, variable, linea, texto):
    nuevo, n = guion.insertar(codigo, "a", "modelo", variable)
    assert (n, nuevo.split("\n")[n - 1]) == (linea, texto)
    compile(nuevo, "x", "exec")


def test_no_inserta_donde_no_puede():
    for codigo in ("def f():\n    m = X()\nf()\n", "m = (", ""):
        with pytest.raises(ErrorModelo):
            guion.insertar(codigo, "a")


def test_nombres_y_modelo():
    assert guion.nombre_libre("caja = 1\ncaja2 = 3", "caja") == "caja3"
    assert guion.nombre_libre('m.analisis("caja")  # caja', "caja") == "caja"
    assert guion.variable_del_modelo("from e import Modelo\nq = Modelo('plano')") == ("q", "barras")
    assert guion.variable_del_modelo("a = (") is None


# ---- catálogo -------------------------------------------------------------------------------
@pytest.mark.parametrize("lista, clase", [(catalogo.SOLIDO, ModeloSolido), (catalogo.BARRAS, Modelo)])
def test_los_comandos_existen_y_aceptan_sus_campos(lista, clase):
    for k in lista:
        firma = inspect.signature(getattr(clase, k.metodo))
        firma.bind(None, *(1 for c in k.campos if not c.clave), **{c.clave: 1 for c in k.campos if c.clave})
        relleno = {"cuerpo": "a", "cuerpos": "a, b", "caras": "m.caras()", "aristas": "m.aristas()",
                   "puntos": "m.puntos()", "zona": "m.caras()", "material": '"acero"', "seccion": '"viga"',
                   "archivo": r"C:\nuevo\pieza.step"}  # fmt: skip
        orden = catalogo.escribir(k, [c.defecto or relleno.get(c.tipo, "") for c in k.campos], "m", k.base)

        class Doble:
            caras = aristas = puntos = lambda self: 1

            def __getattr__(self, nombre):
                assert nombre == k.metodo
                return lambda *a, **kw: firma.bind(None, *a, **kw)

        exec(orden, {"m": Doble(), "a": 1, "b": 2, "termico": 3})


def test_formulario_rechaza_lo_que_no_se_entiende():
    k = next(k for k in catalogo.SOLIDO if k.metodo == "caja")
    assert catalogo.escribir(k, ["0, 0, 0", "(a, b, 2*c)"], "m", "x") == "x = m.caja((0, 0, 0), (a, b, 2*c))"
    assert catalogo.escribir(k, ["(1+1), 0, 0", "x"], "m") == "m.caja(((1+1), 0, 0), x)"
    for malo in ("", "1, 2,, 3", "1; import os", "f(x=1, x=2)", "1) + (2"):
        with pytest.raises(ErrorModelo):
            catalogo.escribir(k, ["0, 0, 0", malo], "m")


# ---- ventana ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ventana(tmp_path_factory):
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("sin pantalla")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from estructural.aplicacion.ventana import Ventana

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
            e.setText(campos[c.etiqueta])


def test_modelar_y_resolver_con_la_ventana(ventana):
    v = ventana
    comando(v, "Caja", Medidas="4, 1, 1")
    v.comandos._agregar(), esperar(v)
    comando(v, "Definir un material")
    v.comandos._agregar(), esperar(v)
    # Clic en la cara de enfrente: la vista mira desde +x.
    v.vista.view_yz()
    v.vista.render()
    comando(v, "Fuerza total")
    w, h = v.vista.render_window.GetSize()
    v.vista.clic(w // 2, h // 2)
    assert v.comandos.entradas[0].text() == 'm.caras(x="max")'
    v.comandos._agregar(), esperar(v)
    comando(v, "Apoyo", Zona='m.caras(x="min")')
    v.comandos._agregar(), esperar(v)
    comando(v, "Análisis estructural")
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    (r,) = v.escena["resultados"]
    assert r["campos"]["uz"].min() < 0 and v.que.currentText() == "Resultado: resultado"
    for k in range(v.campo.count()):
        v.campo.setCurrentIndex(k)
    v.corte.setCurrentIndex(2)
    v.bordes.setChecked(True)
    v.vista.clic(w // 2, h // 2)
    assert " en (" in v.estado.text()
    v.corte.setCurrentIndex(0)


def test_cambiar_un_parametro_y_deshacer(ventana):
    v = ventana
    v._cargar("from estructural import ModeloSolido\nL = 2.0\nm = ModeloSolido()\nc = m.caja((0, 0, 0), (L, 1, 1))\n", None)
    esperar(v)
    v.tabla.item(0, 1).setText("5")
    esperar(v)
    assert "L = 5\n" in v.editor.codigo()
    assert v.escena["modelos"][0]["cuerpos"][0]["volumen"] == pytest.approx(5)
    v.editor.undo()
    assert "L = 2.0\n" in v.editor.codigo()


def test_error_marca_la_linea_y_conserva_la_vista(ventana):
    v = ventana
    v.editor.poner(v.editor.codigo() + "m.redondear(c, m.aristas(x=99), 1)\n")
    v.ejecutar("geometria"), esperar(v)
    assert v.editor.linea_error == 5 and "vacía" in v.estado.text()


def test_la_seleccion_no_pasa_a_otra_vista(ventana):
    v = ventana
    v._cargar(
        "from estructural import ModeloSolido\np = 10\nm = ModeloSolido()\nc = m.caja((0, 0, 0), (100, 20, 5))\n"
        "for i in range(3):\n    m.restar(c, m.cilindro((15 + p * i, 10, -1), 'z', 2, 7))\n",
        None,
    )
    esperar(v)
    comando(v, "Presión")
    esperar(v)
    v.vista.elegir([next(x for x, e in v._modelo()["expresiones"].items() if "((35, 10, 2.5)" in e)])
    v._selecciono()
    assert "((35, 10, 2.5)" in v.comandos.entradas[0].text() and "coordenadas fijas" in v.estado.text()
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
        "from estructural import ModeloSolido, Modelo\na = ModeloSolido()\nc = a.caja((0, 0, 0), (1, 1, 1))\n"
        "b = Modelo()\nb.nodo(0)\n",
        None,
    )
    v.ejecutar("malla"), esperar(v)
    assert v.que.currentText() == "Malla de a"
    v.que.setCurrentText("Estructura de b")
    assert v.comandos.modelo == "b" and v.comandos.tipo == "barras"
    v.ejecutar("resolver"), esperar(v)
    assert "ningún cálculo" in v.estado.text()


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
    assert not v.guardar() and ruta.read_text() == "otro" and "Otro programa" in respuestas[0]
    monkeypatch.setattr("estructural.aplicacion.ventana.QFileDialog.getSaveFileName", lambda *a: (str(tmp_path / "ñu"), ""))
    assert not v.guardar(True) and "ya existe" in respuestas[1]
    assert [p.name for p in tmp_path.iterdir()] == ["ñu.py"]


def test_archivos_del_usuario_con_nombres_de_modulos(ventana, tmp_path):
    v = ventana
    (tmp_path / "estructural.py").write_text("raise RuntimeError\n")
    ruta = tmp_path / "random.py"
    ruta.write_text("from estructural import Modelo\nm = Modelo()\n")
    v.abrir(ruta), esperar(v)
    assert v.escena["error"] is None and v._modelo()["variable"] == "m"


def test_sonda_en_cuerpos_que_solo_se_tocan(ventana):
    v = ventana
    v._cargar(
        "from estructural import ModeloSolido\nm = ModeloSolido()\na = m.caja((0, 0, 0), (1, 1, 1))\n"
        "b = m.caja((1, 0, 0), (1, 1, 1))\nm.material('x', conductividad=1)\n"
        "m.temperatura(m.caras(a), 100), m.temperatura(m.caras(b), 0)\nr = m.resolver_termico()\n",
        None,
    )
    v.ejecutar("resolver"), esperar(v)
    v.vista.view_xz()
    v.vista.render()
    px, _ = v.vista._proyectar(np.array([[0.97, 0, 0.5], [1.03, 0, 0.5]]))
    for p, valor in zip(px, ("100", "0")):
        v.vista.clic(*p)
        assert v.estado.text().startswith(f"Temperatura = {valor} en"), v.estado.text()


def test_no_elige_lo_que_esta_tapado(ventana):
    v = ventana
    v._cargar("from estructural import ModeloSolido\nm = ModeloSolido()\nc = m.caja((0, 0, 0), (100, 100, 2))\n", None)
    esperar(v)
    # Las del fondo: detrás de cada una, a pocos píxeles, está la de abajo, tapada por la placa.
    g = v._modelo()
    for modo, punto, esperado in (
        ("aristas", (0, 50, 2), 'm.aristas(x="min", z="max")'),
        ("puntos", (0, 0, 2), 'm.puntos(x="min", y="min", z="max")'),
    ):
        v.vista.modo_seleccion = modo
        p = v.vista._proyectar(np.array([punto], float))[0][0]
        for dx, dy in ((0, 0), (0, 3), (0, -3), (3, 0)):
            v.vista.elegir([])
            v.vista.clic(p[0] + dx, p[1] + dy)
            assert [g["expresiones"][x] for x in v.vista.seleccion] == [esperado], (dx, dy)
    v.vista.modo_seleccion = "caras"


def test_detener(ventana):
    v = ventana
    v._cargar("while True: pass\n", None)
    inicio = time.time()
    while time.time() - inicio < 0.5:
        v.app.processEvents()
    v.parar(), esperar(v, 10)
    assert v.estado.text() == "Detenido"


@pytest.mark.parametrize("nombre", ["disco_de_freno", "portico_3d", "armadura_parametrica", "bloque_partido", "malla_por_metodos"])
def test_ejemplos_en_la_ventana(ventana, nombre):
    v = ventana
    v.abrir(EJEMPLOS / f"{nombre}.py", ejemplo=True)
    v.ejecutar("resolver"), esperar(v)
    assert v.escena["error"] is None and v.escena["resultados"]
    for i in range(v.que.count()):
        v.que.setCurrentIndex(i)
    v.instante.setValue(1)
    v._pintar()


def test_termico_y_estructural_por_separado(ventana):
    v = ventana
    v._cargar(
        "from estructural import ModeloSolido\nm = ModeloSolido()\nc = m.caja((0, 0, 0), (4, 1, 1))\n"
        "m.material('x', 200e9, 0.3, conductividad=50, dilatacion=1e-5)\n",
        None,
    )
    esperar(v)
    assert not v.mallar.isEnabled()
    for titulo, campos in (
        ("Ajustes generales", {"Tamaño del elemento": "0.6"}),
        ("Temperatura fija", {"Zona": 'm.caras(x="min")', "Temperatura": "100"}),
        ("Temperatura fija", {"Zona": 'm.caras(x="max")', "Temperatura": "20"}),
    ):
        v.poner_apartado("termico")
        comando(v, titulo, **campos)
        v.comandos._agregar(), esperar(v)
    v.mallar.trigger(), esperar(v)
    assert v.que.currentText() == "Malla" and not v.hecho["estructural"]["mallas"]
    comando(v, "Temperatura permanente")
    v.comandos._agregar(), esperar(v)
    assert v.que.currentText() == "Resultado: termico" and not v.aviso.isVisible()
    v.poner_apartado("estructural")
    comando(v, "Ajustes generales", **{"Tamaño del elemento": "0.35"})
    v.comandos._agregar(), esperar(v)
    comando(v, "Apoyo", Zona='m.caras(x="min")')
    v.comandos._agregar(), esperar(v)
    # El botón escribe el paso en el script, interpola y muestra las temperaturas en la otra malla.
    v.pasar.trigger()
    assert v.dialogo.isVisible() and not v.dialogo.campos["tiempo"].isVisible()
    v.dialogo.campos["sin_esfuerzos"].setText("frío (")
    v.dialogo.campos["aceptar"]()
    assert v.dialogo.isVisible()
    v.dialogo.campos["sin_esfuerzos"].setText("20")
    v.dialogo.campos["aceptar"](), esperar(v)
    assert v.escena["error"] is None and v.que.currentText() == "Resultado: Temperatura interpolada"
    (r,) = v.hecho["estructural"]["resultados"]
    assert r["campos"]["T"] == pytest.approx(100 - 20 * r["malla"]["puntos"][:, 0])
    comando(v, "Análisis estructural")
    v.comandos._agregar(), esperar(v)
    assert v.escena["error"] is None and "ya calculadas" in v._texto_corrida
    codigo = v.editor.codigo()
    exec(compile(codigo, "x", "exec"), {"__name__": "x"})
    # Cambiar lo estructural no invalida lo térmico; cambiar lo térmico, sí.
    v.editor.poner(codigo.replace("0.35", "0.4"))
    assert v.aviso.isVisible()
    v.poner_apartado("termico")
    assert v.que.currentText() == "Resultado: termico" and not v.aviso.isVisible()
    v.editor.poner(codigo.replace(", 100)", ", 90)"))
    assert v.aviso.isVisible()


def test_barras_solido_y_termicos_en_una_lista(ventana):
    v = ventana
    v._cargar(
        "from estructural import ModeloSolido, Modelo\nb = Modelo('plano')\nb.material('x', 200e9)\n"
        "b.seccion_rectangular('s', 0.1, 0.1)\nb.nodo(0), b.nodo(1)\nb.viga(1, 2, 'x', 's')\nb.apoyo(1)\n"
        "b.carga(2, fy=-1)\nrb = b.resolver()\n"
        "s = ModeloSolido()\nc = s.caja((0, 0, 0), (4, 1, 1))\ns.material('x', 200e9, 0.3, conductividad=50, dilatacion=1e-5)\n"
        "s.mallado(0.9)\ns.temperatura(s.caras(x='min'), 100), s.temperatura(s.caras(x='max'), 20)\n"
        "ts = []\nts.append(s.resolver_termico())\ns.mallado(0.7)\ns.apoyo(s.caras(x='min'))\n"
        "s.aplicar_temperatura(ts[0], 20)\nrs = s.resolver()\n",
        None,
    )
    v.ejecutar("resolver"), esperar(v)
    assert v.escena["error"] is None, v.escena["error"]
    for texto in ("Estructura de b", "Geometría de s", "Estructura de b", "Resultado: rb", "Geometría de s"):
        v.que.setCurrentText(texto)
        assert v.que.currentText() == texto
    for a in ("termico", "estructural", "geometria"):
        v.poner_apartado(a)
        for k in range(v.que.count()):
            if k < v.que.count():
                v.que.setCurrentIndex(k)
        if v.comandos.tipo == "barras":
            v.que.setCurrentText("Geometría de s")
    assert not v.fallos and not v.aviso.isVisible()
    termica, estructural = (v.hecho[a]["mallas"][1]["puntos"] for a in ("termico", "estructural"))
    assert len(termica) < len(estructural)
    v.pasar.trigger()
    assert v.dialogo.campos["fuente"].currentText() == "ts[0]"
    v.dialogo.reject()
    # Con dos modelos, cualquier cambio en el script marca como viejo lo calculado.
    v.poner_apartado("termico")
    v.editor.poner(v.editor.codigo() + "\nx = 1\n")
    assert v.aviso.isVisible()


def test_resaltar_filtrar_y_contar_cuerpos(ventana):
    v = ventana
    v._cargar(
        "from estructural import ModeloSolido\nm = ModeloSolido()\nplaca = m.caja((0, 0, 0), (4, 4, 1))\n"
        "perno1 = m.cilindro((1, 1, 1), 'z', 0.3, 2)\nperno2 = m.cilindro((3, 3, 1), 'z', 0.3, 2)\n"
        "m.material('acero', 200e9, 0.3)\nm.material('bronce', 100e9, 0.3)\n"
        "m.asignar('acero', placa, perno1)\nm.asignar('bronce', perno2)\n",
        None,
    )
    esperar(v)
    comando(v, "Restar")
    filas = v._rama_cuerpos()
    filas[1].setSelected(True)
    assert v.vista.seleccion == [(3, 1)] and v.vista._actores["caras"].prop.opacity < 1
    assert "Cuerpo perno1 (volumen 0.56" in v.mensajes.toPlainText().split("\n")[-2]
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
    assert v.vista._actores["caras"].prop.opacity == 1 and not v.arbol.selectedItems()
    v.vista.view_xy()
    v.vista.render()
    p = v.vista._proyectar(np.array([[2.0, 2, 1], [3, 3, 3]]))[0]
    v.vista.clic(*p[0]), v.vista.clic(*p[1])
    assert v.vista.seleccion == [(3, 0), (3, 2)] and filas[0].isSelected() and filas[2].isSelected()
    # En un comando de caras, un cuerpo vale por todas sus caras.
    v.poner_apartado("estructural")
    comando(v, "Presión")
    filas = v._rama_cuerpos()
    filas[2].setSelected(True)
    assert v.comandos.entradas[0].text() == "m.caras(perno2)"
    v.seleccionar.setCurrentText("Caras")
    v.vista.clic(*p[0])
    assert v.vista.seleccion[0][0] == 2 and not v.arbol.selectedItems()
    assert "Cara m.caras(" in v.mensajes.toPlainText() and "de placa)" in v.mensajes.toPlainText()


# ---- malla de un solo sólido --------------------------------------------------------------------
TRES = (
    "from estructural import ModeloSolido\nm = ModeloSolido()\na = m.caja((0, 0, 0), (1, 1, 1))\n"
    "b = m.caja((1, 0, 0), (1, 1, 1))\nm.caja((2, 0, 0), (1, 1, 1))\nm.unir_caras(*m.cuerpos)\n"
)


def test_mallas_aparte_en_el_script():
    codigo = "m = X()\na = m.caja()\nm.analisis('termico')\nm.mallado(1)\nr = m.resolver_termico()\n"
    uno, _ = guion.insertar(codigo, "m.mallar(a)", "modelo", "m", "termico")
    dos, _ = guion.insertar(uno, "m.mallado(2)", "modelo", "m", "termico")
    tres, _ = guion.insertar(dos, "m.mallar(b, m.cuerpos[2])", "modelo", "m", "termico")
    assert [x for x in tres.split("\n") if ".mal" in x] == [
        "m.mallado(1)", "m.mallar(a)", "m.mallado(2)", "m.mallar(b, m.cuerpos[2])",
    ]  # fmt: skip
    assert guion.mallas_aparte(tres, "m", "termico") == ["a", "b", "m.cuerpos[2]"]
    assert guion.mallas_aparte(tres, "m", "estructural") == []
    # La geometría nueva va antes de cualquier malla.
    nuevo, linea = guion.insertar(tres, "c = m.caja()", "modelo", "m", "geometria")
    assert linea == 3, nuevo


def test_volver_a_mallar_un_solido_conserva_a_los_demas():
    def mallas(codigo):
        return [x[2:] for x in codigo.split("\n") if "mallar" in x or "quitar_malla" in x]

    base = "m = X()\na = m.caja()\nm.analisis('termico')\n"
    c = base
    for solidos in (["b"], ["b"], ["a"], ["b"]):
        c, _ = guion.mallar_aparte(c, solidos, "m", "termico")
    # La primera de b se queda: a usa sus nodos. Repetirla sin nada en medio sí la reemplaza.
    assert mallas(c) == ["mallar(b)", "mallar(a)", "mallar(b)"]
    c, _ = guion.quitar_malla(c, ["b"], "m", "termico")
    assert mallas(c) == ["mallar(b)", "mallar(a)", "quitar_malla(b)"] and guion.mallas_aparte(c, "m", "termico") == ["a"]
    c, _ = guion.quitar_malla(c, ["a"], "m", "termico")
    assert guion.mallas_aparte(c, "m", "termico") == []
    # Lo demás del renglón y los comentarios se quedan.
    c = base + "m.mallado(5); m.mallar(a); m.refinar(b, 1)  # fino\n"
    assert guion.quitar_malla(c, ["a"], "m", "termico")[0] == base + "m.mallado(5); m.refinar(b, 1)  # fino\n"
    c = base + "m.mallado(5); m.mallar(a)  # nota\nr = m.resolver_termico()\n"
    assert "m.mallado(5)  # nota\n" in guion.quitar_malla(c, ["a"], "m", "termico")[0]
    # Lo que está antes de los apartados también vale para el otro análisis.
    c = "m = X()\nm.mallar(a)\nm.analisis('termico')\nm.mallado(1)\nm.analisis('estructural')\nm.mallado(2)\n"
    nuevo, _ = guion.mallar_aparte(c, ["a"], "m", "estructural")
    assert nuevo == c + "m.mallar(a)\n"
    nuevo, _ = guion.quitar_malla(c, ["a"], "m", "estructural")
    assert guion.mallas_aparte(nuevo, "m", "termico") == ["a"] and not guion.mallas_aparte(nuevo, "m", "estructural")
    with pytest.raises(ErrorModelo, match="renglón"):
        guion.mallar_aparte("m = X()\nm.analisis('termico'); t = m.resolver_termico()\n", ["a"], "m", "termico")


def opciones(menu):
    return {a.text(): a for a in menu.actions() if a.text() and not a.isSeparator()}


def volumenes(v):
    return {b[2] for b in v._calculado()["mallas"][0]["bloques"]}


def test_clic_derecho_malla_solo_ese_solido(ventana):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    v = ventana
    v._cargar(TRES, None), esperar(v)
    v.poner_apartado("estructural")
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
    opciones(menu)["Mallar solo este sólido"].trigger(), esperar(v)
    assert v.escena["error"] is None and "m.mallar(b)\n" in v.editor.codigo()
    assert v.que.currentText() == "Malla" and len(volumenes(v)) == 1 and not v.aviso.isVisible()
    # Desde la vista de la malla: el que sigue, que no tiene variable, y luego quitar el primero.
    v.vista.view_xz()
    v.vista.render()
    antes = v._calculado()["mallas"][0]
    opciones(derecho((2.5, 0, 0.5)))["Mallar solo este sólido"].trigger(), esperar(v)
    assert "m.mallar(m.cuerpos[2])\n" in v.editor.codigo() and len(volumenes(v)) == 2
    ahora = v._calculado()["mallas"][0]
    ids = v._modelo()["cuerpos"][1]["ids"]

    def puntos(malla):
        nodos = np.unique(np.concatenate([c.ravel() for _, c, k in malla["bloques"] if k in ids]))
        return np.sort(malla["puntos"][nodos].round(9), axis=0)

    assert np.array_equal(puntos(antes), puntos(ahora))
    # Mallar otra vez b no cambia al vecino, que usa sus nodos; quitarle la malla, tampoco.
    ids = v._modelo()["cuerpos"][2]["ids"]
    comando(v, "Refinar una zona", Zona="b", Tamaño="0.1")
    v.comandos._agregar(), esperar(v)
    v.mallar_solidos(["b"], "estructural"), esperar(v)
    otra = v._calculado()["mallas"][0]
    assert v.escena["error"] is None and len(otra["puntos"]) > 1.5 * len(ahora["puntos"])
    assert np.array_equal(puntos(otra), puntos(ahora))
    v.vista.view_xz()
    v.vista.render()
    menu = derecho((1.5, 0, 0.5))
    opciones(menu)["Quitar su malla"].trigger(), esperar(v)
    assert "m.quitar_malla(b)" in v.editor.codigo() and volumenes(v) == set(ids)
    assert np.array_equal(puntos(v._calculado()["mallas"][0]), puntos(ahora))
    # Malla completa los que faltan.
    v.mallar.trigger(), esperar(v)
    assert len(volumenes(v)) == 3 and "Se conserva la malla de 1" in v._texto_corrida
    menu.close()


def test_menu_en_el_arbol_y_formularios_con_el_solido(ventana):
    v = ventana
    v._cargar(TRES, None), esperar(v)
    v.poner_apartado("termico")
    v._rama_cuerpos()[0].setSelected(True)
    v._menu_del_arbol(v.arbol.visualItemRect(v._rama_cuerpos()[0]).center())
    m = opciones(v.menu)
    v.menu.close()
    assert "Quitar su malla" not in m
    m["Tamaño de sus elementos..."].trigger()
    assert v.comandos.entradas[0].text() == "a" and v.lado.currentWidget() is v.comandos
    v.comandos.entradas[1].setText("0.2")
    v.comandos._agregar(), esperar(v)
    v._abrir_menu([0], v.pos())
    metodos = next(a.menu() for a in v.menu.actions() if a.menu())
    next(a for a in metodos.actions() if a.text().startswith("Hexaedros ordenados")).trigger()
    v.menu.close()
    assert v.comandos.entradas[0].currentText() == "a"
    v.comandos._agregar(), esperar(v)
    v._abrir_menu([0], v.pos())
    opciones(v.menu)["Mallar solo este sólido"].trigger(), esperar(v)
    v.menu.close()
    assert v.escena["error"] is None and {t for t, _, _ in v._calculado()["mallas"][0]["bloques"]} == {25}
    # Un ajuste nuevo no toca lo ya mallado, y volver a mallar el sólido sí lo usa.
    comando(v, "Dividir aristas", Aristas='m.aristas(a, y="min", z="min")', Divisiones="3")
    v.comandos._agregar(), esperar(v)
    assert "Conservan la malla que ya tenían: a." in v.mensajes.toPlainText()
    exec(compile(v.editor.codigo(), "x", "exec"), {"__name__": "x"})
    # En la pestaña Geometría se escoge para qué análisis.
    v.poner_apartado("geometria")
    v._abrir_menu([0, 1], v.pos())
    m = opciones(v.menu)
    v.menu.close()
    assert "Quitar su malla del análisis térmico" in m and "Quitar su malla del análisis estructural" not in m
    m["Mallar solo estos 2 sólidos (análisis estructural)"].trigger(), esperar(v)
    assert v.apartado == "estructural" and len(volumenes(v)) == 2
    v.poner_apartado("termico")
    v.quitar_malla(["a"], "termico"), esperar(v)
    assert "m.mallar(a)" not in v.editor.codigo() and not v._calculado()["mallas"]


def test_malla_mezclada_se_dibuja_con_piramides(ventana):
    v = ventana
    v._cargar(TRES + "m.mallado(0.5)\nm.estructurar(a, 2, 2, 2)\nm.tetraedros(b)\nm.mallar(b)\n", None), esperar(v)
    v.poner_apartado("estructural")
    v.mallar.trigger(), esperar(v)
    assert {25, 27, 24} <= {t for t, _, _ in v._calculado()["mallas"][0]["bloques"]}
    assert v.vista._actores["solido"].mapper.dataset.n_cells and v.vista.cuerpo_en(5, 5) is None


def test_probar_no_se_queda_esperando_si_falta_el_archivo(ventana, tmp_path):
    from estructural.aplicacion.ventana import _probar

    assert _probar(None, ventana, str(tmp_path / "no.py"), str(tmp_path / "a.png")) == 1
    assert "no existe" in (tmp_path / "a.txt").read_text(encoding="utf-8")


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
    codigo = "m = X()\nc = m.caja()\n"
    for orden, lugar, apartado in (
        ("r = m.resolver()", "final", "estructural"),
        ("t = m.resolver_termico()", "final", "termico"),
        ("m.mallado(1)", "modelo", "termico"),
        ("m.mallado(2)", "modelo", "estructural"),
        ("d = m.esfera()", "modelo", "geometria"),
    ):
        codigo, n = guion.insertar(codigo, orden, lugar, "m", apartado)
        assert codigo.split("\n")[n - 1] == orden
    for sin_esfuerzos in (20, 30):
        codigo, n = guion.poner_temperatura(codigo, f"m.aplicar_temperatura(t, {sin_esfuerzos})", "m")
        assert codigo.split("\n")[n - 1].endswith(f"{sin_esfuerzos})")
    ordenes = [x for x in codigo.split("\n") if x and not x.startswith("#")]
    assert ordenes == [
        "m = X()", "c = m.caja()", "d = m.esfera()",
        'm.analisis("termico")', "m.mallado(1)", "t = m.resolver_termico()",
        'm.analisis("estructural")', "m.mallado(2)", "m.aplicar_temperatura(t, 30)", "r = m.resolver()",
    ]  # fmt: skip
    assert guion.temperatura_actual(codigo) == {"fuente": "t", "sin_esfuerzos": "30"}
    assert guion.resultados_termicos(codigo) == [("t", False)]
    assert "resolver()" not in guion.sin_estructural(codigo) and "resolver_termico" in guion.sin_estructural(codigo)


@pytest.mark.parametrize(
    "resto",
    [
        "r = calcular(m)\n",
        "for i in (1, 2):\n    t = m.resolver_termico()\n    r = m.resolver()\n",
        "r = m.resolver()\nt = m.resolver_termico()\n",
        "t = m.resolver_termico()\nr = calcular(m)\n",
    ],
)
def test_una_carga_siempre_va_antes_de_su_calculo(resto):
    codigo = "def calcular(q):\n    return q.resolver()\nm = X()\nm.b()\n" + resto
    lineas = guion.insertar(codigo, "a", "modelo", "m", "estructural")[0].split("\n")
    calculo = next(k for k, x in enumerate(lineas) if "= calcular(" in x or ("resolver()" in x and "return" not in x))
    assert lineas.index("a") <= calculo
    if "termico" in resto and "calcular" not in resto:
        with pytest.raises(ErrorModelo, match="a mano"):
            guion.poner_temperatura(codigo, "m.aplicar_temperatura(t)", "m")


def test_agregar_el_termico_a_un_script_estructural():
    codigo = "m = X()\nm.mallado(1)\n# Cálculo\nr = m.resolver()\n"
    for orden, lugar in (("m.mallado(5)", "modelo"), ("t = m.resolver_termico()", "final"), ("m.temperatura()", "modelo")):
        codigo, n = guion.insertar(codigo, orden, lugar, "m", "termico")
        assert codigo.split("\n")[n - 1] == orden
    codigo, _ = guion.poner_temperatura(codigo, "m.aplicar_temperatura(t)", "m")
    assert [x for x in codigo.split("\n") if x and x[0] != "#"] == [
        "m = X()", "m.mallado(1)", 'm.analisis("termico")', "m.mallado(5)", "m.temperatura()", "t = m.resolver_termico()",
        'm.analisis("estructural")', "m.aplicar_temperatura(t)", "r = m.resolver()",
    ]  # fmt: skip
