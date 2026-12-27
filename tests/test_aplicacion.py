import inspect
import os
import sys
import time
from pathlib import Path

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
    codigo = "t = m.resolver_termico()\nm.mallado(1)\nr = m.resolver()\n"
    assert guion.insertar(codigo, "a", "acoplar")[1] == 3
    assert guion.insertar(codigo, "a", "modelo")[1] == 1
    assert guion.insertar("", "a") == ("a\n", 1)


def test_nombres_y_modelo():
    assert guion.nombre_libre("caja = 1\ncaja2 = 3", "caja") == "caja3"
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
        compile(orden, "orden", "exec")


def test_formulario_rechaza_lo_que_no_se_entiende():
    k = next(k for k in catalogo.SOLIDO if k.metodo == "caja")
    assert catalogo.escribir(k, ["0, 0, 0", "(a, b, 2*c)"], "m", "x") == "x = m.caja((0, 0, 0), (a, b, 2*c))"
    for malo in ("", "1, 2,, 3", "1; import os"):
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
    v.comandos.elegir(next(k for k in lista if k.titulo == titulo))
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


def test_detener(ventana):
    v = ventana
    v._cargar("while True: pass\n", None)
    inicio = time.time()
    while time.time() - inicio < 0.5:
        v.app.processEvents()
    v.parar(), esperar(v, 10)
    assert v.estado.text() == "Detenido"


@pytest.mark.parametrize("nombre", ["disco_de_freno", "portico_3d", "armadura_parametrica", "bloque_partido"])
def test_ejemplos_en_la_ventana(ventana, nombre):
    v = ventana
    v.abrir(EJEMPLOS / f"{nombre}.py", ejemplo=True)
    v.ejecutar("resolver"), esperar(v)
    assert v.escena["error"] is None and v.escena["resultados"]
    for i in range(v.que.count()):
        v.que.setCurrentIndex(i)
    v.instante.setValue(1)
    v._pintar()
