"""Formularios de los comandos: cada uno termina en una línea del script."""

from __future__ import annotations

import ast
import html
import re
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import perfiles
from ..archivos import PROPIEDADES
from ..errores import ModelError
from . import catalogo
from .guion import leer_material, nombre_libre, temperatura_actual
from .propiedad import VentanaPropiedad, boton, leer_curva

SELECCION = ("faces", "edges", "points", "region")
AYUDA_TIPOS = {
    "body": "Choose a body, or click it in the 3D view.",
    "bodies": "Check one or more bodies, or click them in the 3D view.",
    "faces": "Click the faces in the 3D view; Ctrl adds more. You can also type a selection such as m.faces(z=\"max\").",
    "edges": "Click the edges in the 3D view; Ctrl adds more.",
    "points": "Click the points in the 3D view; Ctrl adds more.",
    "region": "Click faces, edges or points in the 3D view, or type a body.",
    "material": "A material defined in the Geometry tab.",
}
# Texto y descripción del botón de cada grupo.
BOTONES = {
    "Solve": ("Add and solve", "Write the analysis in the script and run it"),
    "Temperature mapping": ("Interpolate", "Write this step in the script and show the temperatures on the structural mesh"),
}


def _doblar(texto):
    """Como texto con formato, Qt parte en renglones una descripción larga."""
    return f"<qt>{html.escape(texto)}</qt>" if texto else ""


class _Cuerpos(QWidget):
    """Casillas para elegir varios cuerpos."""

    def __init__(self, variables):
        super().__init__()
        c = QVBoxLayout(self)
        c.setContentsMargins(0, 0, 0, 0)
        c.setSpacing(2)
        self.casillas = [QCheckBox(v) for v in variables]
        for x in self.casillas:
            x.setToolTip("Include this body in the command. You can also click it in the 3D view")
            c.addWidget(x)
        if not variables:
            c.addWidget(QLabel("There are no named bodies"))

    def text(self):
        return ", ".join(x.text() for x in self.casillas if x.isChecked())


class _Propiedad(QWidget):
    """Una propiedad de un material: una palomita si ya está definida y el botón que abre su ventana."""

    def __init__(self, campo, dueno):
        super().__init__()
        self.clave, self.dueno = campo.clave, dueno
        self.marca = QLabel()
        self.marca.setMinimumWidth(18)
        self.editar = boton("Edit...", f"Open a window to define the {PROPIEDADES[self.clave][1].lower()}", self._editar)
        c = QHBoxLayout(self)
        c.setContentsMargins(0, 0, 0, 0)
        c.addWidget(self.marca)
        c.addStretch(1)
        c.addWidget(self.editar)
        self.poner(campo.defecto)

    def text(self):
        return self._texto

    def poner(self, texto):
        """`texto` es como está en el script; vacío si no está definida."""
        self._texto = texto.strip()
        signo, color, ayuda = "", "", "Not defined"
        if self._texto and (self._texto != "None" or self.clave == "nu"):
            signo, color, ayuda = "✓", "#2e9e5b", self._texto if len(self._texto) < 200 else self._texto[:200] + "…"
            try:
                leer_curva(self._texto, self.clave, self.dueno.carpeta())
            except ModelError as e:
                signo, color, ayuda = "⚠", "#d68a00", str(e)
        self.marca.setText(signo)
        self.marca.setStyleSheet(f"color: {color}; font-size: 13pt; font-weight: bold;" if signo else "")
        self.marca.setToolTip(_doblar(ayuda))

    setText = poner

    def _editar(self):
        self.dueno.editar_propiedad(self.clave)


class _Perfil(QWidget):
    """Un perfil del catálogo: familia, tamaño, su dibujo y sus propiedades."""

    def __init__(self, texto):
        super().__init__()
        self.familia, self.tamano, self.dibujo, self.datos = QComboBox(), QComboBox(), Contorno(), QLabel()
        for k, titulo in perfiles.FAMILIAS.items():
            self.familia.addItem(titulo, k)
        self.familia.setToolTip("Family of profiles")
        self.tamano.setToolTip("Designation. You can type it to find it")
        self.tamano.setEditable(True)
        self.tamano.setInsertPolicy(QComboBox.NoInsert)
        self.datos.setForegroundRole(QPalette.PlaceholderText)
        for w in (self.familia, self.tamano):
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.unidad = "m"
        c = QVBoxLayout(self)
        c.setContentsMargins(0, 0, 0, 0)
        for w in (self.familia, self.tamano, self.dibujo, self.datos):
            c.addWidget(w)
        self.familia.currentIndexChanged.connect(self._llenar)
        self.tamano.currentTextChanged.connect(self.ver)
        self.setText(texto)

    def _llenar(self, *_):
        self.tamano.blockSignals(True)
        self.tamano.clear()
        self.tamano.addItems(perfiles.nombres(self.familia.currentData()))
        self.tamano.blockSignals(False)
        self.ver()

    def text(self):
        return self.tamano.currentText()

    def setText(self, texto):
        try:
            self.familia.setCurrentIndex(self.familia.findData(perfiles.buscar(texto)["family"]))
        except ModelError:
            pass
        if not self.tamano.count():
            self._llenar()
        self.tamano.setCurrentText(texto)

    def ver(self, *_):
        try:
            p, _ = perfiles.propiedades(self.text(), self.unidad)
        except ModelError:
            self.dibujo.poner([])
            self.datos.setText("Not in the catalog")
            return
        self.dibujo.poner(p.contorno)
        u = self.unidad
        self.datos.setText(f"A = {p.A:.4g} {u}²\nIz = {p.Iz:.4g} {u}⁴\nIy = {p.Iy:.4g} {u}⁴\nJ = {p.J:.4g} {u}⁴")


class Contorno(QWidget):
    """Dibujo de una sección, con el eje y hacia arriba."""

    def __init__(self):
        super().__init__()
        self.lazos = []
        self.setFixedHeight(110)

    def poner(self, lazos):
        self.lazos = lazos
        self.update()

    def paintEvent(self, _):
        if not self.lazos:
            return
        lo, hi = self.lazos[0].min(0), self.lazos[0].max(0)
        escala = min((self.height() - 12) / (hi[0] - lo[0]), (self.width() - 12) / (hi[1] - lo[1]))
        cy, cz = (lo + hi) / 2
        camino = QPainterPath()
        for x in self.lazos:
            camino.addPolygon(QPolygonF([
                QPointF(self.width() / 2 + (z - cz) * escala, self.height() / 2 - (y - cy) * escala) for y, z in (*x, x[0])
            ]))  # fmt: skip
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#38424e"), 1))
        p.setBrush(QColor("#8fa9c4"))
        p.drawPath(camino)
        p.end()


class Comandos(QWidget):
    """Lista de comandos y formulario del comando elegido."""

    agregar = Signal(str, str)  # línea del script y lugar
    buscar = Signal(object, str, object)  # comando, la búsqueda como se escribe en el script y sus argumentos
    pide_seleccion = Signal(str)  # cuerpos, caras, aristas, puntos o zona; vacío si no hace falta
    otro_lado = Signal()  # la selección de la vista pasa a otro campo del mismo formulario

    def __init__(self):
        super().__init__()
        self.escena, self.codigo, self.modelo, self.tipo, self.apartado = {}, "", "m", None, "geometria"
        self.comando, self.entradas = None, []
        self.termicos = []  # cómo se escribe cada resultado térmico del script
        self.carpeta = Path.home  # dónde se buscan los archivos
        self.relativa = str  # cómo se escribe en el script la ruta de un archivo
        self._de_la_vista = {}  # {posición del campo: selección que escribió la vista}
        self._activo = None  # campo que recibe la selección, si el comando tiene varios
        self._cargado = "", None  # material que muestra el formulario y sus propiedades en el script
        self.arbol = QTreeWidget()
        self.arbol.setHeaderHidden(True)
        self.arbol.setIndentation(14)
        self.arbol.itemClicked.connect(self._clic)
        self.arbol.itemActivated.connect(self._clic)
        self.titulo = QLabel()
        self.titulo.setStyleSheet("font-weight: bold; font-size: 11pt;")
        self.campos = QWidget()
        self.nota = QLabel()
        self.nota.setWordWrap(True)
        self.nota.setForegroundRole(QPalette.PlaceholderText)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #d64545;")
        self.boton = QPushButton("Add to model")
        self.boton.clicked.connect(self._agregar)
        c = QVBoxLayout(self)
        c.setContentsMargins(6, 6, 6, 6)
        c.addWidget(self.arbol, 1)
        for w in (self.titulo, self.campos, self.nota, self.error, self.boton):
            c.addWidget(w)
        self.caja = c
        self.poner_tipo("solido", "geometria")
        self.elegir(None)

    def avisar(self, texto):
        self.error.setText(texto)
        self.error.setVisible(bool(texto))

    def poner_tipo(self, tipo, apartado="geometria"):
        """Lista los comandos de un tipo de modelo; los de sólidos dependen de la pestaña."""
        if (tipo, apartado) == (self.tipo, self.apartado):
            return
        self.tipo, self.apartado = tipo, apartado
        self.arbol.clear()
        grupos = {}
        for k in catalogo.SOLIDO if tipo == "solido" else catalogo.BARRAS:
            if tipo == "solido" and apartado not in k.apartados:
                continue
            if k.grupo not in grupos:
                g = QTreeWidgetItem([k.grupo])
                g.setFlags(Qt.ItemIsEnabled)
                g.setToolTip(0, _doblar(catalogo.AYUDA_GRUPOS.get(k.grupo, "")))
                self.arbol.addTopLevelItem(g)
                grupos[k.grupo] = g
            i = QTreeWidgetItem([k.titulo])
            i.setData(0, Qt.UserRole, k)
            i.setToolTip(0, _doblar(k.nota))
            grupos[k.grupo].addChild(i)
        self.arbol.topLevelItem(0).setExpanded(True)
        self.elegir(None)

    def mostrar(self, comando):
        """Elige un comando y lo señala en la lista."""
        for i in range(self.arbol.topLevelItemCount()):
            g = self.arbol.topLevelItem(i)
            for k in range(g.childCount()):
                if g.child(k).data(0, Qt.UserRole) is comando:
                    g.setExpanded(True)
                    self.arbol.setCurrentItem(g.child(k))
                    self.arbol.scrollToItem(g.child(k))
        self.elegir(comando)

    def _clic(self, item, *_):
        k = item.data(0, Qt.UserRole)
        if k is None:
            item.setExpanded(not item.isExpanded())
        else:
            self.elegir(k)

    def actualizar(self, escena, codigo, modelo, tipo, termicos=()):
        """Pone al día los cuerpos, materiales y resultados térmicos, sin perder lo ya escrito."""
        self.codigo, self.modelo = codigo, modelo
        self.poner_tipo(tipo, self.apartado)
        cambia = [self._opciones(escena, t) != self._opciones(self.escena, t) for t in ("body", "material", "section")]
        cambia.append(self.termicos != list(termicos))
        self.escena, self.termicos = escena, list(termicos)
        if self.comando and any(cambia):
            textos = [self._texto(e) for e in self.entradas]
            cargado, aviso = self._cargado, self.error.text() if not self.error.isHidden() else ""
            self.elegir(self.comando)
            self._cargado = cargado
            self.avisar(aviso)
            for e, t in zip(self.entradas, textos):
                if isinstance(e, QLineEdit):
                    e.setText(t)
                elif isinstance(e, _Cuerpos):
                    for x in e.casillas:
                        x.setChecked(x.text() in t.split(", "))
                elif isinstance(e, (_Propiedad, _Perfil)):
                    e.setText(t)
                elif t:
                    e.setCurrentText(t)
        for e in self.entradas:  # un archivo pudo aparecer, cambiar o borrarse
            if isinstance(e, _Propiedad):
                e.poner(e.text())

    def _opciones(self, escena, tipo):
        if tipo == "termico":
            return self.termicos
        if tipo == "nombre_material":
            return list(escena.get("materials", ()))
        if tipo in ("body", "bodies"):
            return [c["variable"] for c in escena.get("bodies", ()) if c["variable"]]
        clave = {"material": "materials", "section": "sections"}[tipo]
        return [f'"{n}"' for n in escena.get(clave, ())]

    @staticmethod
    def _texto(e):
        return e.currentText() if isinstance(e, QComboBox) else e.text()

    def elegir(self, comando):
        self.comando, self.entradas, self._activo, self._de_la_vista = comando, [], None, {}
        nuevo = QWidget()
        f = QFormLayout(nuevo)
        f.setContentsMargins(0, 0, 0, 0)
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        pide = ""
        for c in comando.campos if comando else ():
            fila = e = QLineEdit(c.defecto)
            if c.tipo in ("opcion", "body", "material", "section", "termico", "nombre_material"):
                fila = e = QComboBox()
                e.addItems([""] * (c.opcional and not c.opciones))
                e.addItems(c.opciones or self._opciones(self.escena, c.tipo))
                e.setEditable(True)
                if c.defecto:
                    e.setCurrentText(self._unidad() if c.clave == "units" else c.defecto)
                if c.tipo == "termico":
                    e.setCurrentIndex(e.count() - 1)
                    e.lineEdit().setPlaceholderText("No thermal analysis in the script yet")
                elif c.tipo == "nombre_material":
                    e.activated.connect(lambda _, e=e: self.cargar_material(e.currentText()))
                    e.lineEdit().editingFinished.connect(lambda e=e: self._escribio_material(e.currentText()))
            elif c.tipo == "perfil":
                fila = e = _Perfil(c.defecto)
            elif c.tipo == "propiedad":
                fila = e = _Propiedad(c, self)
            elif c.tipo == "bodies":
                fila = e = _Cuerpos(self._opciones(self.escena, "body"))
            elif c.tipo in SELECCION:
                pide = c.tipo
                if self._activo is None:
                    self._activo = len(self.entradas)
                e.installEventFilter(self)
                e.setPlaceholderText("Click in the 3D view")
            elif c.tipo in ("file", "resultados"):
                fila = QWidget()
                h = QHBoxLayout(fila)
                h.setContentsMargins(0, 0, 0, 0)
                b = boton("Browse", "Choose the file on this computer", lambda e=e, t=c.tipo: self._buscar(e, t))
                h.addWidget(e, 1)
                h.addWidget(b)
            elif c.opcional:
                e.setPlaceholderText("Optional")
            if isinstance(e, QLineEdit):
                e.returnPressed.connect(self._agregar)
            f.addRow(c.etiqueta, fila)
            ayuda = _doblar(c.ayuda or AYUDA_TIPOS.get(c.tipo, "") or comando.nota)
            f.labelForField(fila).setToolTip(ayuda)
            if not isinstance(e, _Propiedad):
                e.setToolTip(ayuda)
            self.entradas.append(e)
        self._unir_unidades()
        if comando and comando.grupo == catalogo.ACOPLAR:
            self._poner_temperatura_actual()
        self.caja.replaceWidget(self.campos, nuevo)
        self.campos.hide()
        self.campos.deleteLater()
        self.campos = nuevo
        self.titulo.setText(comando.titulo if comando else "Choose a command")
        self.nota.setText(comando.nota if comando else "Each command writes one line in the script.")
        self.error.hide()
        self.boton.setVisible(bool(comando))
        grupo = comando.grupo if comando else ""
        texto, ayuda = BOTONES.get(grupo, ("Add to model", "Write this command in the script and update the view"))
        if comando and comando.accion:
            texto, ayuda = "Find", "Look for them and show them in the view. Nothing changes until you confirm"
        self.boton.setText(texto)
        self.boton.setToolTip(ayuda)
        if not pide and any(c.tipo in ("body", "bodies") for c in (comando.campos if comando else ())):
            pide = "bodies"
        self._cargado = "", None
        if comando and comando.lugar == "material":
            self._escribio_material(self.entradas[0].currentText())
        self.pide_seleccion.emit(pide)

    def _unidad(self):
        """La última unidad que usó el script o, si no hay, la que corresponde al módulo E de sus materiales."""
        usadas = re.findall(r"""units\s*=\s*["'](\w+)["']""", self.codigo)
        if usadas and usadas[-1] in perfiles.UNIDADES:
            return f'"{usadas[-1]}"'
        E = max(self.escena.get("modulos", ()), default=0)
        if 2.7e4 <= E <= 3.1e4 or 1e6 <= E < 1e8:  # ksi o psi
            return '"in"'
        return '"mm"' if 1e3 <= E < 1e6 else '"m"'

    def _unir_unidades(self):
        """El catálogo muestra las propiedades en la unidad elegida en el formulario."""
        perfil = next((e for e in self.entradas if isinstance(e, _Perfil)), None)
        unidad = next((e for c, e in zip(self.comando.campos if self.comando else (), self.entradas) if c.clave == "units"), None)
        if perfil and unidad:
            def cambiar(texto):
                if texto.strip("\"'") in perfiles.UNIDADES:
                    perfil.unidad = texto.strip("\"'")
                    perfil.ver()

            unidad.currentTextChanged.connect(cambiar)
            cambiar(unidad.currentText())

    def _poner_temperatura_actual(self):
        """Parte de lo que ya dice el script: agregar de nuevo reemplaza ese paso."""
        actual = temperatura_actual(self.codigo, self.modelo)
        for c, e in zip(self.comando.campos, self.entradas):
            v = actual.get(c.clave or "source")
            if v and c.clave:
                e.setText(v)
            elif v and c.tipo == "termico" and v in self.termicos:
                e.setCurrentText(v)
            elif v and c.tipo == "resultados" and v[0] in "\"'":
                e.setText(ast.literal_eval(v))

    def _buscar(self, entrada, tipo):
        titulo, filtro = {
            "file": ("Import", "CAD (*.step *.stp *.iges *.igs *.brep)"),
            "resultados": ("Thermal results file", "Myon-X thermal results (thermal*.myx);;Myon-X results (*.myx)"),
        }[tipo]
        a, _ = QFileDialog.getOpenFileName(self, titulo, str(self.carpeta()), filtro)
        if a:
            entrada.setText(self.relativa(a))

    def cargar_material(self, nombre):
        """Pone en el formulario las propiedades que ya tiene un material del script. Devuelve si pudo."""
        datos = leer_material(self.codigo, self.modelo, nombre)
        for c, e in zip(self.comando.campos, self.entradas):
            texto = (datos or {}).get(c.clave, "")
            if isinstance(e, _Propiedad):
                e.poner(texto)
            elif c.clave:
                e.setText(texto)
        self._cargado = nombre, datos
        self.avisar(f"{nombre} is not defined in a simple line of the script; edit it there" if datos is None else "")
        return datos is not None

    def editar_propiedad(self, clave):
        """Abre la ventana de una propiedad. Al aceptarla queda en el formulario, aunque se haya vuelto a armar."""
        actual = self._propiedad(clave)
        d = self.dialogo = VentanaPropiedad(
            self.window(), clave, actual.text(), self.entradas[0].currentText().strip(), self.carpeta, self.relativa
        )
        d.setAttribute(Qt.WA_DeleteOnClose)

        def listo():
            e = self._propiedad(clave)
            if e:
                e.poner(d.texto)
                self.avisar("")

        d.accepted.connect(listo)
        d.open()

    def _propiedad(self, clave):
        return next((e for e in self.entradas if isinstance(e, _Propiedad) and e.clave == clave), None)

    def _escribio_material(self, nombre):
        """Al escribir el nombre de un material que ya existe, muestra sus propiedades."""
        nombre = nombre.strip()
        if nombre != self._cargado[0] and self._existe_material(nombre):
            self.cargar_material(nombre)

    def _existe_material(self, nombre):
        if leer_material(self.codigo, self.modelo, nombre) is not None:
            return True
        # Uno definido, por ejemplo, en un ciclo solo se conoce por el modelo ya calculado.
        return nombre in self._opciones(self.escena, "nombre_material") and nombre in self.codigo

    def _revisar_material(self):
        """No deja reemplazar un material sin haber mostrado antes lo que tiene."""
        nombre = self.entradas[0].currentText().strip()
        if not self._existe_material(nombre):
            if any(e.text() for e in self.entradas if isinstance(e, _Propiedad)):
                return True
            self.avisar("Define at least one property: press Edit... next to it")
            return False
        datos = leer_material(self.codigo, self.modelo, nombre)
        if datos is not None and self._cargado == (nombre, datos):
            return True
        if self.cargar_material(nombre):
            self.avisar(f"{nombre} already exists. These are its current properties: change them and press the button again")
        return False

    def eventFilter(self, e, evento):
        if evento.type() == QEvent.FocusIn and e in self.entradas and self.entradas.index(e) != self._activo:
            self._activo = self.entradas.index(e)
            self.otro_lado.emit()
        return super().eventFilter(e, evento)

    def poner_seleccion(self, texto):
        """Escribe la selección de la vista en el campo que la espera."""
        if self._activo is not None:
            self.entradas[self._activo].setText(texto)
            self._de_la_vista[self._activo] = texto

    def poner_cuerpos(self, variables):
        """Escribe los cuerpos elegidos: el primero en el campo de un solo cuerpo, los demás en la lista."""
        campos = self.comando.campos if self.comando else ()
        if not any(c.tipo in ("body", "bodies") for c in campos):
            tipo = next((c.tipo for c in campos if c.tipo in SELECCION), "")
            metodo = "faces" if tipo == "region" else tipo
            self.poner_seleccion(" + ".join(f"{self.modelo}.{metodo}({v})" for v in variables))
            return
        for c, e in zip(campos, self.entradas):
            if c.tipo == "body" and variables and not c.opcional:
                e.setCurrentText(variables[0])
                variables = variables[1:]
            elif c.tipo == "bodies":
                for x in e.casillas:
                    x.setChecked(x.text() in variables)

    def olvidar_seleccion(self):
        """Quita una selección hecha en una vista anterior, donde podía ser otra cara."""
        for k, texto in self._de_la_vista.items():
            if self.entradas[k].text() == texto:
                self.entradas[k].setText("")
        self._de_la_vista = {}

    def _agregar(self):
        k = self.comando
        if k.lugar == "material" and not self._revisar_material():
            return
        try:
            variable = nombre_libre(self.codigo, k.base) if k.base else ""
            valores = [self._texto(e) for e in self.entradas]
            orden = catalogo.escribir(k, valores, self.modelo, variable)
            argumentos = {c.clave: v for c, v in catalogo.argumentos(k, valores)}
        except ModelError as e:
            self.avisar(str(e))
            return
        self.avisar("")
        if k.accion:
            self.buscar.emit(k, orden, argumentos)
            return
        self.agregar.emit(orden, k.lugar)
        if k.lugar == "material" and self.comando is k:
            nombre = self.entradas[0].currentText().strip()
            self._cargado = nombre, leer_material(self.codigo, self.modelo, nombre)
        for c, e in zip(k.campos, self.entradas):
            if c.tipo in SELECCION:
                e.setText("")
        self._activo = next((i for i, c in enumerate(k.campos) if c.tipo in SELECCION), None)
