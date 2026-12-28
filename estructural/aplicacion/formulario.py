"""Formularios de los comandos: cada uno termina en una línea del script."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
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

from ..errores import ErrorModelo
from . import catalogo
from .guion import nombre_libre

SELECCION = ("caras", "aristas", "puntos", "zona")


class _Cuerpos(QWidget):
    """Casillas para elegir varios cuerpos."""

    def __init__(self, variables):
        super().__init__()
        c = QVBoxLayout(self)
        c.setContentsMargins(0, 0, 0, 0)
        c.setSpacing(2)
        self.casillas = [QCheckBox(v) for v in variables]
        for x in self.casillas:
            c.addWidget(x)
        if not variables:
            c.addWidget(QLabel("No hay cuerpos con nombre"))

    def text(self):
        return ", ".join(x.text() for x in self.casillas if x.isChecked())


class Comandos(QWidget):
    """Lista de comandos y formulario del comando elegido."""

    agregar = Signal(str, str)  # línea del script y lugar
    pide_seleccion = Signal(str)  # cuerpos, caras, aristas, puntos o zona; vacío si no hace falta

    def __init__(self):
        super().__init__()
        self.escena, self.codigo, self.modelo, self.tipo, self.apartado = {}, "", "m", None, "geometria"
        self.comando, self.entradas = None, []
        self._de_la_vista = ""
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
        self.nota.setStyleSheet("color: #5d6875;")
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #b3261e;")
        self.boton = QPushButton("Agregar al modelo")
        self.boton.clicked.connect(self._agregar)
        c = QVBoxLayout(self)
        c.setContentsMargins(6, 6, 6, 6)
        c.addWidget(self.arbol, 1)
        for w in (self.titulo, self.campos, self.nota, self.error, self.boton):
            c.addWidget(w)
        self.caja = c
        self.poner_tipo("solido", "geometria")
        self.elegir(None)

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
                self.arbol.addTopLevelItem(g)
                grupos[k.grupo] = g
            i = QTreeWidgetItem([k.titulo])
            i.setData(0, Qt.UserRole, k)
            grupos[k.grupo].addChild(i)
        self.arbol.topLevelItem(0).setExpanded(True)
        self.elegir(None)

    def _clic(self, item, *_):
        k = item.data(0, Qt.UserRole)
        if k is None:
            item.setExpanded(not item.isExpanded())
        else:
            self.elegir(k)

    def actualizar(self, escena, codigo, modelo, tipo):
        """Pone al día los cuerpos y materiales, sin perder lo ya escrito."""
        self.codigo, self.modelo = codigo, modelo
        self.poner_tipo(tipo, self.apartado)
        cambia = [self._opciones(escena, t) != self._opciones(self.escena, t) for t in ("cuerpo", "material", "seccion")]
        self.escena = escena
        if self.comando and any(cambia):
            textos = [self._texto(e) for e in self.entradas]
            self.elegir(self.comando)
            for c, e, t in zip(self.comando.campos, self.entradas, textos):
                if isinstance(e, QLineEdit):
                    e.setText(t)
                elif isinstance(e, _Cuerpos):
                    for x in e.casillas:
                        x.setChecked(x.text() in t.split(", "))
                elif t:
                    e.setCurrentText(t)

    @staticmethod
    def _opciones(escena, tipo):
        if tipo in ("cuerpo", "cuerpos"):
            return [c["variable"] for c in escena.get("cuerpos", ()) if c["variable"]]
        clave = {"material": "materiales", "seccion": "secciones"}[tipo]
        return [f'"{n}"' for n in escena.get(clave, ())]

    @staticmethod
    def _texto(e):
        return e.currentText() if isinstance(e, QComboBox) else e.text()

    def elegir(self, comando):
        self.comando, self.entradas = comando, []
        nuevo = QWidget()
        f = QFormLayout(nuevo)
        f.setContentsMargins(0, 0, 0, 0)
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        pide = ""
        for c in comando.campos if comando else ():
            fila = e = QLineEdit(c.defecto)
            if c.tipo in ("opcion", "cuerpo", "material", "seccion"):
                fila = e = QComboBox()
                e.addItems([""] * (c.opcional and not c.opciones))
                e.addItems(c.opciones or self._opciones(self.escena, c.tipo))
                e.setEditable(True)
                if c.defecto:
                    e.setCurrentText(c.defecto)
            elif c.tipo == "cuerpos":
                fila = e = _Cuerpos(self._opciones(self.escena, "cuerpo"))
            elif c.tipo in SELECCION:
                pide = c.tipo
                e.setPlaceholderText("Haz clic en la vista 3D")
            elif c.tipo == "archivo":
                fila = QWidget()
                h = QHBoxLayout(fila)
                h.setContentsMargins(0, 0, 0, 0)
                b = QPushButton("Buscar")
                b.clicked.connect(lambda _=False, e=e: self._buscar(e))
                h.addWidget(e, 1)
                h.addWidget(b)
            elif c.opcional:
                e.setPlaceholderText("Opcional")
            if isinstance(e, QLineEdit):
                e.returnPressed.connect(self._agregar)
            f.addRow(c.etiqueta, fila)
            self.entradas.append(e)
        self.caja.replaceWidget(self.campos, nuevo)
        self.campos.hide()
        self.campos.deleteLater()
        self.campos = nuevo
        self.titulo.setText(comando.titulo if comando else "Elige un comando")
        self.nota.setText(comando.nota if comando else "Cada comando escribe una línea en el script.")
        self.error.hide()
        self.boton.setVisible(bool(comando))
        self.boton.setText("Agregar y calcular" if comando and comando.grupo == "Resolver" else "Agregar al modelo")
        if not pide and any(c.tipo in ("cuerpo", "cuerpos") for c in (comando.campos if comando else ())):
            pide = "cuerpos"
        self.pide_seleccion.emit(pide)

    def _buscar(self, entrada):
        a, _ = QFileDialog.getOpenFileName(self, "Importar", "", "CAD (*.step *.stp *.iges *.igs *.brep)")
        if a:
            entrada.setText(a)

    def poner_seleccion(self, texto):
        """Escribe la selección de la vista en el campo que la espera."""
        for c, e in zip(self.comando.campos if self.comando else (), self.entradas):
            if c.tipo in SELECCION:
                e.setText(texto)
                self._de_la_vista = texto

    def poner_cuerpos(self, variables):
        """Escribe los cuerpos elegidos: el primero en el campo de un solo cuerpo, los demás en la lista."""
        campos = self.comando.campos if self.comando else ()
        if not any(c.tipo in ("cuerpo", "cuerpos") for c in campos):
            tipo = next((c.tipo for c in campos if c.tipo in SELECCION), "")
            metodo = "caras" if tipo == "zona" else tipo
            self.poner_seleccion(" + ".join(f"{self.modelo}.{metodo}({v})" for v in variables))
            return
        for c, e in zip(campos, self.entradas):
            if c.tipo == "cuerpo" and variables and not c.opcional:
                e.setCurrentText(variables[0])
                variables = variables[1:]
            elif c.tipo == "cuerpos":
                for x in e.casillas:
                    x.setChecked(x.text() in variables)

    def olvidar_seleccion(self):
        """Quita una selección hecha en una vista anterior, donde podía ser otra cara."""
        if self._de_la_vista:
            for c, e in zip(self.comando.campos if self.comando else (), self.entradas):
                if c.tipo in SELECCION and e.text() == self._de_la_vista:
                    e.setText("")
        self._de_la_vista = ""

    def _agregar(self):
        k = self.comando
        try:
            variable = nombre_libre(self.codigo, k.base) if k.base else ""
            orden = catalogo.escribir(k, [self._texto(e) for e in self.entradas], self.modelo, variable)
        except ErrorModelo as e:
            self.error.setText(str(e))
            self.error.show()
            return
        self.error.hide()
        self.agregar.emit(orden, k.lugar)
        self.poner_seleccion("")
