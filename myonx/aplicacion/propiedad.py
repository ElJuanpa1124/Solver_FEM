"""Ventana para definir una propiedad de un material: un valor, una tabla o un archivo de puntos."""

from __future__ import annotations

import ast
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..archivos import PROPIEDADES, Curva, leer_propiedad, plantilla
from ..errores import ModelError
from ..propiedades import MaterialSolido, tabla
from . import catalogo
from .curva import Grafica
from .guion import cuantos

CONSTANTE, TABLA, ARCHIVO = "Constant", "Table", "From file"
EJEMPLOS = {
    "E": "200e9 (Pa)", "nu": "0.3", "density": "7850 (kg/m3)", "conductivity": "50 (W/m K)",
    "specific_heat": "460 (J/kg K)", "expansion": "12e-6 (1/K)",
}  # fmt: skip
NOTAS = {
    CONSTANTE: "One value for every temperature. A variable or a formula of the script is also valid.",
    TABLA: "Type temperature and value, in increasing order of temperature. Values between points are interpolated linearly.",
    ARCHIVO: "Text file with a header and one temperature-value point per line. Template saves an example.",
}


def boton(texto, ayuda, f):
    b = QPushButton(texto)
    b.setToolTip(ayuda)
    b.setAutoDefault(False)
    b.clicked.connect(lambda *_: f())
    return b


def interpretar(texto):
    """(modo, contenido) de una propiedad como está en el script: la ruta, los pares de la tabla o el texto."""
    try:
        nodo = ast.parse(texto.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return CONSTANTE, texto
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, str):
        return ARCHIVO, nodo.value
    if isinstance(nodo, (ast.List, ast.Tuple)) and nodo.elts:
        if all(isinstance(p, (ast.List, ast.Tuple)) and len(p.elts) == 2 for p in nodo.elts):
            return TABLA, [tuple(ast.get_source_segment(texto.strip(), x) for x in p.elts) for p in nodo.elts]
    return CONSTANTE, texto


def leer_curva(texto, clave, carpeta):
    """La curva de una propiedad como está en el script; None si es un valor o depende de variables."""
    try:
        return _curva(texto, clave, carpeta)
    except ModelError:
        raise
    except (ValueError, TypeError, ArithmeticError, MemoryError, RecursionError) as e:
        raise ModelError(f"{PROPIEDADES[clave][1]}: cannot use this definition ({e})") from None


def _curva(texto, clave, carpeta):
    modo, dato = interpretar(texto)
    if modo == ARCHIVO:
        curva = leer_propiedad(Path(carpeta) / Path(dato).expanduser(), clave)
    else:
        try:
            v = ast.literal_eval(texto.strip())
        except (ValueError, SyntaxError):
            return None
        t = tabla(PROPIEDADES[clave][1], v)
        curva = Curva(clave, ("", ""), t.x, t.y)
    MaterialSolido(**{clave: list(zip(curva.T, curva.y))})  # los mismos límites que al resolver
    return None if modo == CONSTANTE else curva


class VentanaPropiedad(QDialog):
    """Al aceptar, `texto` es lo que se escribe en el script; vacío quita la propiedad."""

    def __init__(self, padre, clave, texto, material, carpeta, relativa):
        super().__init__(padre)
        self.clave, self.carpeta, self.relativa, self.texto = clave, carpeta, relativa, texto
        self.titulo = PROPIEDADES[clave][1]
        self.setWindowTitle(f"{self.titulo} - {material}" if material else self.titulo)
        self.modo = QComboBox()
        self.modo.addItems([CONSTANTE, TABLA, ARCHIVO])
        self.modo.setToolTip("How the property is given: one value, a table typed here, or a text file")
        self.valor = QLineEdit()
        self.valor.setPlaceholderText(f"For example, {EJEMPLOS[clave]}")
        self.valor.setToolTip("Value of the property, in the units of the model")
        self.ruta = QLineEdit()
        self.ruta.setPlaceholderText("File with temperature, value")
        self.ruta.setToolTip("Path of the file. It is relative to the script when the file is in its folder")
        self.buscar = boton("Browse...", "Choose the text file with the points of this property", self._buscar)
        self.muestra = boton(
            "Template...", f"Save an example file with the header {PROPIEDADES[clave][0]}, ready to edit", self._plantilla
        )
        self.archivo = QWidget()
        h = QHBoxLayout(self.archivo)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.ruta, 1)
        h.addWidget(self.buscar)
        h.addWidget(self.muestra)
        f = self.campos = QFormLayout()
        f.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        f.addRow("Definition", self.modo)
        f.addRow("Value", self.valor)
        f.addRow("File", self.archivo)
        self.nota, self.error = QLabel(), QLabel()
        for x in (self.nota, self.error):
            x.setWordWrap(True)
        self.error.setStyleSheet("color: #d64545;")
        self.puntos = QTableWidget(0, 2)
        self.puntos.verticalHeader().hide()
        self.puntos.setFixedWidth(270)
        self.puntos.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.puntos.cellChanged.connect(self._cambio_tabla)
        self.vista = QWidget()  # la tabla y su curva
        self._fila = QHBoxLayout(self.vista)
        self._fila.setContentsMargins(0, 0, 0, 0)
        self._fila.addWidget(self.puntos)
        self.grafica = QLabel("The curve appears here")
        self.grafica.setAlignment(Qt.AlignCenter)
        self.grafica.setMinimumSize(420, 300)
        self._fila.addWidget(self.grafica, 1)
        self.botones = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.quitar = boton("Remove", "Leave this property undefined", self._quitar)
        self.botones.addButton(self.quitar, QDialogButtonBox.ResetRole)
        self.botones.button(QDialogButtonBox.Ok).setToolTip("Check the property and mark it as ready")
        self.botones.button(QDialogButtonBox.Cancel).setToolTip("Close without changes")
        self.botones.accepted.connect(self.aceptar)
        self.botones.rejected.connect(self.reject)
        c = QVBoxLayout(self)
        c.addLayout(f)
        c.addWidget(self.nota)
        c.addWidget(self.vista, 1)
        c.addWidget(self.error)
        c.addStretch()
        c.addWidget(self.botones)
        self._pares = []  # lo escrito en la tabla, aunque se mire otro modo
        modo, dato = interpretar(texto)
        if modo == TABLA:
            self._pares = dato
        else:
            (self.ruta if modo == ARCHIVO else self.valor).setText(dato)
        self.quitar.setEnabled(bool(texto))
        self.modo.setCurrentText(modo)
        self.modo.currentTextChanged.connect(self._cambio_modo)
        self.ruta.editingFinished.connect(self._leer_archivo)
        self._cambio_modo(modo)

    # ---- lo que se ve ---------------------------------------------------------------------
    def _cambio_modo(self, modo):
        self.campos.setRowVisible(self.valor, modo == CONSTANTE)
        self.campos.setRowVisible(self.archivo, modo == ARCHIVO)
        self.vista.setVisible(modo != CONSTANTE)
        extra = " If it is not defined, 0.3 is used." if self.clave == "nu" else ""
        self.nota.setText(NOTAS[modo] + extra)
        self._avisar("")
        if modo == TABLA:
            self._poner_puntos(self._pares, True)
            self._cambio_tabla()
        elif modo == ARCHIVO:
            self._leer_archivo()
        else:
            self.valor.setFocus()
        self.layout().activate()
        self.setMinimumWidth(480)
        self.adjustSize()

    def _avisar(self, texto):
        self.error.setText(texto)
        self.error.setVisible(bool(texto))

    def _poner_puntos(self, pares, editable, unidades=("", "")):
        t = self.puntos
        t.blockSignals(True)
        t.setEditTriggers(QAbstractItemView.AllEditTriggers if editable else QAbstractItemView.NoEditTriggers)
        t.setHorizontalHeaderLabels([f"{n} [{u}]" if u else n for n, u in zip(("Temperature", "Value"), unidades)])
        t.setRowCount(len(pares) + editable)
        for i in range(t.rowCount()):
            for j in range(2):
                t.setItem(i, j, QTableWidgetItem(pares[i][j] if i < len(pares) else ""))
        t.blockSignals(False)

    def _dibujar(self, curva):
        if curva is None:
            nueva = QLabel("The curve appears here")
            nueva.setAlignment(Qt.AlignCenter)
            nueva.setMinimumSize(420, 300)
        else:
            nueva = Grafica(curva)
        self._fila.replaceWidget(self.grafica, nueva)
        self.grafica.hide()
        self.grafica.deleteLater()
        self.grafica = nueva

    def _cambio_tabla(self, *_):
        t = self.puntos
        celdas = [tuple((t.item(i, j).text() if t.item(i, j) else "").strip() for j in range(2)) for i in range(t.rowCount())]
        self._pares = [p for p in celdas if any(p)]
        if celdas and any(celdas[-1]):  # siempre queda un renglón libre
            t.blockSignals(True)
            t.setRowCount(t.rowCount() + 1)
            t.blockSignals(False)
        completa = len(self._pares) > 1 and all(all(p) for p in self._pares)
        try:
            self._revisar_celdas()
            self._dibujar(leer_curva(self._escrito(), self.clave, self.carpeta()) if completa else None)
            self._avisar("")
        except ModelError as e:
            self._dibujar(None)
            self._avisar(str(e))

    def _revisar_celdas(self):
        """Una coma decimal, por ejemplo, haría de un valor dos."""
        for x in (x for p in self._pares for x in p if x):
            if cuantos(x) != 1:
                raise ModelError(f"cannot interpret {x!r}; use a point for decimals")

    def _leer_archivo(self):
        """Muestra los puntos y la curva del archivo, o por qué no se puede leer."""
        if self.modo.currentText() != ARCHIVO:
            return
        curva, aviso = None, ""
        if self.ruta.text().strip():
            try:
                curva = leer_curva(self._escrito(), self.clave, self.carpeta())
            except ModelError as e:
                aviso = str(e)
        pares = [(f"{a:g}", f"{b:.8g}") for a, b in zip(curva.T, curva.y)] if curva else []
        self._poner_puntos(pares, False, curva.unidades if curva else ("", ""))
        self._dibujar(curva)
        self._avisar(aviso)

    def _buscar(self):
        a, _ = QFileDialog.getOpenFileName(
            self, self.titulo, str(self.carpeta()), "Property files (*.csv *.txt *.dat);;All files (*)"
        )
        if a:
            self.ruta.setText(self.relativa(a))
            self._leer_archivo()

    def _plantilla(self):
        a, _ = QFileDialog.getSaveFileName(
            self, "Save template", str(Path(self.carpeta()) / f"{PROPIEDADES[self.clave][0].lower()}.csv"),
            "Property files (*.csv *.txt)",
        )  # fmt: skip
        if a:
            try:
                Path(a).write_text(plantilla(self.clave), encoding="utf-8")
            except OSError as e:
                self._avisar(f"Could not save: {e.strerror or e}")
                return
            self.ruta.setText(self.relativa(a))
            self._leer_archivo()

    # ---- resultado ------------------------------------------------------------------------
    def _escrito(self):
        modo = self.modo.currentText()
        if modo == ARCHIVO:
            v = self.ruta.text().strip()
            return catalogo.entre_comillas(v) if v else ""
        if modo == TABLA:
            return f"[{', '.join(f'({a}, {b})' for a, b in self._pares)}]" if self._pares else ""
        return self.valor.text().strip()

    def aceptar(self):
        """Cierra solo si la propiedad se puede usar."""
        texto = self._escrito()
        try:
            if not texto:
                raise ModelError("Enter the property, or press Remove to leave it undefined")
            if self.modo.currentText() == TABLA and not all(all(p) for p in self._pares):
                raise ModelError("Every row needs a temperature and a value")
            if self.modo.currentText() == TABLA:
                self._revisar_celdas()
            if cuantos(texto) != 1:
                raise ModelError(f"cannot interpret {texto!r}")
            leer_curva(texto, self.clave, self.carpeta())
        except ModelError as e:
            self._avisar(str(e))
            return
        self.texto = texto
        self.accept()

    def _quitar(self):
        self.texto = ""
        self.accept()
