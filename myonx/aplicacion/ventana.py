"""Ventana principal: comandos, vista 3D, script y mensajes."""

from __future__ import annotations

import codecs
import math
import os
import pickle
import re
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QElapsedTimer, QEventLoop, QProcess, QProcessEnvironment, QSettings, QStandardPaths, Qt, QTime, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QOffscreenSurface,
    QOpenGLContext,
    QPixmap,
    QSurfaceFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProxyStyle,
    QPushButton,
    QSlider,
    QSplashScreen,
    QStackedWidget,
    QStyle,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..errores import ModelError
from ..salida import carpeta_de
from . import catalogo, guion
from .editor import Editor
from .formulario import Comandos
from .revisor import EN_CUERPO, PanelRevision, ordenes
from .vista import DIMENSION, NOMBRES, NOMBRES_BARRAS, Vista, sin_malla

TITULO = "Myon-X"
APARTADOS = {"geometria": "Geometry", "thermal": "Thermal", "structural": "Structural"}
ORDEN = {
    ("geometria", ""): "Geometry", ("mesh", ""): "Mesh", ("solve", ""): "Solve all",
    ("solidos", "thermal"): "Thermal mesh by solid", ("solidos", "structural"): "Structural mesh by solid",
    ("mesh", "thermal"): "Thermal mesh", ("mesh", "structural"): "Structural mesh",
    ("solve", "thermal"): "Thermal analysis", ("solve", "structural"): "Structural analysis",
    ("temperaturas", "structural"): "Temperature mapping to the structural mesh",
}  # fmt: skip
# Color de cada renglón de Mensajes según lo que dice.
COLORES = (
    (re.compile(r"✗|^\s*(Error|Traceback)|Error\s*:"), "#b3261e"),
    (re.compile(r"✓"), "#1c7a3d"),
    (re.compile(r"^━"), "#1f5fa8"),
    (re.compile(r"^◆"), "#a05a00"),
    (re.compile(r"^Info\s*:"), "#7a8490"),
)
AYUDA_APARTADOS = {
    "geometria": "Create and modify the bodies and define their materials, shared by both analyses",
    "thermal": "Thermal analysis: its mesh, thermal loads and temperatures",
    "structural": "Structural analysis: its mesh, supports, loads, mapped temperatures and stresses",
}
DE_MALLA = ("Mesh", "Mesh method")  # grupos de comandos que cambian cómo se malla
MATERIALES = "Materials"
UNO = {3: "Body", 2: "Face", 1: "Edge", 0: "Point"}


def _programa():
    """Con qué se ejecuta el trabajador: el ejecutable de consola o este mismo Python."""
    if getattr(sys, "frozen", False):
        nombre = "myonx.exe" if os.name == "nt" else "myonx"
        return str(Path(sys.executable).with_name(nombre)), []
    # Sin la carpeta de trabajo en sys.path: un random.py del usuario impediría arrancar.
    raiz = str(Path(__file__).parents[2])
    orden = f"import sys; sys.path[0] = {raiz!r}; from myonx.__main__ import main; sys.exit(main(sys.argv[1:]))"
    return sys.executable, ["-c", orden]


def _leer(ruta):
    """(texto con saltos \\n, salto de línea del archivo)."""
    texto = Path(ruta).read_bytes().decode("utf-8-sig")
    salto = "\r\n" if "\r\n" in texto else "\n"
    return texto.replace("\r\n", "\n"), salto


def _escribir_archivo(ruta, texto):
    """Escribe aparte y reemplaza al final: un fallo a medias no daña el archivo que había."""
    ruta = Path(ruta).resolve()
    aparte = ruta.with_name(ruta.name + ".nuevo")
    try:
        aparte.write_bytes(texto.encode("utf-8"))
        os.replace(aparte, ruta)
    finally:
        aparte.unlink(missing_ok=True)


def _recursos():
    return Path(getattr(sys, "_MEIPASS", Path(__file__).parents[2]))


def ejemplos():
    return sorted((_recursos() / "ejemplos").glob("*.py"))


def _primer_renglon(ruta):
    """La descripción de un ejemplo: el primer renglón de su texto inicial."""
    return ruta.read_text(encoding="utf-8").lstrip("\"'").split("\n")[0].strip("\"' ")


class Estilo(QProxyStyle):
    """El estilo del sistema, con las descripciones a medio segundo de dejar el cursor quieto."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint == QStyle.SH_ToolTip_WakeUpDelay:
            return 500
        return super().styleHint(hint, option, widget, returnData)


def _nombre(cuerpo):
    return cuerpo["variable"] or cuerpo["name"]


class Ventana(QMainWindow):
    def __init__(self):
        super().__init__()
        self.archivo = None  # ruta del script guardado
        self.escena = {"modelos": [], "resultados": []}
        self.apartado = "geometria"
        self._vaciar()
        self._encuadrar = True
        self._temporal = tempfile.TemporaryDirectory(prefix="myonx-", ignore_cleanup_errors=True)
        self._proceso, self._modo, self._pendiente = None, None, None
        self._avisados = []  # la selección que ya se contó en Mensajes
        self.fallos = 0
        self._clase_vista = None  # clase del último resultado que se vio
        self._cual = 0  # modelo que se ve, si el script crea varios
        self._codigo_escena = None  # script con que se calculó la escena
        self._en_disco, self._salto = None, "\n"

        self.editor = Editor()
        self.vista = Vista(self)
        self.comandos = Comandos()
        self.panel_revision = PanelRevision()
        self.pila = QStackedWidget()  # los comandos o, durante una revisión, lo que encontró
        self.pila.addWidget(self.comandos)
        self.pila.addWidget(self.panel_revision)
        self.revision = None  # (comando, lo encontrado) mientras se elige qué corregir
        self._ver_modelo = None  # variable del modelo que se muestra al terminar la corrida, si no es el mismo
        self.mensajes = QPlainTextEdit(readOnly=True, maximumBlockCount=20000)
        self.mensajes.setFont(self.editor.font())
        self._armar_parametros()
        self._armar_modelo()
        self._armar_vista()
        self._armar_paneles()
        self._armar_acciones()

        self.comandos.agregar.connect(self._agregar)
        self.comandos.buscar.connect(self._buscar)
        self.comandos.otro_lado.connect(self._otro_lado)
        self.panel_revision.cambio.connect(self._pintar_revision)
        self.panel_revision.confirmar.connect(self._confirmar_revision)
        self.panel_revision.cancelar.connect(self.terminar_revision)
        self.vista.toco_hallazgo.connect(self.panel_revision.alternar)
        self.comandos.carpeta, self.comandos.relativa = self._carpeta, self._relativa
        self.comandos.pide_seleccion.connect(self._pide_seleccion)
        self.vista.elegido.connect(self._selecciono)
        self.vista.sonda.connect(self.estado.setText)
        self.vista.pide_menu.connect(self._menu_de_la_vista)
        self.editor.textChanged.connect(self._cambio_texto)
        self.editor.modificationChanged.connect(self._titulo)
        self._ventana_guia = None
        self.nuevo("solido")
        pantalla = QApplication.primaryScreen().availableSize()
        self.resize(min(1500, pantalla.width()), min(900, pantalla.height() - 30))

    # ---- armado de la ventana --------------------------------------------------------
    def _armar_parametros(self):
        t = self.tabla = QTableWidget(0, 2)
        t.setHorizontalHeaderLabels(["Parameter", "Value"])
        t.horizontalHeader().setStretchLastSection(True)
        t.verticalHeader().hide()
        t.cellChanged.connect(self._cambio_parametro)
        self._parametros = []

    def _armar_modelo(self):
        self.arbol = QTreeWidget()
        self.arbol.setHeaderHidden(True)
        self.arbol.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.arbol.itemSelectionChanged.connect(self._eligio_en_arbol)
        self.arbol.setToolTip(
            "Click a body to highlight it; use Ctrl or Shift to select several. Right-click to mesh only "
            "those bodies"
        )
        self.arbol.setContextMenuPolicy(Qt.CustomContextMenu)
        self.arbol.customContextMenuRequested.connect(self._menu_del_arbol)
        self.filtro = QLineEdit(clearButtonEnabled=True)
        self.filtro.setPlaceholderText("Filter bodies by name or material")
        self.filtro.textChanged.connect(self._filtrar)
        self.filtro.returnPressed.connect(self._elegir_filtrados)
        self.todos = QPushButton("Select all")
        self.todos.setToolTip("Select every listed body that passes the filter")
        self.todos.clicked.connect(self._elegir_filtrados)
        self.panel_modelo = QWidget()
        c = QVBoxLayout(self.panel_modelo)
        c.setContentsMargins(4, 4, 4, 4)
        fila = QHBoxLayout()
        fila.addWidget(self.filtro, 1)
        fila.addWidget(self.todos)
        c.addLayout(fila)
        c.addWidget(self.arbol, 1)

    def _armar_vista(self):
        self.aviso = QLabel("The script changed: run it again")
        self.aviso.setStyleSheet("color: #b3541e; font-weight: bold;")
        self.que = QComboBox()
        self.que.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.campo = QComboBox()
        self.campo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.que.setToolTip("Geometry, mesh or result shown in the 3D view")
        self.campo.setToolTip("Quantity shown with the color scale")
        self.deformar = QCheckBox("Deformed shape")
        self.deformar.setToolTip("Draw the model displaced according to the solution")
        self.deformar.setChecked(True)
        self.escala = QLineEdit()
        self.escala.setMaximumWidth(80)
        self.escala.setPlaceholderText("auto")
        self.escala.setToolTip("Displacement magnification factor. Leave it empty for an automatic value")
        self.real = QCheckBox("Real sections")
        self.real.setToolTip("Draw each beam with the shape of its section instead of a line")
        self.bordes = QCheckBox("Mesh")
        self.bordes.setToolTip("Draw the element edges over the result")
        self.corte = QComboBox()
        self.corte.setToolTip("Cut the model with a plane normal to an axis to see the interior")
        self.corte.addItems(["No section", "Section x", "Section y", "Section z"])
        self.posicion = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=50, maximumWidth=140)
        self.instante = QSlider(Qt.Horizontal, minimum=0, maximumWidth=200)
        self.posicion.setToolTip("Position of the section plane")
        self.instante.setToolTip("Time point of the transient result")
        self.tiempo = QLabel()
        self.rango_fijo = QCheckBox("Fixed color range over time")
        self.rango_fijo.setToolTip("Use the same color range at every time point, to compare them")
        self.seleccionar = QComboBox()
        self.seleccionar.addItems(["Bodies", "Faces", "Edges", "Points"])
        self.seleccionar.setCurrentText("Faces")
        self.seleccionar.setToolTip("Type of entity picked by a click in the view")
        self.seleccionar.currentTextChanged.connect(self._modo_seleccion)
        self.limpiar = QPushButton("Clear selection")
        self.limpiar.setToolTip("Deselect everything in the 3D view")
        self.limpiar.clicked.connect(lambda: (self.vista.elegir([]), self._selecciono()))
        self._de_geometria = [QLabel("Select"), self.seleccionar, self.limpiar]
        self._de_resultado = [self.campo, self.bordes, self.corte, self.posicion]
        self._de_deformada = [self.deformar, self.escala]
        self._de_tiempo = [self.instante, self.tiempo, self.rango_fijo]
        self.barra = QWidget()
        filas = QVBoxLayout(self.barra)
        filas.setContentsMargins(6, 4, 6, 4)
        # Dos renglones que se pueden recortar, para que la ventana quepa en una pantalla pequeña.
        filas.setSizeConstraint(QVBoxLayout.SetNoConstraint)
        h, h2 = QHBoxLayout(), QHBoxLayout()
        filas.addLayout(h)
        filas.addLayout(h2)
        h.addWidget(self.aviso)
        h.addWidget(QLabel("Show"))
        for w in (self.que, *self._de_geometria, self.campo):
            h.addWidget(w)
        for w in (*self._de_resultado[1:], self.real, *self._de_deformada, *self._de_tiempo):
            h2.addWidget(w)
        h.addStretch(1)
        h2.addStretch(1)
        self.que.currentIndexChanged.connect(self._ver)
        self.campo.currentIndexChanged.connect(self._pintar)
        self.corte.currentIndexChanged.connect(self._pintar)
        for w in (self.deformar, self.bordes, self.rango_fijo, self.real):
            w.toggled.connect(self._pintar)
        self.escala.editingFinished.connect(self._pintar)
        # Al arrastrar, dibuja solo la última posición.
        self._espera = QTimer(self, singleShot=True, interval=30)
        self._espera.timeout.connect(self._pintar)
        self.posicion.valueChanged.connect(lambda: self._espera.start())
        self.instante.valueChanged.connect(lambda: self._espera.start())
        centro = QWidget()
        c = QVBoxLayout(centro)
        c.setContentsMargins(0, 0, 0, 0)
        c.setSpacing(0)
        c.addWidget(self.barra)
        c.addWidget(self.vista, 1)
        self.setCentralWidget(centro)

    def _armar_paneles(self):
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        lado = self.lado = QTabWidget()
        lado.addTab(self.pila, "Commands")
        lado.addTab(self.panel_modelo, "Model")
        lado.addTab(self.tabla, "Parameters")
        for i, ayuda in enumerate((
            "Commands of the current tab; each one writes a line in the script",
            "Bodies, materials, loads and mesh of the model",
            "Numeric variables at the top of the script: change a value to update the model",
        )):  # fmt: skip
            lado.setTabToolTip(i, ayuda)
        consola = QWidget()
        c = QHBoxLayout(consola)
        c.setContentsMargins(0, 0, 0, 0)
        c.addWidget(self.mensajes, 1)
        borrar = QPushButton("Clear", maximumWidth=70)
        borrar.setToolTip("Delete the previous messages")
        borrar.clicked.connect(self.mensajes.clear)
        c.addWidget(borrar, 0, Qt.AlignTop)
        for nombre, w, area, ancho in (
            ("Modeling", lado, Qt.LeftDockWidgetArea, 260),
            ("Script", self.editor, Qt.RightDockWidgetArea, 260),
            ("Messages", consola, Qt.BottomDockWidgetArea, 0),
        ):
            d = QDockWidget(nombre)
            d.setObjectName(nombre)
            d.setWidget(w)
            self.addDockWidget(area, d)
            w.setMinimumWidth(ancho)
        paneles = [self.findChild(QDockWidget, n) for n in ("Modeling", "Script")]
        QTimer.singleShot(0, lambda: self.resizeDocks(paneles, [310, min(430, self.width() // 3)], Qt.Horizontal))
        self.mensajes.setMinimumHeight(60)
        self.estado = QLabel()
        self.estado.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.statusBar().addWidget(self.estado, 1)

    def _armar_acciones(self):
        def accion(menu, texto, atajo, f, ayuda, barra=False):
            a = QAction(texto, self)
            if atajo:
                a.setShortcut(QKeySequence(atajo))
            a.setToolTip(ayuda + (f" ({atajo})" if atajo else ""))
            a.triggered.connect(lambda *_: f())
            menu.addAction(a)
            if barra:
                self.herramientas.addAction(a)
            return a

        def menu(titulo, dentro=None):
            m = dentro.addMenu(titulo) if dentro else self.menuBar().addMenu(titulo)
            m.setToolTipsVisible(True)
            return m

        self.herramientas = self.addToolBar("Main")
        self.herramientas.setObjectName("Main")
        self.herramientas.setMovable(False)
        m = menu("&File")
        accion(m, "New solid model", "Ctrl+N", lambda: self._si_guardado(lambda: self.nuevo("solido")),
               "Start an empty model of 3D solids")  # fmt: skip
        accion(m, "New frame model", None, lambda: self._si_guardado(lambda: self.nuevo("barras")),
               "Start an empty structure of beams and truss members")  # fmt: skip
        accion(m, "Open...", "Ctrl+O", lambda: self._si_guardado(self._abrir), "Open the script of a model", True)
        e = menu("Examples", m)
        for ruta in ejemplos():
            accion(e, ruta.stem.replace("_", " ").capitalize(), None,
                   lambda ruta=ruta: self._si_guardado(lambda: self.abrir(ruta, ejemplo=True)),
                   _primer_renglon(ruta))  # fmt: skip
        accion(m, "Save", "Ctrl+S", self.guardar, "Save the script of the model", True)
        accion(m, "Save as...", "Ctrl+Shift+S", lambda: self.guardar(True), "Save the script under another name")
        m.addSeparator()
        accion(m, "Save image...", None, self._imagen, "Save the 3D view as a PNG image")
        m.addSeparator()
        accion(m, "Exit", None, self.close, "Close the program")
        self.herramientas.addSeparator()
        m = menu("&Solve")
        accion(m, "Geometry", "F5", lambda: self.ejecutar("geometria"), "Run the script and redraw only the geometry", True)
        self.mallar = accion(m, "Mesh", "F6", lambda: self.ejecutar("mesh", self._que_analisis()), "Generate the mesh", True)
        self.resolver = accion(m, "Solve", "F7", lambda: self.ejecutar("solve", self._que_analisis()), "Solve", True)
        self.pasar = accion(m, "Map temperatures", "F8", self.pasar_temperaturas,
                            "Open the Temperature mapping section, which interpolates temperatures onto the structural mesh")  # fmt: skip
        accion(m, "Solve the whole script", "Shift+F7", lambda: self.ejecutar("solve"),
               "Run every analysis of the script, thermal and structural")  # fmt: skip
        self.detener = accion(m, "Stop", "Esc", self.parar, "Stop the calculation in progress", True)
        self.detener.setEnabled(False)
        m.addSeparator()
        accion(m, "Open results folder", None, self._abrir_resultados,
               "Open the folder with the console output and the result files of this script")  # fmt: skip
        self.herramientas.addSeparator()
        m = menu("&View")
        accion(m, "Fit view", "F", self._ver_todo, "Zoom to show the whole model", True).setShortcutContext(Qt.WidgetShortcut)
        for nombre, f, desde in (
            ("Isometric", "view_isometric", "the direction (1, 1, 1)"), ("Front (xz)", "view_xz", "the y axis"),
            ("Side (yz)", "view_yz", "the x axis"), ("Top (xy)", "view_xy", "the z axis"),
        ):  # fmt: skip
            accion(m, nombre, None, lambda f=f: (getattr(self.vista, f)(), self.vista.render()),
                   f"View the model from {desde}", nombre == "Isometric")  # fmt: skip
        m.addSeparator()
        for d in self.findChildren(QDockWidget):
            a = d.toggleViewAction()
            a.setToolTip(f"Show or hide the {d.windowTitle()} panel")
            m.addAction(a)
        accion(m, "Clear messages", None, self.mensajes.clear, "Delete the previous messages")
        self.addToolBarBreak()
        self.barra_apartados = self.addToolBar("Workspaces")
        self.barra_apartados.setObjectName("Workspaces")
        self.barra_apartados.setMovable(False)
        self.pestanas = QTabBar(expanding=False, drawBase=False, usesScrollButtons=False)
        self.pestanas.setStyleSheet(
            "QTabBar::tab { padding: 6px 22px; font-size: 11pt; font-weight: bold; }"
            "QTabBar::tab:selected { color: white; background: #2f6fb5; border-radius: 3px; }"
        )
        for k, nombre in APARTADOS.items():
            i = self.pestanas.addTab(nombre)
            self.pestanas.setTabData(i, k)
            self.pestanas.setTabToolTip(i, AYUDA_APARTADOS[k])
        self.pestanas.currentChanged.connect(lambda i: self.poner_apartado(self.pestanas.tabData(i)))
        self.barra_apartados.addWidget(self.pestanas)
        m = menu("&Help")
        accion(m, "User guide", "F1", self._guia, "Open the user guide")
        accion(m, "About", None, self._acerca, "Version and libraries of the program")

    def fallo(self, *e):
        """Un error del propio programa: se muestra sin cerrar la ventana."""
        self.fallos += 1
        self._escribir("Program failure:\n" + "".join(traceback.format_exception(*e)))
        self.estado.setText("The program had a failure; check the messages")

    # ---- archivo ------------------------------------------------------------------------
    def _titulo(self, *_):
        nombre = self.archivo.name if self.archivo else "unsaved"
        self.setWindowTitle(f"{'* ' if self.editor.document().isModified() else ''}{nombre} - {TITULO}")

    def _si_guardado(self, f):
        """Hace `f` si no hay cambios por guardar o la persona decide qué hacer con ellos."""
        if self.editor.document().isModified():
            b = QMessageBox.question(
                self, TITULO, "Save the changes to the model?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )  # fmt: skip
            if b == QMessageBox.Cancel or (b == QMessageBox.Save and not self.guardar()):
                return False
        f()
        return True

    def _cargar(self, codigo, archivo, salto="\n"):
        self.parar()
        self._en_disco, self._salto = codigo if archivo else None, salto
        self.archivo = archivo
        self.editor.setPlainText(codigo)
        self.editor.document().setModified(False)
        self._titulo()
        self.mensajes.clear()
        self._encuadrar = True
        self._vaciar()
        v = guion.variable_del_modelo(codigo)
        if v:
            self.comandos.actualizar({}, codigo, *v)
        self.poner_apartado("geometria")
        self.ejecutar("geometria")

    def nuevo(self, tipo):
        self._cargar(guion.SOLIDO if tipo == "solido" else guion.BARRAS, None)

    def _abrir(self):
        a, _ = QFileDialog.getOpenFileName(self, "Open", str(self._carpeta()), "Models (*.py)")
        if a:
            self.abrir(a)

    def abrir(self, ruta, ejemplo=False):
        ruta = Path(ruta)
        try:
            codigo, salto = _leer(ruta)
        except (OSError, UnicodeDecodeError) as e:
            QMessageBox.warning(self, TITULO, f"Could not open {ruta.name}: {e}")
            return
        if not ejemplo:
            QSettings().setValue("folder", str(ruta.parent))
        # Un ejemplo se abre como modelo nuevo, para no cambiar el original.
        self._cargar(codigo, None if ejemplo else ruta, salto)

    def _pedir_ruta(self, titulo, inicio, filtro, sufijo):
        """Pide dónde guardar. Pregunta antes de reemplazar también si se agrega la extensión."""
        a, _ = QFileDialog.getSaveFileName(self, titulo, inicio, filtro)
        if a and not a.lower().endswith(sufijo):
            a += sufijo
            if Path(a).exists() and not self._acepta(f"{Path(a).name} already exists. Replace it?"):
                return None
        return Path(a) if a else None

    def _acepta(self, pregunta):
        return QMessageBox.question(self, TITULO, pregunta) == QMessageBox.Yes

    def _carpeta(self):
        """Carpeta del modelo; si no se ha guardado, la última usada o Documentos."""
        if self.archivo:
            return self.archivo.parent
        ultima = QSettings().value("folder", "")
        documentos = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        return next((Path(c) for c in (ultima, documentos) if c and Path(c).is_dir()), Path.home())

    def _relativa(self, ruta):
        """Cómo se escribe un archivo en el script: respecto a su carpeta si está dentro de ella."""
        ruta = Path(ruta)
        if self.archivo and ruta.resolve().is_relative_to(self.archivo.resolve().parent):
            return ruta.resolve().relative_to(self.archivo.resolve().parent).as_posix()
        return ruta.as_posix()

    def guardar(self, otro=False):
        ruta, codigo, movidas = self.archivo, self.editor.codigo(), []
        if ruta is None or otro is True:
            inicio = str(ruta or self._carpeta() / "model.py")
            ruta = self._pedir_ruta("Save", inicio, "Models (*.py)", ".py")
            if not ruta:
                return False
            if self.archivo and self.archivo.parent.resolve() != ruta.parent.resolve():
                codigo, movidas = guion.mover_rutas(codigo, self.archivo.parent, ruta.parent)
        else:
            try:
                ajeno = ruta.exists() and _leer(ruta)[0] != self._en_disco
            except (OSError, UnicodeDecodeError):
                ajeno = True
            if ajeno and not self._acepta(f"Another program changed {ruta.name}. Replace it with what you see here?"):
                return False
        try:
            _escribir_archivo(ruta, codigo.replace("\n", self._salto))
        except OSError as e:
            QMessageBox.warning(self, TITULO, f"Could not save: {e}")
            return False
        self.archivo, self._en_disco = ruta, codigo
        QSettings().setValue("folder", str(ruta.parent))
        if movidas:
            self.editor.poner(codigo)
            self._renglon(f"◆ The script is now in another folder: it still reads {', '.join(movidas)}")
        self.editor.document().setModified(False)
        self._titulo()
        return True

    def _imagen(self):
        ruta = self._pedir_ruta("Save image", str(self._carpeta() / "view.png"), "Image (*.png)", ".png")
        if ruta:
            self.vista.screenshot(str(ruta), scale=2)

    def _guia(self):
        carpeta = _recursos() / "docs"
        if not (carpeta / "guia.md").is_file():
            self.estado.setText("The guide is in the docs folder of the repository")
            return
        g = self._ventana_guia = QTextBrowser()
        g.setWindowTitle("User guide")
        g.setSearchPaths([str(carpeta)])
        g.document().setMarkdown((carpeta / "guia.md").read_text(encoding="utf-8"))
        pantalla = self.screen().availableSize()
        g.resize(min(900, pantalla.width()), min(800, pantalla.height() - 40))
        g.moveCursor(QTextCursor.Start)
        g.show()

    def _acerca(self):
        QMessageBox.about(
            self, TITULO,
            f"{TITULO} {__version__}\nThermomechanical structural analysis by the finite element method.\n\nBuilt with Gmsh (GPL 2 or later), OpenCASCADE, VTK, PyVista and Qt.",
        )  # fmt: skip

    def closeEvent(self, e):
        if not self._si_guardado(lambda: None):
            e.ignore()
            return
        self.parar()
        self.vista.close()
        self._temporal.cleanup()
        if self._ventana_guia:
            self._ventana_guia.close()
        super().closeEvent(e)

    # ---- cambios al script -----------------------------------------------------------------
    def _cambio_texto(self):
        self.terminar_revision()
        codigo = self.editor.codigo()
        p = guion.parametros(codigo)
        self._parametros = p
        self.tabla.blockSignals(True)
        self.tabla.setRowCount(len(p))
        for i, x in enumerate(p):
            nombre = QTableWidgetItem(x.nombre)
            nombre.setFlags(Qt.ItemIsEnabled)
            self.tabla.setItem(i, 0, nombre)
            self.tabla.setItem(i, 1, QTableWidgetItem(x.texto))
        self.tabla.blockSignals(False)
        self._poner_comandos()
        self._revisar_vigencia()

    def _vigente(self):
        """Si la geometría que se ve es la del script."""
        return self._codigo_escena is None or self._codigo_escena == self.editor.codigo()

    def _firma(self, codigo, apartado):
        """De qué parte del script dependen la malla y los resultados de un análisis."""
        modelos = self.escena["modelos"]
        if apartado != "thermal" or len(modelos) != 1:
            return codigo  # con varios modelos, el apartado estructural de uno puede preparar el otro
        return guion.sin_estructural(codigo, modelos[0]["variable"])

    def _revisar_vigencia(self):
        dato = self.que.currentData()
        if dato and dato[0] != "geometria":
            vigente = self._ver_dato(dato)["firma"] == self._firma(self.editor.codigo(), dato[2])
        else:
            vigente = self._vigente()
        self.aviso.setVisible(not vigente and self._proceso is None)

    def _cambio_parametro(self, fila, columna):
        p, texto = self._parametros[fila], self.tabla.item(fila, 1).text().strip()
        if not guion.es_numero(texto):
            self.estado.setText(f"{p.nombre} must be a number")
            self._cambio_texto()
        elif texto != p.texto:
            self.editor.poner(guion.cambiar_parametro(self.editor.codigo(), p, texto))
            self.ejecutar("geometria")

    def _agregar(self, orden, lugar):
        k, ap = self.comandos.comando, ""
        if self.comandos.tipo == "solido":
            ap = "geometria" if k and "geometria" in k.apartados else self.apartado
        try:
            if lugar == "acoplar":
                codigo, linea = guion.poner_temperatura(self.editor.codigo(), orden, self.comandos.modelo)
            elif lugar == "material":
                nombre = self.comandos.entradas[0].currentText().strip()
                codigo, linea = guion.poner_material(self.editor.codigo(), orden, self.comandos.modelo, nombre)
            else:
                codigo, linea = guion.insertar(self.editor.codigo(), orden, lugar, self.comandos.modelo, ap)
        except ModelError as e:
            self.estado.setText(str(e))
            return
        self.editor.poner(codigo, linea)
        self.vista.elegir([])
        aparte = guion.mallas_aparte(codigo, self.comandos.modelo, ap) if k and k.grupo in DE_MALLA else []
        if aparte:
            self._renglon(
                f"◆ These solids keep their existing mesh: {', '.join(aparte)}. To apply the new setting to one "
                "of them, right-click it and choose Mesh only this solid"
            )
        if lugar == "final":
            self.ejecutar("solve", self._que_analisis())
        elif lugar == "acoplar":
            self.ejecutar("temperaturas", "structural")
        else:
            self.ejecutar("geometria")

    def _modelo(self):
        m = self.escena["modelos"]
        return m[min(self._cual, len(m) - 1)] if m else None

    def _poner_comandos(self):
        codigo, m = self.editor.codigo(), self._modelo()
        if m and m["variable"].isidentifier() and m["variable"] in codigo:
            variable, tipo = m["variable"], m["kind"]
        else:
            variable, tipo = guion.variable_del_modelo(codigo) or ("m", self.comandos.tipo)
        termicos = dict.fromkeys(n for n, _ in guion.resultados_termicos(codigo))
        # También los que el script guarda en una lista o recibe de una función, si ya se calcularon.
        termicos.update(dict.fromkeys(r["titulo"] for r in self.hecho["thermal"]["resultados"] if r["con_nombre"]))
        self.comandos.actualizar(m or {}, codigo, variable, tipo, termicos)
        self._poner_barras()

    # ---- ejecución --------------------------------------------------------------------------
    def ejecutar(self, modo, apartado="", buscar=None):
        """Corre el script. Sin apartado, llega hasta el final; con él, calcula solo ese análisis.

        buscar: (comando, texto, argumentos) de una búsqueda en la geometría que se hace al terminar.
        """
        self.terminar_revision()
        if self._proceso is not None:
            # Termina el cálculo anterior y empieza este al recibir su aviso.
            self._pendiente = modo, apartado, buscar
            self._proceso.kill()
            return
        carpeta = Path(self._temporal.name)
        copia, salida = carpeta / "modelo.py", carpeta / "escena"
        copia.write_text(self.editor.codigo(), encoding="utf-8")
        salida.unlink(missing_ok=True)
        original = self.archivo or copia
        self._codigo_corrida = self.editor.codigo()
        programa, argumentos = _programa()
        p = QProcess(self)
        entorno = QProcessEnvironment.systemEnvironment()
        entorno.insert("PYTHONIOENCODING", "utf-8")
        p.setProcessEnvironment(entorno)
        p.setWorkingDirectory(str(self._carpeta()))
        p.setProcessChannelMode(QProcess.MergedChannels)
        letras = codecs.getincrementaldecoder("utf-8")("replace")  # una letra puede llegar partida en dos envíos

        def leer(fin=False):
            texto = letras.decode(bytes(p.readAll()), fin)
            self._texto_corrida += texto
            self._escribir(texto)

        p.readyRead.connect(leer)
        p.leer = leer
        p.finished.connect(lambda codigo, estado: self._termino(p, salida))
        p.errorOccurred.connect(lambda e: self._no_arranco(p, e))
        self._proceso, self._modo, self._texto_corrida, self._buscando = p, (modo, apartado), "", buscar
        self._reloj = QElapsedTimer()
        self._reloj.start()
        self.editor.marcar_error(None)
        self._ocupado(True)
        self.estado.setText(f"{ORDEN[self._modo]}: running...")
        self._renglon(f"━━ {ORDEN[self._modo]} · {QTime.currentTime().toString('HH:mm:ss')} ━━")
        guardados = carpeta / "temperaturas"
        resultados = str(carpeta_de(self.archivo.resolve())) if self.archivo else ""
        p.start(
            programa,
            [
                *argumentos, "--trabajador", modo, str(copia), str(salida), str(original), apartado, str(guardados),
                resultados, buscar[1] if buscar else "",
            ],
        )
        p.closeWriteChannel()  # un input() del script falla en lugar de esperar para siempre

    def _ocupado(self, si):
        self.detener.setEnabled(si)
        self._revisar_vigencia()

    def parar(self):
        self._pendiente = None
        if self._proceso is not None:
            self._proceso.setProperty("parado", True)
            self._proceso.kill()

    def _no_arranco(self, p, error):
        if error == QProcess.FailedToStart and p is self._proceso:
            self._proceso = None
            self._ocupado(False)
            self.estado.setText("The calculation could not be started")
            self._renglon(f"✗ The calculation could not be started: {p.errorString()}")

    def _escribir(self, texto):
        """Agrega texto a Mensajes, con el color de cada renglón. Sigue al final si ya se veía el final."""
        barra = self.mensajes.verticalScrollBar()
        abajo = barra.value() >= barra.maximum() - 2
        c = QTextCursor(self.mensajes.document())
        c.movePosition(c.MoveOperation.End)
        c.beginEditBlock()
        for parte in re.findall(r"[^\n]*\n|[^\n]+", texto.replace("\r\n", "\n").replace("\r", "\n")):
            f = QTextCharFormat()
            color = next((x for patron, x in COLORES if patron.search(parte)), None)
            if color:
                f.setForeground(QColor(color))
            c.insertText(parte, f)
        c.endEditBlock()
        if abajo:
            barra.setValue(barra.maximum())

    def _renglon(self, texto):
        """Agrega un renglón completo, aunque el anterior se haya quedado a medias."""
        ultimo = self.mensajes.document().lastBlock().text()
        self._escribir(("\n" if ultimo else "") + texto + "\n")

    def _termino(self, p, salida):
        p.leer(True)
        (modo, apartado), self._proceso = self._modo, None
        self._ocupado(False)
        p.deleteLater()
        if self._pendiente:
            pendiente, self._pendiente = self._pendiente, None
            self._renglon("– Interrupted to start again")
            self.ejecutar(*pendiente)
            return
        try:
            with open(salida, "rb") as f:
                escena = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            parado = p.property("parado")
            self._renglon("✗ Stopped" if parado else "✗ The calculation closed because of a failure")
            self.estado.setText("Stopped" if parado else "The calculation closed because of a failure; check the messages")
            return
        self._recibir(escena, modo, apartado)

    def _recibir(self, escena, modo, apartado):
        error, orden = escena["error"], ORDEN[modo, apartado]
        for r in escena["resultados"]:
            if r["summary"] not in self._texto_corrida and modo != "geometria" and not r.get("interpolada"):
                self._renglon(f"{r['titulo']}\n{r['summary']}")
        tardo = f"{self._reloj.elapsed() / 1000:.1f} s"
        self._renglon(f"✗ {orden}: not completed ({tardo})" if error else f"✓ {orden}: done ({tardo})")
        if error:
            self.editor.marcar_error(error["linea"])
            self.estado.setText(error["texto"].split("\n")[0])
        elif modo == "solve" and not escena["resultados"]:
            self.estado.setText("The script has no analysis: add one from the Solve group")
        else:
            self.estado.setText(f"{orden}: done")
        if error and not escena["modelos"]:
            return  # se queda la vista anterior
        anterior = self._modelo()["variable"] if self._modelo() else None
        self.escena, self._codigo_escena = escena, self._codigo_corrida
        # Se sigue en el mismo modelo del script, o se pasa al que se acaba de crear.
        variable, self._ver_modelo = self._ver_modelo or anterior, None
        self._cual = next((k for k, m in enumerate(escena["modelos"]) if m["variable"] == variable), 0)
        self._olvidar_seleccion()
        nuevos = self._guardar_calculado(escena, modo, apartado)
        # Al calcular todo el script se pasa a la pestaña de lo último que salió.
        if not apartado and modo != "geometria" and nuevos and not error:
            self.poner_apartado(nuevos[-1])
        self._llenar_modelo()
        self._poner_comandos()
        self._llenar_que("geometria" if error else modo)
        if escena.get("revision") and self._buscando:
            self._abrir_revision(self._buscando[0], escena["revision"])

    # ---- revisión de una búsqueda ------------------------------------------------------------
    def _buscar(self, comando, orden, argumentos):
        self.vista.elegir([])
        self._renglon(f"◆ {comando.titulo}: {orden}")
        self.ejecutar("geometria", buscar=(comando, orden, argumentos))

    def _abrir_revision(self, comando, dato):
        """Muestra lo encontrado sobre los cuerpos transparentes, para elegir y confirmar."""
        dato["argumentos"] = self._buscando[2]
        if comando.accion == "imprint":
            dato["hallazgos"] = [h for h in dato["hallazgos"] if not h["igual"]]
        hallazgos = dato["hallazgos"]
        for h in hallazgos:
            if comando.accion in ("fill", "weld", *EN_CUERPO) and None in h["caras"]:
                h["problema"] = h["problema"] or "no filter distinguishes it from the rest of the body; select it in the script"
        if dato["error"]:
            self.comandos.avisar(dato["error"])
            self.estado.setText(dato["error"])
            return
        if not hallazgos:
            self.estado.setText(f"{comando.titulo}: nothing found")
            self._renglon(f"◆ {comando.titulo}: nothing found")
            return
        self._llenar_que("geometria", ["geometria", dato["modelo"], ""])
        self.revision = comando, dato
        self._mostrar(self._de_geometria, False)
        self.lado.setCurrentWidget(self.pila)
        self.pila.setCurrentWidget(self.panel_revision)
        self.panel_revision.abrir(comando.titulo, hallazgos, comando.confirma)
        for h in hallazgos:
            self._renglon(f"◆ {h['texto']}")
        self.estado.setText(f"{comando.titulo}: {len(hallazgos)} found. Select in the view or in the list")

    def _pintar_revision(self):
        if self.revision:
            self.vista.revisar(
                [[] if h["problema"] else h["ids"] for h in self.revision[1]["hallazgos"]], self.panel_revision.elegidos(),
                [() if h["problema"] else h.get("dibujo", ()) for h in self.revision[1]["hallazgos"]],
            )

    def _confirmar_revision(self):
        comando, dato = self.revision
        modelo = self._modelo()["variable"]
        codigo = self.editor.codigo()
        try:
            for orden in ordenes(
                comando.accion, dato, self.panel_revision.elegidos(), modelo, lambda x: guion.nombre_libre(self.editor.codigo(), x)
            ):
                codigo, linea = guion.insertar(codigo, orden, "model", modelo, "geometria")
        except ModelError as e:
            self.panel_revision.avisar(str(e))
            return
        self.terminar_revision()
        self.editor.poner(codigo, linea)
        if comando.accion == "to_beams":
            self._ver_modelo = orden.split(" = ")[0]  # al terminar se muestra la estructura que resulta
        self.ejecutar("geometria")

    def terminar_revision(self):
        """Vuelve a los comandos y a la vista normal, sin cambiar el modelo."""
        if self.revision:
            self.revision = None
            self.pila.setCurrentWidget(self.comandos)
            self._ver()

    def _vaciar(self):
        """Olvida las mallas y resultados de cada análisis."""
        self.hecho = {a: {"mallas": {}, "resultados": []} for a in ("thermal", "structural")}

    def _guardar_calculado(self, escena, modo, apartado):
        """Reparte entre los análisis lo que calculó esta corrida. Devuelve en cuáles hubo algo."""
        partes = {"thermal": [], "structural": []}
        for r in escena["resultados"]:
            partes["thermal" if r["clase"] == "thermal" and not r.get("interpolada") else "structural"].append(r)
        ultimo = "thermal" if partes["thermal"] and not partes["structural"] else "structural"
        nuevos = []
        for a, h in self.hecho.items():
            firma = self._firma(self._codigo_corrida, a)
            mallas = {}
            for k, m in enumerate(escena["modelos"]):
                for clave, malla in m.get("mallas", {}).items():
                    if (clave or apartado or ultimo) == a:
                        mallas[k] = {**malla, "firma": firma, "model": m}
            # Sin apartados en el script, la malla de un modelo puede ser ya la del otro análisis.
            for r in partes[a]:
                if r["clase"] != "barras" and r["model"] is not None:
                    mallas[r["model"]] = {**r["mesh"], "firma": firma, "model": escena["modelos"][r["model"]]}
            if mallas:
                h["mallas"] = mallas
            for r in partes[a]:
                r["firma"] = firma
            if modo == "temperaturas" and a == "structural":
                # Los esfuerzos calculados antes siguen a la vista, con su aviso si ya no valen.
                partes[a] = [r for r in h["resultados"] if not r.get("interpolada")] + partes[a]
            if partes[a]:
                h["resultados"] = partes[a]
            if mallas or partes[a]:
                nuevos.append(a)
        return nuevos

    def _que_analisis(self):
        """El análisis de la pestaña; vacío para todo el script (geometría o estructura de barras)."""
        return "" if self.comandos.tipo == "barras" or self.apartado == "geometria" else self.apartado

    def _propio(self):
        """El análisis cuyas mallas y resultados se ven; una estructura de barras solo tiene uno."""
        return "structural" if self.comandos.tipo == "barras" else self.apartado

    def _calculado(self):
        return self.hecho.get(self._propio(), {"mallas": {}, "resultados": []})

    def _ver_dato(self, dato):
        clase, i, analisis = dato
        return self.hecho[analisis]["mallas" if clase == "mesh" else "resultados"][i]

    def poner_apartado(self, apartado):
        """Cambia de pestaña: sus comandos, su malla y sus resultados."""
        i = list(APARTADOS).index(apartado)
        if self.pestanas.currentIndex() != i:
            self.pestanas.setCurrentIndex(i)  # vuelve a entrar aquí
            return
        cambia, self.apartado = self.apartado != apartado, apartado
        if cambia:
            self.terminar_revision()
        if cambia:
            self.comandos.poner_tipo(self.comandos.tipo, apartado)
            self._olvidar_seleccion()
            self._llenar_modelo()
            self._llenar_que("apartado")
        self._poner_barras()

    def _poner_barras(self):
        solido = self.comandos.tipo == "solido"
        self.barra_apartados.setVisible(solido)
        self.pasar.setEnabled(solido)
        analisis = solido and self.apartado != "geometria"
        self.mallar.setEnabled(analisis)
        nombre = APARTADOS[self.apartado].lower()
        self.mallar.setToolTip(
            f"Generate the {nombre} mesh (F6)" if analisis
            else "Each analysis has its own mesh: choose the Thermal or Structural tab" if solido
            else "A frame model needs no mesh"
        )  # fmt: skip
        self.resolver.setToolTip(f"Solve the {nombre} analysis (F7)" if analisis else "Solve the whole script (F7)")

    def pasar_temperaturas(self):
        """Abre la sección que interpola temperaturas, en la pestaña Estructural."""
        self.poner_apartado("structural")
        self.lado.setCurrentWidget(self.pila)
        actual = guion.temperatura_actual(self.editor.codigo(), self.comandos.modelo).get("source", "")
        propios = [k for k in catalogo.SOLIDO if k.grupo == catalogo.ACOPLAR]
        self.comandos.mostrar(propios[1 if actual[:1] in ("'", '"') else 0])

    def _abrir_resultados(self):
        carpeta = carpeta_de(self.archivo) if self.archivo else None
        if carpeta and carpeta.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(carpeta)))
        elif self.archivo:
            self.estado.setText("There are no result files yet: solve the model first")
        else:
            self.estado.setText("Save the script to get result files; they are written next to it when you solve")

    def _llenar_que(self, modo, elegir=None):
        """Pone en la lista lo que se puede ver en esta pestaña y muestra lo que corresponde al modo."""
        escena, hecho = self.escena, self._calculado()
        opciones, varios, propio = [], len(escena["modelos"]) > 1, self._propio()
        for k, m in enumerate(escena["modelos"]):
            de = f" of {m['variable'] or k + 1}" if varios else ""
            opciones.append((("Geometry" if m["kind"] == "solido" else "Structure") + de, "geometria", k, ""))
            if k in hecho["mallas"]:
                opciones.append((f"Mesh{de}", "mesh", k, propio))
        opciones += [(f"Result: {r['titulo']}", "resultado", i, propio) for i, r in enumerate(hecho["resultados"])]
        self.que.blockSignals(True)
        self.que.clear()
        for texto, *dato in opciones:
            self.que.addItem(texto, dato)
        malla = next((k for k, o in enumerate(opciones) if o[1] == "mesh"), 0)
        if modo == "geometria" and elegir is None:
            elegir = ["geometria", self._cual, ""]
        propias = [k for k, o in enumerate(opciones) if o[1] == "resultado" and hecho["resultados"][o[2]].get("model") == self._cual]
        ver = {"geometria": 0, "mesh": malla, "solidos": malla}.get(modo, propias[-1] if propias else len(opciones) - 1)
        if modo == "apartado":  # al cambiar de pestaña se sigue en el mismo modelo
            suyas = [k for k, o in enumerate(opciones) if (
                o[2] if o[1] != "resultado" else hecho["resultados"][o[2]].get("model")) in (self._cual, None)]  # fmt: skip
            ver = suyas[-1] if suyas else ver
        self.que.setCurrentIndex(next((k for k, o in enumerate(opciones) if list(o[1:]) == elegir), ver))
        self.que.blockSignals(False)
        self._ver()

    # ---- vista --------------------------------------------------------------------------------
    def _llenar_modelo(self):
        self.arbol.blockSignals(True)
        self.arbol.clear()
        self.arbol.blockSignals(False)
        m = self._modelo()
        if not m:
            return

        def rama(titulo, filas):
            r = QTreeWidgetItem([titulo])
            self.arbol.addTopLevelItem(r)
            for texto, dato in filas:
                i = QTreeWidgetItem([texto])
                i.setData(0, Qt.UserRole, dato)
                r.addChild(i)
            r.setExpanded(True)

        if m["kind"] == "solido":
            rama("Bodies", [
                (f"{self._nombre_cuerpo(k)}  (volume {c['volume']:.5g}{', ' * bool(c['material'])}{c['material']})",
                 [(3, k)])
                for k, c in enumerate(m["bodies"])
            ])  # fmt: skip
            if m["surfaces"]:
                filas = [(f"{s['name']}: {s['faces']} faces that do not form a solid", None) for s in m["surfaces"]]
                rama("Surfaces (join them with Repair > Stitch)", filas)
            rama(MATERIALES, [
                (n, [(3, k) for k, c in enumerate(m["bodies"]) if n in c["material"].split(", ")])
                for n in m["materials"]
            ])  # fmt: skip
            rama("Supports and loads", [
                (f"{k['titulo']}: {k['region']}", [(k["dim"], i) for i in k["ids"]]) for k in self._marcas(m)
            ])  # fmt: skip
            if m["uniones"]:
                rama("Joints", [(u["titulo"], u["ids"]) for u in m["uniones"]])
            malla = self._calculado()["mallas"].get(self._cual)
            if malla:
                q = malla["quality"]
                rama("Mesh", [
                    (f"{q['elements']} elements, {len(malla['points'])} nodes", None),
                    (f"Element quality: minimum {q['minimum']:.2f}, mean {q['mean']:.2f}", None),
                    *((f"Unmeshed: {_nombre(malla['model']['bodies'][k])}", None) for k in sin_malla(malla)),
                ])  # fmt: skip
        else:
            rama("Structure", [(f"{len(m['points'])} nodes", None), (f"{len(m['elements'])} elements", None)])
            rama(MATERIALES, [(n, None) for n in m["materials"]])
            rama("Sections", [(n, None) for n in m["sections"]])
        self._filtrar()

    def _marcas(self, m):
        """Las cargas que cuentan en la pestaña que se ve."""
        return [
            k for k in m["marcas"] if self.apartado == "geometria" or (k["clase"] == "termica") == (self.apartado == "thermal")
        ]

    def _nombre_cuerpo(self, k):
        return _nombre(self._modelo()["bodies"][k])

    def _rama_cuerpos(self):
        m, r = self._modelo(), self.arbol.topLevelItem(0)
        return [r.child(k) for k in range(r.childCount())] if m and m["kind"] == "solido" and r else []

    def _filtrar(self, *_):
        """Deja en la lista los cuerpos cuyo nombre o material contiene el texto."""
        texto = self.filtro.text().strip().lower()
        for k, i in enumerate(self._rama_cuerpos()):
            c = self._modelo()["bodies"][k]
            i.setHidden(texto not in f"{self._nombre_cuerpo(k)} {c['name']} {c['material']}".lower())

    def _elegir_filtrados(self):
        self._elegir_ids([(3, k) for k, i in enumerate(self._rama_cuerpos()) if not i.isHidden()])

    def _eligio_en_arbol(self):
        """Resalta en la vista lo elegido por su nombre."""
        if self.revision:
            return
        ids = []
        for i in self.arbol.selectedItems():
            ids += [tuple(x) for x in i.data(0, Qt.UserRole) or ()]
        if ids or any(d == 3 for d, _ in self.vista.seleccion):
            self._elegir_ids(list(dict.fromkeys(ids)))

    def _elegir_ids(self, ids):
        self._ver_geometria()
        if ids:
            self.seleccionar.setCurrentText(next(n for n, d in DIMENSION.items() if d == ids[-1][0]).capitalize())
        self.vista.elegir(ids)
        self._selecciono()

    def _marcar_en_arbol(self):
        """Pone en la lista los cuerpos elegidos en la vista."""
        cuerpos = {k for d, k in self.vista.seleccion if d == 3}
        self.arbol.blockSignals(True)
        for k, i in enumerate(self._rama_cuerpos()):
            i.setSelected(k in cuerpos)
            if k in cuerpos:
                self.arbol.scrollToItem(i)
        self.arbol.blockSignals(False)

    def _olvidar_seleccion(self):
        self.vista.elegir([])
        self._avisados = []
        self.comandos.olvidar_seleccion()
        self._marcar_en_arbol()

    def _mostrar(self, grupo, si):
        for w in grupo:
            w.setVisible(si)

    def _ver(self, *_):
        if self.revision:
            # Se eligió ver otra cosa.
            self.revision = None
            self.pila.setCurrentWidget(self.comandos)
        dato = self.que.currentData()
        clase, i, analisis = dato if dato else (None, None, "")
        if clase in ("geometria", "mesh") and i != self._cual:
            propio, self._cual = self._propio(), i
            self._olvidar_seleccion()
            self._llenar_modelo()
            self._poner_comandos()
            if self._propio() != propio:
                # De barras a sólido o al revés: cambian las pestañas y lo que hay en la lista.
                if analisis and self.comandos.tipo == "solido":
                    self.poner_apartado(analisis)
                self._llenar_que("geometria", list(dato))
                return
        r = self._ver_dato(dato) if clase == "resultado" else None
        solido = r is not None and r["clase"] != "barras"
        self._mostrar(self._de_geometria, clase == "geometria" and self._modelo()["kind"] == "solido")
        self._mostrar(self._de_resultado, solido)
        self.real.setVisible(self._modelo()["kind"] == "barras" if clase == "geometria" else r is not None and not solido)
        self.campo.setVisible(r is not None)
        self._mostrar(self._de_deformada, r is not None and r["clase"] != "thermal")
        transitorio = r is not None and r["times"] is not None
        self._mostrar(self._de_tiempo, transitorio)
        if r is not None:
            nombres = NOMBRES_BARRAS if r["clase"] == "barras" else NOMBRES
            anterior = self.campo.currentData()
            for w in (self.campo, self.instante):
                w.blockSignals(True)
            self.campo.clear()
            for c in r["campos"]:
                self.campo.addItem(nombres.get(c, c), c)
            # Se conserva el campo que se veía, salvo al pasar de temperaturas a esfuerzos.
            k = self.campo.findData(anterior) if r["clase"] == self._clase_vista else 0
            self._clase_vista = r["clase"]
            self.campo.setCurrentIndex(max(k, 0))
            if transitorio:
                self.instante.setMaximum(len(r["times"]) - 1)
                self.instante.setValue(len(r["times"]) - 1)
            for w in (self.campo, self.instante):
                w.blockSignals(False)
        self._pintar()

    def _pintar(self, *_):
        dato, m = self.que.currentData(), self._modelo()
        if not dato:
            self.vista.limpiar()
            self.vista.render()
            self._revisar_vigencia()
            return
        clase = dato[0]
        encuadrar = self._encuadrar
        if clase == "geometria":
            ids = self.vista.seleccion
            self.vista.mostrar_geometria(
                {**m, "marcas": self._marcas(m)} if m["kind"] == "solido" else {**m, "real": self.real.isChecked()}, encuadrar
            )
            if ids:
                self.vista.elegir(ids)
            vacio = not len(m["points"])
        elif clase == "mesh":
            self.vista.mostrar_malla(self._ver_dato(dato), encuadrar)
            vacio = False
        else:
            r, vacio = self._ver_dato(dato), False
            self.posicion.setEnabled(self.corte.currentIndex() > 0)
            k = self.instante.value() if r["times"] is not None else 0
            if r["times"] is not None:
                self.tiempo.setText(f"t = {r['times'][k]:.5g}")
            campo, rango, corte = self.campo.currentData(), None, None
            if r["times"] is not None and not self.rango_fijo.isChecked():
                rango = float(r["campos"][campo][k].min()), float(r["campos"][campo][k].max())
            if self.corte.currentIndex():
                corte = "xyz"[self.corte.currentIndex() - 1], min(max(self.posicion.value() / 100, 0.001), 0.999)
            self.vista.mostrar_resultado(
                r, campo, self._escala(r), k, self.bordes.isChecked(), corte, rango, encuadrar, self.real.isChecked(),
            )  # fmt: skip
        self._encuadrar = vacio  # el primer cuerpo se encuadra; después se respeta la cámara
        self._revisar_vigencia()

    def _escala(self, r):
        self.escala.setEnabled(self.deformar.isChecked())
        if r["clase"] == "thermal" or not self.deformar.isChecked():
            return 0.0
        automatica = self.vista.escala_automatica(r)
        self.escala.setPlaceholderText(f"auto {automatica:.3g}")
        texto = self.escala.text().strip()
        try:
            v = float(texto) if texto else automatica
        except ValueError:
            v = math.inf
        if not math.isfinite(v) or abs(v) > 1e6 * max(automatica, 1e-300):
            self.estado.setText("The scale must be a number, and not so large that the part leaves the view")
            return automatica
        return v

    def _ver_todo(self):
        self.vista.reset_camera()
        self.vista.render()

    # ---- malla de unos sólidos --------------------------------------------------------------------
    def _menu_de_la_vista(self, k, donde):
        """Clic derecho en la vista: el cuerpo que hay ahí o, si está elegido, todos los elegidos."""
        elegidos = [i for d, i in self.vista.seleccion if d == 3]
        dato = self.que.currentData()
        if not dato or dato[0] == "resultado" or self.comandos.tipo != "solido" or self.revision:
            return
        if dato[0] == "mesh" and k is not None:
            # La malla puede ser de antes de un cambio: se busca el mismo cuerpo en el modelo de ahora.
            nombre = self._escrito(self._ver_dato(dato)["model"]["bodies"][k])
            k = next((i for i, c in enumerate(self._modelo()["bodies"]) if self._escrito(c) == nombre), None)
        ks = elegidos if k is None or k in elegidos else [k]
        if ks:
            self._abrir_menu(ks, donde)

    def _menu_del_arbol(self, punto):
        i = self.arbol.itemAt(punto)
        if i and i.parent() and i.parent().text(0) == MATERIALES and self.comandos.tipo == "solido":
            menu = self.menu = QMenu(self)
            menu.addAction("Edit material...", lambda: self._editar_material(i.text(0)))
            menu.popup(self.arbol.viewport().mapToGlobal(punto))
            return
        ks = [k for i in self.arbol.selectedItems() for d, k in i.data(0, Qt.UserRole) or () if d == 3]
        if ks:
            self._abrir_menu(list(dict.fromkeys(ks)), self.arbol.viewport().mapToGlobal(punto))

    def _abrir_menu(self, ks, donde):
        if not self._vigente():
            self.estado.setText("The script changed after this view was drawn: press F5 and select again")
            return
        cuerpos = [self._modelo()["bodies"][k] for k in ks]
        escritos = [self._escrito(c) for c in cuerpos]
        menu = self.menu = QMenu(self)
        menu.addSection(", ".join(_nombre(c) for c in cuerpos[:3]) + (f" and {len(ks) - 3} more" if len(ks) > 3 else ""))
        este = "this solid" if len(ks) == 1 else f"these {len(ks)} solids"
        analisis = [self.apartado] if self.apartado != "geometria" else ["thermal", "structural"]
        for a in analisis:
            de = f" ({APARTADOS[a].lower()} analysis)" if len(analisis) > 1 else ""
            menu.addAction(f"Mesh only {este}{de}", lambda a=a: self.mallar_solidos(escritos, a))
        for a in analisis:
            if set(guion.mallas_aparte(self.editor.codigo(), self.comandos.modelo, a)) & set(escritos):
                de = f" from the {APARTADOS[a].lower()} analysis" if len(analisis) > 1 else ""
                menu.addAction(f"Remove mesh{de}", lambda a=a: self.quitar_malla(escritos, a))
        if len(analisis) == 1:
            menu.addSeparator()
            con_nombre = all(c["variable"].isidentifier() for c in cuerpos)
            tamano = next(c for c in catalogo.SOLIDO if c.metodo == "refine")
            menu.addAction("Element size...", lambda: self._abrir_comando(tamano, ks)).setEnabled(con_nombre)
            metodos = menu.addMenu("Mesh method")
            metodos.setEnabled(con_nombre)
            for c in catalogo.SOLIDO:
                # Los que piden un solo cuerpo no sirven para varios.
                if c.grupo == "Mesh method" and (len(ks) == 1 or any(x.tipo == "bodies" for x in c.campos)):
                    metodos.addAction(f"{c.titulo}...", lambda c=c: self._abrir_comando(c, ks))
        self.vista.senalar(ks)
        menu.aboutToHide.connect(lambda: self.vista.senalar([]))
        menu.popup(donde)

    def _editar_material(self, nombre):
        """Abre el formulario de materiales con las propiedades de uno."""
        self.poner_apartado("geometria")
        self.lado.setCurrentWidget(self.pila)
        self.comandos.mostrar(next(k for k in catalogo.SOLIDO if k.metodo == "material"))
        self.comandos.entradas[0].setCurrentText(nombre)
        self.comandos.cargar_material(nombre)

    def _escrito(self, cuerpo):
        """Cómo se escribe un cuerpo en el script, aunque no tenga variable propia."""
        return cuerpo["variable"] or f"{self.comandos.modelo}.bodies[{cuerpo['lugar']}]"

    def _abrir_comando(self, comando, ks):
        """Abre un formulario con esos cuerpos ya puestos."""
        self.lado.setCurrentWidget(self.pila)
        self.comandos.elegir(comando)
        self._elegir_ids([(3, k) for k in ks])
        if comando.metodo == "refine" and len(ks) == 1:
            self.comandos.entradas[0].setText(self._nombre_cuerpo(ks[0]))  # el cuerpo entero, no solo sus caras

    def mallar_solidos(self, escritos, apartado):
        """Escribe en el script la malla de esos sólidos, con los ajustes que hay hasta ahora, y la genera."""
        try:
            codigo, linea = guion.mallar_aparte(self.editor.codigo(), escritos, self.comandos.modelo, apartado)
        except ModelError as e:
            self.estado.setText(str(e))
            return
        self.editor.poner(codigo, linea)
        self.poner_apartado(apartado)
        self.ejecutar("solidos", apartado)

    def quitar_malla(self, escritos, apartado):
        """Quita del script la malla de esos sólidos; la de los demás se queda."""
        variable = self.comandos.modelo
        try:
            codigo, linea = guion.quitar_malla(self.editor.codigo(), escritos, variable, apartado)
        except ModelError as e:
            self.estado.setText(str(e))
            return
        self.editor.poner(codigo, linea)
        self.poner_apartado(apartado)
        if guion.mallas_aparte(codigo, variable, apartado):
            self.ejecutar("solidos", apartado)
        else:
            self.hecho[apartado]["mallas"].pop(self._cual, None)
            self._llenar_que("geometria")
            self.ejecutar("geometria")

    # ---- selección -------------------------------------------------------------------------------
    def _modo_seleccion(self, texto):
        self.vista.modo_seleccion = texto.lower()

    def _pide_seleccion(self, tipo):
        if tipo in DIMENSION:
            self.seleccionar.setCurrentText(tipo.capitalize())
        if tipo:
            self._ver_geometria()

    def _otro_lado(self):
        """Lo elegido para el campo anterior se queda a la vista, y se empieza otra selección."""
        self.vista.apartar()
        self._avisados = []
        self._marcar_en_arbol()

    def _ver_geometria(self):
        for k in range(self.que.count()):
            if list(self.que.itemData(k))[:2] == ["geometria", self._cual]:
                self.que.setCurrentIndex(k)

    def _selecciono(self):
        """Convierte lo elegido en la vista en una selección del script."""
        if not self._vigente():
            self.vista.elegir([])
            self.estado.setText("The script changed after this view was drawn: press F5 and select again")
            return
        m = self._modelo()
        elegidos = self.vista.seleccion
        if elegidos and len({d for d, _ in elegidos}) > 1:
            # Una selección del script solo junta elementos del mismo tipo: queda el último.
            self.vista.elegir([x for x in elegidos if x[0] == elegidos[-1][0]])
            elegidos = self.vista.seleccion
        self._contar_seleccion()
        self._marcar_en_arbol()
        if any(d == 3 for d, _ in elegidos):
            cuerpos = [m["bodies"][k] for _, k in elegidos]
            self.comandos.poner_cuerpos([c["variable"] for c in cuerpos if c["variable"].isidentifier()])
            nombres = ", ".join(self._nombre_cuerpo(k) for _, k in elegidos)
            falta = "" if all(c["variable"].isidentifier() for c in cuerpos) else "   Without a variable of its own in the script"
            self.estado.setText(f"{nombres}   (volume {sum(c['volume'] for c in cuerpos):.5g}){falta}")
            return
        textos = [m["expresiones"].get(x) for x in elegidos] if m else []
        if None in textos:
            self.estado.setText("No filter distinguishes that region from another one; select it in the script")
            textos = [t for t in textos if t]
        texto = " + ".join(textos)
        self.comandos.poner_seleccion(texto)
        if texto:
            medida = sum(m["dimensions"].get(x, 0) for x in elegidos)
            nombre = {2: "area", 1: "length"}.get(elegidos[0][0])
            fija = "   It depends on fixed coordinates: check it if you change dimensions." if "near=" in texto else ""
            self.estado.setText(texto + (f"   ({nombre} {medida:.5g})" if nombre else "") + fija)

    def _contar_seleccion(self):
        """Escribe en Mensajes qué se eligió y qué se quitó."""
        ahora, antes = list(self.vista.seleccion), self._avisados
        self._avisados = ahora
        if antes and not ahora:
            self._renglon("◆ Empty selection")
            return
        nuevos, quitados = [x for x in ahora if x not in antes], [x for x in antes if x not in ahora]
        for lista, uno in ((quitados, "removed from the selection"), (nuevos, "selected")):
            for x in lista[:10]:
                self._renglon(f"◆ {self._describir(x)}: {uno}")
            if len(lista) > 10:
                self._renglon(f"◆ and {len(lista) - 10} more: {uno}")

    def _describir(self, x):
        (dim, i), m = x, self._modelo()
        if dim == 3:
            c = m["bodies"][i]
            material = f", {c['material']}" if c["material"] else ""
            return f"Body {self._nombre_cuerpo(i)} (volume {c['volume']:.5g}{material})"
        nombre = {2: "area", 1: "length"}.get(dim)
        if nombre:
            datos = [f"{nombre} {m['dimensions'].get(x, 0):.5g}"]
        else:
            datos = ["at " + ", ".join(f"{v:.5g}" for v in m["vertices"][i])]
        if dim == 2:
            de = [self._nombre_cuerpo(k) for k in self.vista.cuerpos_de(i)]
            datos.append(("between " if len(de) > 1 else "of ") + " and ".join(de))
        return f"{UNO[dim]} {m['expresiones'].get(x, i)} ({', '.join(datos)})"


def _probar(app, v, archivo, imagen):
    """Abre y resuelve un modelo, guarda la imagen de la ventana y sale. Comprueba el programa instalado."""
    informe = Path(imagen).with_suffix(".txt")
    if not Path(archivo).is_file():
        informe.write_text(f"file not found: {archivo}", encoding="utf-8")
        return 1
    fin = QElapsedTimer()
    fin.start()
    v.abrir(archivo, ejemplo=True)
    v.show()

    def esperar():
        while v._proceso is not None and fin.elapsed() < 120_000:
            app.processEvents(QEventLoop.AllEvents, 50)
        app.processEvents()

    esperar()
    v.ejecutar("solve")
    esperar()
    guardada = v.grab().save(imagen)
    vista = v.vista.screenshot(str(Path(imagen).with_suffix(".vista.png")))
    # Una vista que no se dibujó tiene un solo color o muy pocos.
    dibujada = len(np.unique(vista.reshape(-1, vista.shape[-1]), axis=0)) > 50
    bien = bool(v.escena["resultados"]) and not v.escena["error"] and not v.fallos and guardada and dibujada
    if not bien:
        informe.write_text(
            f"{v.estado.text()}\n{v.mensajes.toPlainText()}\nimage saved: {guardada}, view drawn: {dibujada}",
            encoding="utf-8",
        )
    v.editor.document().setModified(False)
    v.close()
    return 0 if bien else 1


def _opengl_sirve():
    """Si el equipo tiene OpenGL 3.2 o posterior, que es lo que pide la vista 3D."""
    c, s = QOpenGLContext(), QOffscreenSurface()
    pedido = QSurfaceFormat()  # lo mismo que pide VTK; algunos controladores solo dan 3.2 en este perfil
    pedido.setVersion(3, 2)
    pedido.setProfile(QSurfaceFormat.CoreProfile)
    c.setFormat(pedido)
    if not c.create():
        return False
    s.setFormat(c.format())
    s.create()
    if not c.makeCurrent(s):
        return False
    f = c.format()
    c.doneCurrent()
    return (f.majorVersion(), f.minorVersion()) >= (3, 2)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    QApplication.setOrganizationName("Myon-X")
    QApplication.setApplicationName("Myon-X")
    if os.name == "nt":
        # Sin esto, la barra de tareas agrupa la ventana con Python y muestra su icono.
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MyonX")
    app = QApplication.instance() or QApplication(argv[:1])
    app.setStyle(Estilo())
    app.setWindowIcon(QIcon(str(_recursos() / "recursos" / "logo.ico")))
    if not _opengl_sirve():
        # Sin esto, VTK cierra el programa de golpe. El OpenGL por software de Qt tampoco alcanza.
        texto = (
            "The 3D view needs OpenGL 3.2 or later, and this computer does not provide it. Install the graphics card driver "
            "from the manufacturer's website. If you use a remote desktop, run the program on the computer itself.\n\n"
            "Meanwhile you can solve models from a console with myonx.exe, located in the program folder."
        )
        if argv[1:2] == ["--probar"]:
            Path(argv[3]).with_suffix(".txt").write_text(texto, encoding="utf-8")
        else:
            QMessageBox.critical(None, TITULO, texto)
        return 1
    portada = None
    if argv[1:2] != ["--probar"]:
        portada = QSplashScreen(
            QPixmap(str(_recursos() / "recursos" / "portada.png")).scaledToWidth(700, Qt.SmoothTransformation)
        )
        portada.show()
        app.processEvents()
    v = Ventana()
    sys.excepthook = v.fallo
    if argv[1:2] == ["--probar"]:
        return _probar(app, v, *argv[2:4])
    if len(argv) > 1 and Path(argv[1]).is_file():
        v.abrir(argv[1])
    v.show()
    if portada:
        portada.finish(v)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
