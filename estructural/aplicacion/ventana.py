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
from PySide6.QtCore import QElapsedTimer, QEventLoop, QProcess, QProcessEnvironment, QSettings, QStandardPaths, Qt, QTime, QTimer
from PySide6.QtGui import (
    QAction,
    QColor,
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
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplashScreen,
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
from ..errores import ErrorModelo
from . import catalogo, guion
from .editor import Editor
from .formulario import Comandos
from .vista import DIMENSION, NOMBRES, NOMBRES_BARRAS, Vista, sin_malla

TITULO = "Myon-X"
APARTADOS = {"geometria": "Geometría", "termico": "Térmico", "estructural": "Estructural"}
ORDEN = {
    ("geometria", ""): "Geometría", ("malla", ""): "Malla", ("resolver", ""): "Resolver todo",
    ("solidos", "termico"): "Malla térmica por sólidos", ("solidos", "estructural"): "Malla estructural por sólidos",
    ("malla", "termico"): "Malla térmica", ("malla", "estructural"): "Malla estructural",
    ("resolver", "termico"): "Análisis térmico", ("resolver", "estructural"): "Análisis estructural",
    ("temperaturas", "estructural"): "Temperaturas a la malla estructural",
}  # fmt: skip
# Color de cada renglón de Mensajes según lo que dice.
COLORES = (
    (re.compile(r"✗|^\s*(Error|Traceback)|Error\s*:"), "#b3261e"),
    (re.compile(r"✓"), "#1c7a3d"),
    (re.compile(r"^━"), "#1f5fa8"),
    (re.compile(r"^◆"), "#a05a00"),
    (re.compile(r"^Info\s*:"), "#7a8490"),
)
DE_MALLA = ("Malla", "Método de malla")  # grupos de comandos que cambian cómo se malla
UNO = {3: "Cuerpo", 2: "Cara", 1: "Arista", 0: "Punto"}


def _programa():
    """Con qué se ejecuta el trabajador: el ejecutable de consola o este mismo Python."""
    if getattr(sys, "frozen", False):
        nombre = "estructural.exe" if os.name == "nt" else "estructural"
        return str(Path(sys.executable).with_name(nombre)), []
    # Sin la carpeta de trabajo en sys.path: un random.py del usuario impediría arrancar.
    raiz = str(Path(__file__).parents[2])
    orden = f"import sys; sys.path[0] = {raiz!r}; from estructural.__main__ import main; sys.exit(main(sys.argv[1:]))"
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


def _nombre(cuerpo):
    return cuerpo["variable"] or cuerpo["nombre"]


class Ventana(QMainWindow):
    def __init__(self):
        super().__init__()
        self.archivo = None  # ruta del script guardado
        self.escena = {"modelos": [], "resultados": []}
        self.apartado = "geometria"
        self._vaciar()
        self._encuadrar = True
        self._temporal = tempfile.TemporaryDirectory(prefix="estructural-", ignore_cleanup_errors=True)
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
        self.mensajes = QPlainTextEdit(readOnly=True, maximumBlockCount=20000)
        self.mensajes.setFont(self.editor.font())
        self._armar_parametros()
        self._armar_modelo()
        self._armar_vista()
        self._armar_paneles()
        self._armar_acciones()

        self.comandos.agregar.connect(self._agregar)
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
        t.setHorizontalHeaderLabels(["Parámetro", "Valor"])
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
            "Clic en un cuerpo para verlo resaltado; con Ctrl o Mayús, varios. Clic derecho para mallar solo esos"
        )
        self.arbol.setContextMenuPolicy(Qt.CustomContextMenu)
        self.arbol.customContextMenuRequested.connect(self._menu_del_arbol)
        self.filtro = QLineEdit(clearButtonEnabled=True)
        self.filtro.setPlaceholderText("Filtrar cuerpos por nombre o material")
        self.filtro.textChanged.connect(self._filtrar)
        self.filtro.returnPressed.connect(self._elegir_filtrados)
        self.todos = QPushButton("Elegir todos")
        self.todos.setToolTip("Elige los cuerpos de la lista que pasan el filtro")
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
        self.aviso = QLabel("El script cambió: calcula otra vez")
        self.aviso.setStyleSheet("color: #b3541e; font-weight: bold;")
        self.que = QComboBox()
        self.que.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.campo = QComboBox()
        self.campo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.deformar = QCheckBox("Deformada")
        self.deformar.setChecked(True)
        self.escala = QLineEdit()
        self.escala.setMaximumWidth(80)
        self.escala.setPlaceholderText("auto")
        self.escala.setToolTip("Cuántas veces se agranda el desplazamiento. Vacío: automático")
        self.bordes = QCheckBox("Malla")
        self.corte = QComboBox()
        self.corte.addItems(["Sin corte", "Corte x", "Corte y", "Corte z"])
        self.posicion = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=50, maximumWidth=140)
        self.instante = QSlider(Qt.Horizontal, minimum=0, maximumWidth=200)
        self.tiempo = QLabel()
        self.rango_fijo = QCheckBox("Mismos colores en todo el tiempo")
        self.seleccionar = QComboBox()
        self.seleccionar.addItems(["Cuerpos", "Caras", "Aristas", "Puntos"])
        self.seleccionar.setCurrentText("Caras")
        self.seleccionar.setToolTip("Qué elige un clic en la vista")
        self.seleccionar.currentTextChanged.connect(self._modo_seleccion)
        self.limpiar = QPushButton("Quitar selección")
        self.limpiar.clicked.connect(lambda: (self.vista.elegir([]), self._selecciono()))
        self._de_geometria = [QLabel("Elegir"), self.seleccionar, self.limpiar]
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
        h.addWidget(QLabel("Ver"))
        for w in (self.que, *self._de_geometria, self.campo):
            h.addWidget(w)
        for w in (*self._de_resultado[1:], *self._de_deformada, *self._de_tiempo):
            h2.addWidget(w)
        h.addStretch(1)
        h2.addStretch(1)
        self.que.currentIndexChanged.connect(self._ver)
        self.campo.currentIndexChanged.connect(self._pintar)
        self.corte.currentIndexChanged.connect(self._pintar)
        for w in (self.deformar, self.bordes, self.rango_fijo):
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
        lado.addTab(self.comandos, "Comandos")
        lado.addTab(self.panel_modelo, "Modelo")
        lado.addTab(self.tabla, "Parámetros")
        consola = QWidget()
        c = QHBoxLayout(consola)
        c.setContentsMargins(0, 0, 0, 0)
        c.addWidget(self.mensajes, 1)
        borrar = QPushButton("Limpiar", maximumWidth=70)
        borrar.setToolTip("Borra los mensajes anteriores")
        borrar.clicked.connect(self.mensajes.clear)
        c.addWidget(borrar, 0, Qt.AlignTop)
        for nombre, w, area, ancho in (
            ("Modelado", lado, Qt.LeftDockWidgetArea, 260),
            ("Script", self.editor, Qt.RightDockWidgetArea, 260),
            ("Mensajes", consola, Qt.BottomDockWidgetArea, 0),
        ):
            d = QDockWidget(nombre)
            d.setObjectName(nombre)
            d.setWidget(w)
            self.addDockWidget(area, d)
            w.setMinimumWidth(ancho)
        paneles = [self.findChild(QDockWidget, n) for n in ("Modelado", "Script")]
        QTimer.singleShot(0, lambda: self.resizeDocks(paneles, [310, min(430, self.width() // 3)], Qt.Horizontal))
        self.mensajes.setMinimumHeight(60)
        self.estado = QLabel()
        self.estado.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.statusBar().addWidget(self.estado, 1)

    def _armar_acciones(self):
        def accion(menu, texto, atajo, f, barra=False):
            a = QAction(texto, self)
            if atajo:
                a.setShortcut(QKeySequence(atajo))
            a.triggered.connect(lambda *_: f())
            menu.addAction(a)
            if barra:
                self.herramientas.addAction(a)
            return a

        self.herramientas = self.addToolBar("Principal")
        self.herramientas.setObjectName("Principal")
        self.herramientas.setMovable(False)
        m = self.menuBar().addMenu("&Archivo")
        accion(m, "Nuevo sólido", "Ctrl+N", lambda: self._si_guardado(lambda: self.nuevo("solido")))
        accion(m, "Nueva estructura de barras", None, lambda: self._si_guardado(lambda: self.nuevo("barras")))
        accion(m, "Abrir...", "Ctrl+O", lambda: self._si_guardado(self._abrir), True)
        e = m.addMenu("Ejemplos")
        for ruta in ejemplos():
            accion(e, ruta.stem.replace("_", " ").capitalize(), None,
                   lambda ruta=ruta: self._si_guardado(lambda: self.abrir(ruta, ejemplo=True)))  # fmt: skip
        accion(m, "Guardar", "Ctrl+S", self.guardar, True)
        accion(m, "Guardar como...", "Ctrl+Shift+S", lambda: self.guardar(True))
        m.addSeparator()
        accion(m, "Guardar imagen...", None, self._imagen)
        m.addSeparator()
        accion(m, "Salir", None, self.close)
        self.herramientas.addSeparator()
        m = self.menuBar().addMenu("&Calcular")
        accion(m, "Geometría", "F5", lambda: self.ejecutar("geometria"), True)
        self.mallar = accion(m, "Malla", "F6", lambda: self.ejecutar("malla", self._que_analisis()), True)
        self.resolver = accion(m, "Resolver", "F7", lambda: self.ejecutar("resolver", self._que_analisis()), True)
        self.pasar = accion(m, "Pasar temperaturas a la malla estructural", "F8", self.pasar_temperaturas)
        self.pasar.setToolTip("Interpola el resultado térmico en la malla estructural (F8)")
        accion(m, "Resolver todo el script", "Shift+F7", lambda: self.ejecutar("resolver"))
        self.detener = accion(m, "Detener", "Esc", self.parar, True)
        self.detener.setEnabled(False)
        self.herramientas.addSeparator()
        m = self.menuBar().addMenu("&Vista")
        accion(m, "Encuadrar", "F", self._ver_todo, True).setShortcutContext(Qt.WidgetShortcut)
        for nombre, f in (("Isométrica", "view_isometric"), ("Frente (xz)", "view_xz"), ("Lado (yz)", "view_yz"),
                          ("Planta (xy)", "view_xy")):  # fmt: skip
            accion(m, nombre, None, lambda f=f: (getattr(self.vista, f)(), self.vista.render()), nombre == "Isométrica")
        m.addSeparator()
        for d in self.findChildren(QDockWidget):
            m.addAction(d.toggleViewAction())
        accion(m, "Limpiar mensajes", None, self.mensajes.clear)
        self.addToolBarBreak()
        self.barra_apartados = self.addToolBar("Apartados")
        self.barra_apartados.setObjectName("Apartados")
        self.barra_apartados.setMovable(False)
        self.pestanas = QTabBar(expanding=False, drawBase=False, usesScrollButtons=False)
        self.pestanas.setStyleSheet(
            "QTabBar::tab { padding: 6px 22px; font-size: 11pt; font-weight: bold; }"
            "QTabBar::tab:selected { color: white; background: #2f6fb5; border-radius: 3px; }"
        )
        for k, nombre in APARTADOS.items():
            self.pestanas.setTabData(self.pestanas.addTab(nombre), k)
        self.pestanas.currentChanged.connect(lambda i: self.poner_apartado(self.pestanas.tabData(i)))
        self.barra_apartados.addWidget(self.pestanas)
        self.barra_apartados.addSeparator()
        self.barra_apartados.addAction(self.pasar)
        self.barra_apartados.widgetForAction(self.pasar).setStyleSheet(
            "QToolButton { padding: 5px 12px; margin-left: 8px; border: 1px solid #b3541e; border-radius: 3px;"
            " color: #b3541e; } QToolButton:hover { background: #fbeee6; }"
            "QToolButton:disabled { color: #9aa5b1; border-color: #c5ccd4; }"
        )
        m = self.menuBar().addMenu("A&yuda")
        accion(m, "Guía de uso", "F1", self._guia)
        accion(m, "Acerca de", None, self._acerca)

    def fallo(self, *e):
        """Un error del propio programa: se muestra sin cerrar la ventana."""
        self.fallos += 1
        self._escribir("Fallo del programa:\n" + "".join(traceback.format_exception(*e)))
        self.estado.setText("El programa tuvo un fallo; revisa los mensajes")

    # ---- archivo ------------------------------------------------------------------------
    def _titulo(self, *_):
        nombre = self.archivo.name if self.archivo else "sin guardar"
        self.setWindowTitle(f"{'* ' if self.editor.document().isModified() else ''}{nombre} - {TITULO}")

    def _si_guardado(self, f):
        """Hace `f` si no hay cambios por guardar o la persona decide qué hacer con ellos."""
        if self.editor.document().isModified():
            b = QMessageBox.question(
                self, TITULO, "¿Guardar los cambios del modelo?",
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
        a, _ = QFileDialog.getOpenFileName(self, "Abrir", str(self._carpeta()), "Modelos (*.py)")
        if a:
            self.abrir(a)

    def abrir(self, ruta, ejemplo=False):
        ruta = Path(ruta)
        try:
            codigo, salto = _leer(ruta)
        except (OSError, UnicodeDecodeError) as e:
            QMessageBox.warning(self, TITULO, f"No se pudo abrir {ruta.name}: {e}")
            return
        if not ejemplo:
            QSettings().setValue("carpeta", str(ruta.parent))
        # Un ejemplo se abre como modelo nuevo, para no cambiar el original.
        self._cargar(codigo, None if ejemplo else ruta, salto)

    def _pedir_ruta(self, titulo, inicio, filtro, sufijo):
        """Pide dónde guardar. Pregunta antes de reemplazar también si se agrega la extensión."""
        a, _ = QFileDialog.getSaveFileName(self, titulo, inicio, filtro)
        if a and not a.lower().endswith(sufijo):
            a += sufijo
            if Path(a).exists() and not self._acepta(f"{Path(a).name} ya existe. ¿Reemplazarlo?"):
                return None
        return Path(a) if a else None

    def _acepta(self, pregunta):
        return QMessageBox.question(self, TITULO, pregunta) == QMessageBox.Yes

    def _carpeta(self):
        """Carpeta del modelo; si no se ha guardado, la última usada o Documentos."""
        if self.archivo:
            return self.archivo.parent
        ultima = QSettings().value("carpeta", "")
        documentos = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        return next((Path(c) for c in (ultima, documentos) if c and Path(c).is_dir()), Path.home())

    def guardar(self, otro=False):
        ruta, codigo = self.archivo, self.editor.codigo()
        if ruta is None or otro is True:
            inicio = str(ruta or self._carpeta() / "modelo.py")
            ruta = self._pedir_ruta("Guardar", inicio, "Modelos (*.py)", ".py")
            if not ruta:
                return False
        else:
            try:
                ajeno = ruta.exists() and _leer(ruta)[0] != self._en_disco
            except (OSError, UnicodeDecodeError):
                ajeno = True
            if ajeno and not self._acepta(f"Otro programa cambió {ruta.name}. ¿Reemplazarlo con lo que ves aquí?"):
                return False
        try:
            _escribir_archivo(ruta, codigo.replace("\n", self._salto))
        except OSError as e:
            QMessageBox.warning(self, TITULO, f"No se pudo guardar: {e}")
            return False
        self.archivo, self._en_disco = ruta, codigo
        QSettings().setValue("carpeta", str(ruta.parent))
        self.editor.document().setModified(False)
        self._titulo()
        return True

    def _imagen(self):
        ruta = self._pedir_ruta("Guardar imagen", str(self._carpeta() / "vista.png"), "Imagen (*.png)", ".png")
        if ruta:
            self.vista.screenshot(str(ruta), scale=2)

    def _guia(self):
        carpeta = _recursos() / "docs"
        if not (carpeta / "guia.md").is_file():
            self.estado.setText("La guía está en la carpeta docs del repositorio")
            return
        g = self._ventana_guia = QTextBrowser()
        g.setWindowTitle("Guía de uso")
        g.setSearchPaths([str(carpeta)])
        g.document().setMarkdown((carpeta / "guia.md").read_text(encoding="utf-8"))
        pantalla = self.screen().availableSize()
        g.resize(min(900, pantalla.width()), min(800, pantalla.height() - 40))
        g.moveCursor(QTextCursor.Start)
        g.show()

    def _acerca(self):
        QMessageBox.about(
            self, TITULO,
            f"{TITULO} {__version__}\nAnálisis estructural y térmico por elementos finitos.\n\n"
            "Usa Gmsh (GPL 2 o posterior), OpenCASCADE, VTK, PyVista y Qt.",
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
        if apartado != "termico" or len(modelos) != 1:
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
            self.estado.setText(f"{p.nombre} debe ser un número")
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
            else:
                codigo, linea = guion.insertar(self.editor.codigo(), orden, lugar, self.comandos.modelo, ap)
        except ErrorModelo as e:
            self.estado.setText(str(e))
            return
        self.editor.poner(codigo, linea)
        self.vista.elegir([])
        aparte = guion.mallas_aparte(codigo, self.comandos.modelo, ap) if k and k.grupo in DE_MALLA else []
        if aparte:
            self._renglon(
                f"◆ Conservan la malla que ya tenían: {', '.join(dict.fromkeys(s for s, _ in aparte))}. "
                "Para usar el ajuste nuevo en uno, clic derecho y Mallar solo este sólido"
            )
        if lugar == "final":
            self.ejecutar("resolver", self._que_analisis())
        else:
            self.ejecutar("geometria")

    def _modelo(self):
        m = self.escena["modelos"]
        return m[min(self._cual, len(m) - 1)] if m else None

    def _poner_comandos(self):
        codigo, m = self.editor.codigo(), self._modelo()
        if m and m["variable"].isidentifier() and m["variable"] in codigo:
            variable, tipo = m["variable"], m["tipo"]
        else:
            variable, tipo = guion.variable_del_modelo(codigo) or ("m", self.comandos.tipo)
        self.comandos.actualizar(m or {}, codigo, variable, tipo)
        self._poner_barras()

    # ---- ejecución --------------------------------------------------------------------------
    def ejecutar(self, modo, apartado=""):
        """Corre el script. Sin apartado, llega hasta el final; con él, calcula solo ese análisis."""
        if self._proceso is not None:
            # Termina el cálculo anterior y empieza este al recibir su aviso.
            self._pendiente = modo, apartado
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
        self._proceso, self._modo, self._texto_corrida = p, (modo, apartado), ""
        self._reloj = QElapsedTimer()
        self._reloj.start()
        self.editor.marcar_error(None)
        self._ocupado(True)
        self.estado.setText(f"{ORDEN[self._modo]}: calculando...")
        self._renglon(f"━━ {ORDEN[self._modo]} · {QTime.currentTime().toString('HH:mm:ss')} ━━")
        guardados = carpeta / "temperaturas"
        p.start(
            programa,
            [*argumentos, "--trabajador", modo, str(copia), str(salida), str(original), apartado, str(guardados)],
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
            self.estado.setText("No se pudo iniciar el cálculo")
            self._renglon(f"✗ No se pudo iniciar el cálculo: {p.errorString()}")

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
            self._renglon("– Se deja para empezar otra vez")
            self.ejecutar(*pendiente)
            return
        try:
            with open(salida, "rb") as f:
                escena = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            parado = p.property("parado")
            self._renglon("✗ Detenido" if parado else "✗ El cálculo se cerró por un fallo")
            self.estado.setText("Detenido" if parado else "El cálculo se cerró por un fallo; revisa los mensajes")
            return
        self._recibir(escena, modo, apartado)

    def _recibir(self, escena, modo, apartado):
        error, orden = escena["error"], ORDEN[modo, apartado]
        for r in escena["resultados"]:
            if r["resumen"] not in self._texto_corrida and modo != "geometria" and not r.get("interpolada"):
                self._renglon(f"{r['titulo']}\n{r['resumen']}")
        tardo = f"{self._reloj.elapsed() / 1000:.1f} s"
        self._renglon(f"✗ {orden}: no terminó ({tardo})" if error else f"✓ {orden}: listo ({tardo})")
        if error:
            self.editor.marcar_error(error["linea"])
            self.estado.setText(error["texto"].split("\n")[0])
        elif modo == "resolver" and not escena["resultados"]:
            self.estado.setText("El script no tiene ningún cálculo: agrega uno del grupo Resolver")
        else:
            self.estado.setText(f"{orden}: listo")
        if error and not escena["modelos"]:
            return  # se queda la vista anterior
        self.escena, self._codigo_escena = escena, self._codigo_corrida
        self._cual = 0
        self._olvidar_seleccion()
        nuevos = self._guardar_calculado(escena, modo, apartado)
        # Al calcular todo el script se pasa a la pestaña de lo último que salió.
        if not apartado and modo != "geometria" and nuevos and not error:
            self.poner_apartado(nuevos[-1])
        self._llenar_modelo()
        self._poner_comandos()
        self._llenar_que("geometria" if error else modo)

    def _vaciar(self):
        """Olvida las mallas y resultados de cada análisis."""
        self.hecho = {a: {"mallas": {}, "resultados": []} for a in ("termico", "estructural")}

    def _guardar_calculado(self, escena, modo, apartado):
        """Reparte entre los análisis lo que calculó esta corrida. Devuelve en cuáles hubo algo."""
        partes = {"termico": [], "estructural": []}
        for r in escena["resultados"]:
            partes["termico" if r["clase"] == "termico" and not r.get("interpolada") else "estructural"].append(r)
        ultimo = "termico" if partes["termico"] and not partes["estructural"] else "estructural"
        nuevos = []
        for a, h in self.hecho.items():
            firma = self._firma(self._codigo_corrida, a)
            mallas = {}
            for k, m in enumerate(escena["modelos"]):
                for clave, malla in m.get("mallas", {}).items():
                    if (clave or apartado or ultimo) == a:
                        mallas[k] = {**malla, "firma": firma, "modelo": m}
            # Sin apartados en el script, la malla de un modelo puede ser ya la del otro análisis.
            for r in partes[a]:
                if r["clase"] != "barras" and r["modelo"] is not None:
                    mallas[r["modelo"]] = {**r["malla"], "firma": firma, "modelo": escena["modelos"][r["modelo"]]}
            if mallas:
                h["mallas"] = mallas
            for r in partes[a]:
                r["firma"] = firma
            if modo == "temperaturas" and a == "estructural":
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
        return "estructural" if self.comandos.tipo == "barras" else self.apartado

    def _calculado(self):
        return self.hecho.get(self._propio(), {"mallas": {}, "resultados": []})

    def _ver_dato(self, dato):
        clase, i, analisis = dato
        return self.hecho[analisis]["mallas" if clase == "malla" else "resultados"][i]

    def poner_apartado(self, apartado):
        """Cambia de pestaña: sus comandos, su malla y sus resultados."""
        i = list(APARTADOS).index(apartado)
        if self.pestanas.currentIndex() != i:
            self.pestanas.setCurrentIndex(i)  # vuelve a entrar aquí
            return
        cambia, self.apartado = self.apartado != apartado, apartado
        if cambia:
            self.comandos.poner_tipo(self.comandos.tipo, apartado)
            self._olvidar_seleccion()
            self._llenar_modelo()
            self._llenar_que("resolver")
        self._poner_barras()

    def _poner_barras(self):
        solido = self.comandos.tipo == "solido"
        self.barra_apartados.setVisible(solido)
        self.pasar.setEnabled(solido)
        analisis = solido and self.apartado != "geometria"
        self.mallar.setEnabled(analisis)
        nombre = APARTADOS[self.apartado].lower()
        self.mallar.setToolTip(
            f"Genera la malla del análisis {nombre} (F6)" if analisis
            else "Cada análisis tiene su malla: elige la pestaña Térmico o Estructural" if solido
            else "Una estructura de barras no necesita malla"
        )  # fmt: skip
        self.resolver.setToolTip(f"Resuelve el análisis {nombre} (F7)" if analisis else "Resuelve todo el script (F7)")

    def pasar_temperaturas(self):
        """Pide qué temperaturas usar, escribe el paso en el script y las interpola en la malla estructural."""
        codigo, m = self.editor.codigo(), self.comandos.modelo
        termicos = dict(guion.resultados_termicos(codigo))
        # También los que el script guarda en una lista o recibe de una función, si ya se calcularon.
        for r in self.hecho["termico"]["resultados"]:
            if r["con_nombre"]:
                termicos.setdefault(r["titulo"], r["tiempos"] is not None)
        termicos = list(termicos.items())
        if not termicos:
            QMessageBox.information(
                self, TITULO,
                "No encuentro un resultado térmico con nombre en el script. En la pestaña Térmico, agrega un cálculo del "
                "grupo Resolver o, si el script ya tiene uno, resuélvelo primero.",
            )  # fmt: skip
            return
        antes = guion.temperatura_actual(codigo, m)
        d = QDialog(self)
        d.setWindowTitle("Pasar temperaturas a la malla estructural")
        f = QFormLayout(d)
        fuente = QComboBox()
        fuente.addItems([n for n, _ in termicos])
        fuente.setCurrentText(antes.get("fuente", termicos[-1][0]))
        tiempo = QLineEdit(antes.get("tiempo", ""))
        tiempo.setPlaceholderText("Vacío: el último")
        sin_esfuerzos = QLineEdit(antes.get("sin_esfuerzos", "20"))
        f.addRow("Resultado térmico", fuente)
        f.addRow("Instante", tiempo)
        f.addRow("Temperatura sin esfuerzos", sin_esfuerzos)
        fuente.currentTextChanged.connect(lambda n: f.setRowVisible(tiempo, dict(termicos).get(n, False)))
        f.setRowVisible(tiempo, dict(termicos)[fuente.currentText()])
        aviso = QLabel()
        aviso.setStyleSheet("color: #b3261e;")
        f.addRow(aviso)
        botones = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        botones.button(QDialogButtonBox.Ok).setText("Interpolar")
        botones.button(QDialogButtonBox.Cancel).setText("Cancelar")
        f.addRow(botones)
        botones.rejected.connect(d.reject)
        comando = next(k for k in catalogo.SOLIDO if k.metodo == "aplicar_temperatura")

        def aceptar():
            t = tiempo.text() if dict(termicos)[fuente.currentText()] else ""
            try:
                orden = catalogo.escribir(comando, [fuente.currentText(), sin_esfuerzos.text(), t], m)
                nuevo, linea = guion.poner_temperatura(self.editor.codigo(), orden, m)
            except ErrorModelo as e:
                aviso.setText(str(e))
                return
            if nuevo != self.editor.codigo():
                self.editor.poner(nuevo, linea)
            d.accept()
            self.poner_apartado("estructural")
            self.ejecutar("temperaturas", "estructural")

        botones.accepted.connect(aceptar)
        d.setAttribute(Qt.WA_DeleteOnClose)
        self.dialogo = d
        d.campos = {"fuente": fuente, "tiempo": tiempo, "sin_esfuerzos": sin_esfuerzos, "aceptar": aceptar}
        d.open()

    def _llenar_que(self, modo, elegir=None):
        """Pone en la lista lo que se puede ver en esta pestaña y muestra lo que corresponde al modo."""
        escena, hecho = self.escena, self._calculado()
        opciones, varios, propio = [], len(escena["modelos"]) > 1, self._propio()
        for k, m in enumerate(escena["modelos"]):
            de = f" de {m['variable'] or k + 1}" if varios else ""
            opciones.append((("Geometría" if m["tipo"] == "solido" else "Estructura") + de, "geometria", k, ""))
            if k in hecho["mallas"]:
                opciones.append((f"Malla{de}", "malla", k, propio))
        opciones += [(f"Resultado: {r['titulo']}", "resultado", i, propio) for i, r in enumerate(hecho["resultados"])]
        self.que.blockSignals(True)
        self.que.clear()
        for texto, *dato in opciones:
            self.que.addItem(texto, dato)
        malla = next((k for k, o in enumerate(opciones) if o[1] == "malla"), 0)
        ver = {"geometria": 0, "malla": malla, "solidos": malla}.get(modo, len(opciones) - 1)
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

        if m["tipo"] == "solido":
            rama("Cuerpos", [
                (f"{self._nombre_cuerpo(k)}  (volumen {c['volumen']:.5g}{', ' * bool(c['material'])}{c['material']})",
                 [(3, k)])
                for k, c in enumerate(m["cuerpos"])
            ])  # fmt: skip
            rama("Materiales", [
                (n, [(3, k) for k, c in enumerate(m["cuerpos"]) if n in c["material"].split(", ")])
                for n in m["materiales"]
            ])  # fmt: skip
            rama("Apoyos y cargas", [
                (f"{k['titulo']}: {k['zona']}", [(k["dim"], i) for i in k["ids"]]) for k in self._marcas(m)
            ])  # fmt: skip
            malla = self._calculado()["mallas"].get(self._cual)
            if malla:
                q = malla["calidad"]
                rama("Malla", [
                    (f"{q['elementos']} elementos, {len(malla['puntos'])} nodos", None),
                    (f"Calidad mínima {q['minima']:.2f}, media {q['media']:.2f}", None),
                    *((f"Sin malla: {_nombre(malla['modelo']['cuerpos'][k])}", None) for k in sin_malla(malla)),
                ])  # fmt: skip
        else:
            rama("Estructura", [(f"{len(m['puntos'])} nodos", None), (f"{len(m['elementos'])} elementos", None)])
            rama("Materiales", [(n, None) for n in m["materiales"]])
            rama("Secciones", [(n, None) for n in m["secciones"]])
        self._filtrar()

    def _marcas(self, m):
        """Las cargas que cuentan en la pestaña que se ve."""
        return [
            k for k in m["marcas"] if self.apartado == "geometria" or (k["clase"] == "termica") == (self.apartado == "termico")
        ]

    def _nombre_cuerpo(self, k):
        return _nombre(self._modelo()["cuerpos"][k])

    def _rama_cuerpos(self):
        m, r = self._modelo(), self.arbol.topLevelItem(0)
        return [r.child(k) for k in range(r.childCount())] if m and m["tipo"] == "solido" and r else []

    def _filtrar(self, *_):
        """Deja en la lista los cuerpos cuyo nombre o material contiene el texto."""
        texto = self.filtro.text().strip().lower()
        for k, i in enumerate(self._rama_cuerpos()):
            c = self._modelo()["cuerpos"][k]
            i.setHidden(texto not in f"{self._nombre_cuerpo(k)} {c['nombre']} {c['material']}".lower())

    def _elegir_filtrados(self):
        self._elegir_ids([(3, k) for k, i in enumerate(self._rama_cuerpos()) if not i.isHidden()])

    def _eligio_en_arbol(self):
        """Resalta en la vista lo elegido por su nombre."""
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
        dato = self.que.currentData()
        clase, i, analisis = dato if dato else (None, None, "")
        if clase in ("geometria", "malla") and i != self._cual:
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
        self._mostrar(self._de_geometria, clase == "geometria" and self._modelo()["tipo"] == "solido")
        self._mostrar(self._de_resultado, solido)
        self.campo.setVisible(r is not None)
        self._mostrar(self._de_deformada, r is not None and r["clase"] != "termico")
        transitorio = r is not None and r["tiempos"] is not None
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
                self.instante.setMaximum(len(r["tiempos"]) - 1)
                self.instante.setValue(len(r["tiempos"]) - 1)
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
            self.vista.mostrar_geometria({**m, "marcas": self._marcas(m)} if m["tipo"] == "solido" else m, encuadrar)
            if ids:
                self.vista.elegir(ids)
            vacio = not len(m["puntos"])
        elif clase == "malla":
            self.vista.mostrar_malla(self._ver_dato(dato), encuadrar)
            vacio = False
        else:
            r, vacio = self._ver_dato(dato), False
            self.posicion.setEnabled(self.corte.currentIndex() > 0)
            k = self.instante.value() if r["tiempos"] is not None else 0
            if r["tiempos"] is not None:
                self.tiempo.setText(f"t = {r['tiempos'][k]:.5g}")
            campo, rango, corte = self.campo.currentData(), None, None
            if r["tiempos"] is not None and not self.rango_fijo.isChecked():
                rango = float(r["campos"][campo][k].min()), float(r["campos"][campo][k].max())
            if self.corte.currentIndex():
                corte = "xyz"[self.corte.currentIndex() - 1], min(max(self.posicion.value() / 100, 0.001), 0.999)
            self.vista.mostrar_resultado(
                r, campo, self._escala(r), k, self.bordes.isChecked(), corte, rango, encuadrar,
            )  # fmt: skip
        self._encuadrar = vacio  # el primer cuerpo se encuadra; después se respeta la cámara
        self._revisar_vigencia()

    def _escala(self, r):
        self.escala.setEnabled(self.deformar.isChecked())
        if r["clase"] == "termico" or not self.deformar.isChecked():
            return 0.0
        automatica = self.vista.escala_automatica(r)
        self.escala.setPlaceholderText(f"auto {automatica:.3g}")
        texto = self.escala.text().strip()
        try:
            v = float(texto) if texto else automatica
        except ValueError:
            v = math.inf
        if not math.isfinite(v) or abs(v) > 1e6 * max(automatica, 1e-300):
            self.estado.setText("La escala debe ser un número, no tan grande que la pieza se salga de la vista")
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
        if not dato or dato[0] == "resultado" or self.comandos.tipo != "solido":
            return
        if dato[0] == "malla" and k is not None:
            # La malla puede ser de antes de un cambio: se busca el mismo cuerpo en el modelo de ahora.
            nombre = self._escrito(self._ver_dato(dato)["modelo"]["cuerpos"][k])
            k = next((i for i, c in enumerate(self._modelo()["cuerpos"]) if self._escrito(c) == nombre), None)
        ks = elegidos if k is None or k in elegidos else [k]
        if ks:
            self._abrir_menu(ks, donde)

    def _menu_del_arbol(self, punto):
        ks = [k for i in self.arbol.selectedItems() for d, k in i.data(0, Qt.UserRole) or () if d == 3]
        if ks:
            self._abrir_menu(list(dict.fromkeys(ks)), self.arbol.viewport().mapToGlobal(punto))

    def _abrir_menu(self, ks, donde):
        if not self._vigente():
            self.estado.setText("El script cambió después de dibujar esta vista: presiona F5 y elige otra vez")
            return
        cuerpos = [self._modelo()["cuerpos"][k] for k in ks]
        escritos = [self._escrito(c) for c in cuerpos]
        menu = self.menu = QMenu(self)
        menu.addSection(", ".join(_nombre(c) for c in cuerpos[:3]) + (f" y {len(ks) - 3} más" if len(ks) > 3 else ""))
        este = "este sólido" if len(ks) == 1 else f"estos {len(ks)} sólidos"
        analisis = [self.apartado] if self.apartado != "geometria" else ["termico", "estructural"]
        for a in analisis:
            de = f" (análisis {APARTADOS[a].lower()})" if len(analisis) > 1 else ""
            menu.addAction(f"Mallar solo {este}{de}", lambda a=a: self.mallar_solidos(escritos, a))
        for a in analisis:
            hechos = {s for s, _ in guion.mallas_aparte(self.editor.codigo(), self.comandos.modelo, a)}
            if hechos & set(escritos):
                de = f" del análisis {APARTADOS[a].lower()}" if len(analisis) > 1 else ""
                menu.addAction(f"Quitar su malla{de}", lambda a=a: self.quitar_malla(escritos, a))
        if len(analisis) == 1:
            menu.addSeparator()
            con_nombre = all(c["variable"].isidentifier() for c in cuerpos)
            tamano = next(c for c in catalogo.SOLIDO if c.metodo == "refinar")
            menu.addAction("Tamaño de sus elementos...", lambda: self._abrir_comando(tamano, ks)).setEnabled(con_nombre)
            metodos = menu.addMenu("Método de malla")
            metodos.setEnabled(con_nombre)
            for c in catalogo.SOLIDO:
                # Los que piden un solo cuerpo no sirven para varios.
                if c.grupo == "Método de malla" and (len(ks) == 1 or any(x.tipo == "cuerpos" for x in c.campos)):
                    metodos.addAction(f"{c.titulo}...", lambda c=c: self._abrir_comando(c, ks))
        self.vista.senalar(ks)
        menu.aboutToHide.connect(lambda: self.vista.senalar([]))
        menu.popup(donde)

    def _escrito(self, cuerpo):
        """Cómo se escribe un cuerpo en el script, aunque no tenga variable propia."""
        return cuerpo["variable"] or f"{self.comandos.modelo}.cuerpos[{cuerpo['lugar']}]"

    def _abrir_comando(self, comando, ks):
        """Abre un formulario con esos cuerpos ya puestos."""
        self.lado.setCurrentWidget(self.comandos)
        self.comandos.elegir(comando)
        self._elegir_ids([(3, k) for k in ks])
        if comando.metodo == "refinar" and len(ks) == 1:
            self.comandos.entradas[0].setText(self._nombre_cuerpo(ks[0]))  # el cuerpo entero, no solo sus caras

    def mallar_solidos(self, escritos, apartado):
        """Escribe en el script la malla de esos sólidos, con los ajustes que hay hasta ahora, y la genera."""
        variable, codigo = self.comandos.modelo, self.editor.codigo()
        try:
            for s in escritos:
                codigo = guion.quitar_malla(codigo, s, variable, apartado)
            orden = f"{variable}.mallar({', '.join(escritos)})"
            codigo, linea = guion.insertar(codigo, orden, "modelo", variable, apartado)
        except ErrorModelo as e:
            self.estado.setText(str(e))
            return
        self.editor.poner(codigo, linea)
        self.poner_apartado(apartado)
        self.ejecutar("solidos", apartado)

    def quitar_malla(self, escritos, apartado):
        """Quita del script la malla de esos sólidos; la de los demás se queda."""
        variable, codigo = self.comandos.modelo, self.editor.codigo()
        for s in escritos:
            codigo = guion.quitar_malla(codigo, s, variable, apartado)
        self.editor.poner(codigo)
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

    def _ver_geometria(self):
        for k in range(self.que.count()):
            if list(self.que.itemData(k))[:2] == ["geometria", self._cual]:
                self.que.setCurrentIndex(k)

    def _selecciono(self):
        """Convierte lo elegido en la vista en una selección del script."""
        if not self._vigente():
            self.vista.elegir([])
            self.estado.setText("El script cambió después de dibujar esta vista: presiona F5 y elige otra vez")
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
            cuerpos = [m["cuerpos"][k] for _, k in elegidos]
            self.comandos.poner_cuerpos([c["variable"] for c in cuerpos if c["variable"].isidentifier()])
            nombres = ", ".join(self._nombre_cuerpo(k) for _, k in elegidos)
            falta = "" if all(c["variable"].isidentifier() for c in cuerpos) else "   Sin variable propia en el script"
            self.estado.setText(f"{nombres}   (volumen {sum(c['volumen'] for c in cuerpos):.5g}){falta}")
            return
        textos = [m["expresiones"].get(x) for x in elegidos] if m else []
        if None in textos:
            self.estado.setText("Esa zona no se distingue de otra con un filtro; elígela con el script")
            textos = [t for t in textos if t]
        texto = " + ".join(textos)
        self.comandos.poner_seleccion(texto)
        if texto:
            medida = sum(m["medidas"].get(x, 0) for x in elegidos)
            nombre = {2: "área", 1: "longitud"}.get(elegidos[0][0])
            fija = "   Depende de coordenadas fijas: revísala si cambias medidas." if "cerca=" in texto else ""
            self.estado.setText(texto + (f"   ({nombre} {medida:.5g})" if nombre else "") + fija)

    def _contar_seleccion(self):
        """Escribe en Mensajes qué se eligió y qué se quitó."""
        ahora, antes = list(self.vista.seleccion), self._avisados
        self._avisados = ahora
        if antes and not ahora:
            self._renglon("◆ Selección vacía")
            return
        nuevos, quitados = [x for x in ahora if x not in antes], [x for x in antes if x not in ahora]
        for lista, uno in ((quitados, "fuera de la selección"), (nuevos, "en la selección")):
            for x in lista[:10]:
                self._renglon(f"◆ {self._describir(x)}: {uno}")
            if len(lista) > 10:
                self._renglon(f"◆ y {len(lista) - 10} más: {uno}")

    def _describir(self, x):
        (dim, i), m = x, self._modelo()
        if dim == 3:
            c = m["cuerpos"][i]
            material = f", {c['material']}" if c["material"] else ""
            return f"Cuerpo {self._nombre_cuerpo(i)} (volumen {c['volumen']:.5g}{material})"
        nombre = {2: "área", 1: "longitud"}.get(dim)
        if nombre:
            datos = [f"{nombre} {m['medidas'].get(x, 0):.5g}"]
        else:
            datos = ["en " + ", ".join(f"{v:.5g}" for v in m["vertices"][i])]
        if dim == 2:
            de = [self._nombre_cuerpo(k) for k in self.vista.cuerpos_de(i)]
            datos.append(("entre " if len(de) > 1 else "de ") + " y ".join(de))
        return f"{UNO[dim]} {m['expresiones'].get(x, i)} ({', '.join(datos)})"


def _probar(app, v, archivo, imagen):
    """Abre y resuelve un modelo, guarda la imagen de la ventana y sale. Comprueba el programa instalado."""
    informe = Path(imagen).with_suffix(".txt")
    if not Path(archivo).is_file():
        informe.write_text(f"no existe {archivo}", encoding="utf-8")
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
    v.ejecutar("resolver")
    esperar()
    guardada = v.grab().save(imagen)
    vista = v.vista.screenshot(str(Path(imagen).with_suffix(".vista.png")))
    # Una vista que no se dibujó tiene un solo color o muy pocos.
    dibujada = len(np.unique(vista.reshape(-1, vista.shape[-1]), axis=0)) > 50
    bien = bool(v.escena["resultados"]) and not v.escena["error"] and not v.fallos and guardada and dibujada
    if not bien:
        informe.write_text(
            f"{v.estado.text()}\n{v.mensajes.toPlainText()}\nimagen guardada: {guardada}, vista dibujada: {dibujada}",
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
    QApplication.setOrganizationName("estructural")
    QApplication.setApplicationName("estructural")
    if os.name == "nt":
        # Sin esto, la barra de tareas agrupa la ventana con Python y muestra su icono.
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MyonX")
    app = QApplication.instance() or QApplication(argv[:1])
    app.setWindowIcon(QIcon(str(_recursos() / "recursos" / "logo.ico")))
    if not _opengl_sirve():
        # Sin esto, VTK cierra el programa de golpe. El OpenGL por software de Qt tampoco alcanza.
        texto = (
            "La vista 3D necesita OpenGL 3.2 o posterior y este equipo no lo ofrece. Instala el controlador de la "
            "tarjeta gráfica desde la página del fabricante. Si usas un escritorio remoto, abre el programa en la "
            "computadora misma.\n\nMientras tanto puedes resolver modelos en una consola con estructural.exe, que está "
            "en la carpeta del programa."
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
