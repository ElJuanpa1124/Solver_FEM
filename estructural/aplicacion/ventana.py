"""Ventana principal: comandos, vista 3D, script y mensajes."""

from __future__ import annotations

import math
import os
import pickle
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QElapsedTimer, QEventLoop, QProcess, QProcessEnvironment, QSettings, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QOffscreenSurface, QOpenGLContext, QSurfaceFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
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
from . import guion
from .editor import Editor
from .formulario import Comandos
from .vista import DIMENSION, NOMBRES, NOMBRES_BARRAS, Vista

TITULO = "Análisis estructural"
ORDEN = {"geometria": "Geometría", "malla": "Malla", "resolver": "Resolver"}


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


class Ventana(QMainWindow):
    def __init__(self):
        super().__init__()
        self.archivo = None  # ruta del script guardado
        self.escena = {"modelos": [], "resultados": []}
        self._encuadrar = True
        self._temporal = tempfile.TemporaryDirectory(prefix="estructural-", ignore_cleanup_errors=True)
        self._proceso, self._modo, self._pendiente = None, None, None
        self.fallos = 0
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
        self.arbol.itemClicked.connect(self._clic_modelo)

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
        self.seleccionar.addItems(["Caras", "Aristas", "Puntos"])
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
        lado = QTabWidget()
        lado.addTab(self.comandos, "Comandos")
        lado.addTab(self.arbol, "Modelo")
        lado.addTab(self.tabla, "Parámetros")
        for nombre, w, area, ancho in (
            ("Modelado", lado, Qt.LeftDockWidgetArea, 260),
            ("Script", self.editor, Qt.RightDockWidgetArea, 260),
            ("Mensajes", self.mensajes, Qt.BottomDockWidgetArea, 0),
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
        self.calcular = [
            accion(m, "Geometría", "F5", lambda: self.ejecutar("geometria"), True),
            accion(m, "Malla", "F6", lambda: self.ejecutar("malla"), True),
            accion(m, "Resolver", "F7", lambda: self.ejecutar("resolver"), True),
        ]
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
            f"Análisis estructural y térmico, versión {__version__}.\n\n"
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
        return self._codigo_escena is None or self._codigo_escena == self.editor.codigo()

    def _revisar_vigencia(self):
        self.aviso.setVisible(not self._vigente() and self._proceso is None)

    def _cambio_parametro(self, fila, columna):
        p, texto = self._parametros[fila], self.tabla.item(fila, 1).text().strip()
        if not guion.es_numero(texto):
            self.estado.setText(f"{p.nombre} debe ser un número")
            self._cambio_texto()
        elif texto != p.texto:
            self.editor.poner(guion.cambiar_parametro(self.editor.codigo(), p, texto))
            self.ejecutar("geometria")

    def _agregar(self, orden, lugar):
        try:
            codigo, linea = guion.insertar(self.editor.codigo(), orden, lugar, self.comandos.modelo)
        except ErrorModelo as e:
            self.estado.setText(str(e))
            return
        self.editor.poner(codigo, linea)
        self.vista.elegir([])
        self.ejecutar("resolver" if lugar == "final" else "geometria")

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

    # ---- ejecución --------------------------------------------------------------------------
    def ejecutar(self, modo):
        if self._proceso is not None:
            # Termina el cálculo anterior y empieza este al recibir su aviso.
            self._pendiente = modo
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
        p.readyRead.connect(lambda: self._escribir(bytes(p.readAll()).decode("utf-8", "replace")))
        p.finished.connect(lambda codigo, estado: self._termino(p, salida))
        p.errorOccurred.connect(lambda e: self._no_arranco(p, e))
        self._proceso, self._modo = p, modo
        self.editor.marcar_error(None)
        self.mensajes.clear()
        self._ocupado(True)
        self.estado.setText(f"{ORDEN[modo]}: calculando...")
        p.start(programa, [*argumentos, "--trabajador", modo, str(copia), str(salida), str(original)])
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
            self._escribir(f"No se pudo iniciar el cálculo: {p.errorString()}\n")

    def _escribir(self, texto):
        c = self.mensajes.textCursor()
        c.movePosition(c.MoveOperation.End)
        c.insertText(texto.replace("\r\n", "\n"))
        self.mensajes.ensureCursorVisible()

    def _termino(self, p, salida):
        modo, self._proceso = self._modo, None
        self._ocupado(False)
        p.deleteLater()
        if self._pendiente:
            modo, self._pendiente = self._pendiente, None
            self.ejecutar(modo)
            return
        try:
            with open(salida, "rb") as f:
                escena = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            self.estado.setText("Detenido" if p.property("parado") else "El cálculo se cerró por un fallo; revisa los mensajes")
            return
        self._recibir(escena, modo)

    def _recibir(self, escena, modo):
        error = escena["error"]
        if error:
            self.editor.marcar_error(error["linea"])
            self.estado.setText(error["texto"].split("\n")[0])
        elif modo == "resolver" and not escena["resultados"]:
            self.estado.setText("El script no tiene ningún cálculo: agrega uno del grupo Resolver")
        else:
            self.estado.setText(f"{ORDEN[modo]}: listo")
        if error and not escena["modelos"]:
            return  # se queda la vista anterior
        for r in escena["resultados"]:
            if r["resumen"] not in self.mensajes.toPlainText():
                self._escribir(f"\n{r['titulo']}\n{r['resumen']}\n")
        self.escena, self._codigo_escena = escena, self._codigo_corrida
        self._cual = 0
        self.vista.seleccion = []
        self.comandos.olvidar_seleccion()
        self._revisar_vigencia()
        self._llenar_modelo()
        self._poner_comandos()
        opciones, varios = [], len(escena["modelos"]) > 1
        for k, m in enumerate(escena["modelos"]):
            de = f" de {m['variable'] or k + 1}" if varios else ""
            opciones.append((("Geometría" if m["tipo"] == "solido" else "Estructura") + de, "geometria", k))
            if m.get("malla"):
                opciones.append((f"Malla{de}", "malla", k))
        opciones += [(f"Resultado: {r['titulo']}", "resultado", i) for i, r in enumerate(escena["resultados"])]
        self.que.blockSignals(True)
        self.que.clear()
        for texto, *dato in opciones:
            self.que.addItem(texto, dato)
        malla = next((k for k, o in enumerate(opciones) if o[1] == "malla"), 0)
        ver = {"geometria": 0, "malla": malla, "resolver": len(opciones) - 1}[modo]
        self.que.setCurrentIndex(0 if error else ver)
        self.que.blockSignals(False)
        self._ver()

    # ---- vista --------------------------------------------------------------------------------
    def _llenar_modelo(self):
        self.arbol.clear()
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
            rama("Cuerpos", [(f"{c['variable'] or c['nombre']}  (volumen {c['volumen']:.5g})", None) for c in m["cuerpos"]])
            rama("Materiales", [(n, None) for n in m["materiales"]])
            rama("Apoyos y cargas", [
                (f"{k['titulo']}: {k['zona']}", [(k["dim"], i) for i in k["ids"]]) for k in m["marcas"]
            ])  # fmt: skip
            if m.get("malla"):
                q = m["calidad"]
                rama("Malla", [
                    (f"{q['elementos']} elementos, {len(m['malla']['puntos'])} nodos", None),
                    (f"Calidad mínima {q['minima']:.2f}, media {q['media']:.2f}", None),
                ])  # fmt: skip
        else:
            rama("Estructura", [(f"{len(m['puntos'])} nodos", None), (f"{len(m['elementos'])} elementos", None)])
            rama("Materiales", [(n, None) for n in m["materiales"]])
            rama("Secciones", [(n, None) for n in m["secciones"]])

    def _clic_modelo(self, item, *_):
        ids = item.data(0, Qt.UserRole)
        if ids:
            self._ver_geometria()
            self.vista.elegir([tuple(x) for x in ids])

    def _mostrar(self, grupo, si):
        for w in grupo:
            w.setVisible(si)

    def _ver(self, *_):
        dato = self.que.currentData()
        clase, i = dato if dato else (None, None)
        if clase in ("geometria", "malla") and i != self._cual:
            self._cual = i
            self.comandos.olvidar_seleccion()
            self._llenar_modelo()
            self._poner_comandos()
        r = self.escena["resultados"][i] if clase == "resultado" else None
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
            k = self.campo.findData(anterior)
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
            return
        clase, i = dato
        encuadrar = self._encuadrar
        if clase == "geometria":
            self.vista.mostrar_geometria(m, encuadrar)
            vacio = not len(m["puntos"])
        elif clase == "malla":
            self.vista.mostrar_malla(m["malla"], encuadrar)
            vacio = False
        else:
            r, vacio = self.escena["resultados"][i], False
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
            if list(self.que.itemData(k)) == ["geometria", self._cual]:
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
    app = QApplication.instance() or QApplication(argv[:1])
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
    v = Ventana()
    sys.excepthook = v.fallo
    if argv[1:2] == ["--probar"]:
        return _probar(app, v, *argv[2:4])
    if len(argv) > 1 and Path(argv[1]).is_file():
        v.abrir(argv[1])
    v.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
