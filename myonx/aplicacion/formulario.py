"""Formularios de los comandos: cada uno termina en una línea del script."""

from __future__ import annotations

import ast
import html
from pathlib import Path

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

from ..archivos import PROPIEDADES, leer_propiedad, plantilla
from ..errores import ModelError
from . import catalogo
from .curva import VentanaCurva
from .guion import leer_material, nombre_libre, temperatura_actual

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
    """Una propiedad de un material: un valor constante o un archivo con sus valores por temperatura."""

    CONSTANTE, ARCHIVO = "Constant", "From file"

    def __init__(self, campo, dueno):
        super().__init__()
        self.clave, self.dueno, self.titulo = campo.clave, dueno, campo.etiqueta
        self.modo = QComboBox()
        self.modo.addItems([self.CONSTANTE, self.ARCHIVO])
        self.modo.setToolTip(
            "Constant: one value for every temperature. From file: the values at several temperatures, read from a text file"
        )
        self.entrada = QLineEdit(campo.defecto)
        self.entrada.returnPressed.connect(dueno._agregar)
        self.buscar = _boton("Browse", "Choose the text file with the points of this property", self._buscar)
        self.ver = _boton("Plot", "Show the curve read from the file, as the solver interpolates it", self._ver)
        self.muestra = _boton(
            "Template", f"Save an example file with the header {PROPIEDADES[self.clave][0]}, ready to edit", self._plantilla
        )
        self.botones = QWidget()
        h = QHBoxLayout(self.botones)
        for b in (self.buscar, self.ver, self.muestra):
            h.addWidget(b)
        fila = QHBoxLayout()
        fila.addWidget(self.modo)
        fila.addWidget(self.entrada, 1)
        c = QVBoxLayout(self)
        c.addLayout(fila)
        c.addWidget(self.botones)
        for x in (h, fila, c):
            x.setContentsMargins(0, 0, 0, 0)
            x.setSpacing(3)
        self._valores = {self.CONSTANTE: campo.defecto, self.ARCHIVO: ""}
        self._modo = self.CONSTANTE
        self.modo.currentTextChanged.connect(self._cambio_modo)
        self._cambio_modo(self.CONSTANTE)

    def _cambio_modo(self, modo):
        self._valores[self._modo] = self.entrada.text()
        self._modo = modo
        self.entrada.setText(self._valores[modo])
        de_archivo = modo == self.ARCHIVO
        self.botones.setVisible(de_archivo)
        self.entrada.setPlaceholderText("File with temperature, value" if de_archivo else "Not defined")

    def text(self):
        v = self.entrada.text().strip()
        return catalogo.entre_comillas(v) if v and self._modo == self.ARCHIVO else v

    def poner(self, texto):
        """`texto` es como está en el script: un archivo va entre comillas."""
        try:
            ruta = ast.literal_eval(texto) if texto else None
        except (ValueError, SyntaxError):
            ruta = None
        es_archivo = isinstance(ruta, str)
        self.modo.setCurrentText(self.ARCHIVO if es_archivo else self.CONSTANTE)
        self.entrada.setText(ruta if es_archivo else texto)
        self.entrada.setCursorPosition(0)  # de una tabla larga se ve el principio

    def _buscar(self):
        a, _ = QFileDialog.getOpenFileName(
            self, self.titulo, str(self.dueno.carpeta()), "Property files (*.csv *.txt *.dat);;All files (*)"
        )
        if a:
            self.entrada.setText(self.dueno.relativa(a))
            self._leer()

    def _leer(self):
        """La curva del archivo, o None después de mostrar por qué no se puede leer."""
        try:
            if not self.entrada.text().strip():
                raise ModelError(f"{self.titulo}: choose a file first")
            curva = leer_propiedad(Path(self.dueno.carpeta()) / self.entrada.text().strip(), self.clave)
        except ModelError as e:
            self.dueno.avisar(str(e))
            return None
        self.dueno.avisar("")
        return curva

    def _ver(self):
        curva = self._leer()
        if curva:
            self.ventana = VentanaCurva(self.window(), curva, Path(self.entrada.text()).name)
            self.ventana.show()

    def _plantilla(self):
        a, _ = QFileDialog.getSaveFileName(
            self, "Save template", str(Path(self.dueno.carpeta()) / f"{PROPIEDADES[self.clave][0].lower()}.csv"),
            "Property files (*.csv *.txt)",
        )  # fmt: skip
        if a:
            try:
                Path(a).write_text(plantilla(self.clave), encoding="utf-8")
            except OSError as e:
                self.dueno.avisar(f"Could not save: {e.strerror or e}")
                return
            self.entrada.setText(self.dueno.relativa(a))


def _boton(texto, ayuda, f):
    b = QPushButton(texto)
    b.setToolTip(ayuda)
    b.clicked.connect(lambda *_: f())
    return b


class Comandos(QWidget):
    """Lista de comandos y formulario del comando elegido."""

    agregar = Signal(str, str)  # línea del script y lugar
    pide_seleccion = Signal(str)  # cuerpos, caras, aristas, puntos o zona; vacío si no hace falta

    def __init__(self):
        super().__init__()
        self.escena, self.codigo, self.modelo, self.tipo, self.apartado = {}, "", "m", None, "geometria"
        self.comando, self.entradas = None, []
        self.termicos = []  # cómo se escribe cada resultado térmico del script
        self.carpeta = Path.home  # dónde se buscan los archivos
        self.relativa = str  # cómo se escribe en el script la ruta de un archivo
        self._de_la_vista = ""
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
        self.nota.setStyleSheet("color: #5d6875;")
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #b3261e;")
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
            modos = [e.modo.currentText() if isinstance(e, _Propiedad) else None for e in self.entradas]
            cargado, aviso = self._cargado, self.error.text() if not self.error.isHidden() else ""
            self.elegir(self.comando)
            self._cargado = cargado
            self.avisar(aviso)
            for e, t, modo in zip(self.entradas, textos, modos):
                if isinstance(e, QLineEdit):
                    e.setText(t)
                elif isinstance(e, _Cuerpos):
                    for x in e.casillas:
                        x.setChecked(x.text() in t.split(", "))
                elif isinstance(e, _Propiedad):
                    e.poner(t)
                    e.modo.setCurrentText(modo)
                elif t:
                    e.setCurrentText(t)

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
        self.comando, self.entradas = comando, []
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
                    e.setCurrentText(c.defecto)
                if c.tipo == "termico":
                    e.setCurrentIndex(e.count() - 1)
                    e.lineEdit().setPlaceholderText("No thermal analysis in the script yet")
                elif c.tipo == "nombre_material":
                    e.activated.connect(lambda _, e=e: self.cargar_material(e.currentText()))
                    e.lineEdit().editingFinished.connect(lambda e=e: self._escribio_material(e.currentText()))
            elif c.tipo == "propiedad":
                fila = e = _Propiedad(c, self)
            elif c.tipo == "bodies":
                fila = e = _Cuerpos(self._opciones(self.escena, "body"))
            elif c.tipo in SELECCION:
                pide = c.tipo
                e.setPlaceholderText("Click in the 3D view")
            elif c.tipo in ("file", "resultados"):
                fila = QWidget()
                h = QHBoxLayout(fila)
                h.setContentsMargins(0, 0, 0, 0)
                b = _boton("Browse", "Choose the file on this computer", lambda e=e, t=c.tipo: self._buscar(e, t))
                h.addWidget(e, 1)
                h.addWidget(b)
            elif c.opcional:
                e.setPlaceholderText("Optional")
            if isinstance(e, QLineEdit):
                e.returnPressed.connect(self._agregar)
            f.addRow(c.etiqueta, fila)
            ayuda = _doblar(c.ayuda or AYUDA_TIPOS.get(c.tipo, "") or comando.nota)
            f.labelForField(fila).setToolTip(ayuda)
            (e.entrada if isinstance(e, _Propiedad) else e).setToolTip(ayuda)
            self.entradas.append(e)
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
        self.boton.setText(texto)
        self.boton.setToolTip(ayuda)
        if not pide and any(c.tipo in ("body", "bodies") for c in (comando.campos if comando else ())):
            pide = "bodies"
        self._cargado = "", None
        if comando and comando.lugar == "material":
            self._escribio_material(self.entradas[0].currentText())
        self.pide_seleccion.emit(pide)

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
        self._cargado = nombre, datos
        for c, e in zip(self.comando.campos, self.entradas):
            texto = "" if datos is None else datos.get(c.clave, "0.3" if c.clave == "nu" else "")
            if isinstance(e, _Propiedad):
                e.poner(texto)
            elif c.clave:
                e.setText(texto)
        self.avisar(f"{nombre} is not defined in a simple line of the script; edit it there" if datos is None else "")
        return datos is not None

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
            return True
        datos = leer_material(self.codigo, self.modelo, nombre)
        if datos is not None and self._cargado == (nombre, datos):
            return True
        if self.cargar_material(nombre):
            self.avisar(f"{nombre} already exists. These are its current properties: change them and press the button again")
        return False

    def poner_seleccion(self, texto):
        """Escribe la selección de la vista en el campo que la espera."""
        for c, e in zip(self.comando.campos if self.comando else (), self.entradas):
            if c.tipo in SELECCION:
                e.setText(texto)
                self._de_la_vista = texto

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
        if self._de_la_vista:
            for c, e in zip(self.comando.campos if self.comando else (), self.entradas):
                if c.tipo in SELECCION and e.text() == self._de_la_vista:
                    e.setText("")
        self._de_la_vista = ""

    def _agregar(self):
        k = self.comando
        if k.lugar == "material" and not self._revisar_material():
            return
        try:
            variable = nombre_libre(self.codigo, k.base) if k.base else ""
            orden = catalogo.escribir(k, [self._texto(e) for e in self.entradas], self.modelo, variable)
        except ModelError as e:
            self.avisar(str(e))
            return
        self.avisar("")
        self.agregar.emit(orden, k.lugar)
        if k.lugar == "material" and self.comando is k:
            nombre = self.entradas[0].currentText().strip()
            self._cargado = nombre, leer_material(self.codigo, self.modelo, nombre)
        self.poner_seleccion("")
