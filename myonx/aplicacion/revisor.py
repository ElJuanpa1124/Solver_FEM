"""Revisión de lo que encuentra una búsqueda: se eligen los hallazgos y se confirma la operación."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from ..errores import ModelError


def ordenes(accion, hallazgos, elegidos, modelo):
    """Las líneas del script que aplican `accion` a los hallazgos elegidos (sus posiciones en la lista)."""
    return {"bond": _unir, "imprint": _imprimir, "subtract": _restar, "close": _cerrar, "fill": _rellenar}[accion](
        hallazgos, sorted(elegidos), modelo
    )


def _unir(hallazgos, elegidos, m):
    grupos = []
    for k in elegidos:
        cuerpos = list(hallazgos[k]["cuerpos"])
        tocan = [g for g in grupos if set(g) & set(cuerpos)]
        grupos = [g for g in grupos if g not in tocan] + [list(dict.fromkeys(sum(tocan, []) + cuerpos))]
    for k, h in enumerate(hallazgos):
        if k not in elegidos and any(set(h["cuerpos"]) <= set(g) for g in grupos):
            raise ModelError(
                f"{' and '.join(h['cuerpos'])} also touch each other, and bonding the others would join them too. "
                "Select that contact as well, or leave out another one of the group"
            )
    return [f"{m}.bond({', '.join(g)})" for g in grupos]


def _imprimir(hallazgos, elegidos, m):
    return [f"{m}.imprint({', '.join(hallazgos[k]['cuerpos'])})" for k in elegidos]


def _restar(hallazgos, elegidos, m):
    """El cuerpo mayor pierde lo que ocupa el menor. De dos iguales, sobra el segundo."""
    borrados = list(dict.fromkeys(hallazgos[k]["cuerpos"][1] for k in elegidos if hallazgos[k]["clase"] == "duplicate"))
    lineas = [f"{m}.delete({', '.join(borrados)})"] if borrados else []
    for k in elegidos:
        h = hallazgos[k]
        if h["clase"] != "duplicate" and not set(h["cuerpos"]) & set(borrados):
            menor, mayor = _por_volumen(h)
            lineas.append(f"{m}.subtract({mayor}, {menor}, keep=True)")
    return lineas


def _cerrar(hallazgos, elegidos, m):
    lineas = []
    for k in elegidos:
        menor, mayor = _por_volumen(hallazgos[k])
        lineas.append(f"{m}.close_gap({mayor}, {menor})")
    return lineas


def _rellenar(hallazgos, elegidos, m):
    de = {}
    for k in elegidos:
        h = hallazgos[k]
        if None in h["caras"]:
            raise ModelError(f"no filter distinguishes the faces of {h['texto']}; select them in the script")
        de.setdefault(h["cuerpos"][0], []).extend(h["caras"])
    return [f"{m}.remove_faces({c}, {' + '.join(caras)})" for c, caras in de.items()]


def _por_volumen(h):
    return [c for _, _, c in sorted((v, -k, c) for k, (v, c) in enumerate(zip(h["volumenes"], h["cuerpos"])))]


class PanelRevision(QWidget):
    """Lista de lo encontrado, con casillas, y el botón que confirma la operación."""

    cambio = Signal()  # lo que está marcado
    confirmar = Signal()
    cancelar = Signal()

    def __init__(self):
        super().__init__()
        self.titulo = QLabel()
        self.titulo.setStyleSheet("font-weight: bold; font-size: 11pt;")
        self.titulo.setWordWrap(True)
        self.ayuda = QLabel()
        self.ayuda.setWordWrap(True)
        self.lista = QListWidget()
        self.lista.setSelectionMode(QAbstractItemView.NoSelection)
        self.lista.setWordWrap(True)
        self.lista.itemChanged.connect(self._marco)
        self.todos, self.ninguno = QPushButton("Select all"), QPushButton("Clear")
        self.todos.setToolTip("Select everything that was found")
        self.ninguno.setToolTip("Leave nothing selected")
        self.todos.clicked.connect(lambda: self.poner(range(self.lista.count())))
        self.ninguno.clicked.connect(lambda: self.poner(()))
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #d64545;")
        self.boton, self.cerrar = QPushButton(), QPushButton()
        self.boton.setStyleSheet("font-weight: bold;")
        self.boton.setToolTip("Write the operation in the script and apply it to what is selected")
        self.cerrar.setToolTip("Leave without changing the model")
        self.boton.clicked.connect(self.confirmar)
        self.cerrar.clicked.connect(self.cancelar)
        c = QVBoxLayout(self)
        c.setContentsMargins(6, 6, 6, 6)
        c.addWidget(self.titulo)
        c.addWidget(self.ayuda)
        c.addWidget(self.lista, 1)
        for fila in ((self.todos, self.ninguno), (self.boton, self.cerrar)):
            h = QHBoxLayout()
            for b in fila:
                h.addWidget(b)
            if self.boton in fila:
                c.addWidget(self.error)
            c.addLayout(h)

    def abrir(self, titulo, hallazgos, confirma):
        """`confirma` es el texto del botón; vacío si solo se muestra lo encontrado."""
        self.confirma = confirma
        self.titulo.setText(f"{titulo}: {len(hallazgos)} found")
        self.ayuda.setText(
            "Click what you want in the 3D view or in the list: pink is found, green is selected. Then confirm."
            if confirma else "Click one in the 3D view or in the list to highlight it in green."
        )  # fmt: skip
        self.lista.blockSignals(True)
        self.lista.clear()
        for h in hallazgos:
            i = QListWidgetItem(h["texto"])
            i.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            i.setCheckState(Qt.Unchecked)
            self.lista.addItem(i)
        self.lista.blockSignals(False)
        self.boton.setVisible(bool(confirma))
        self.cerrar.setText("Cancel" if confirma else "Close")
        self._marco()

    def elegidos(self):
        return {k for k in range(self.lista.count()) if self.lista.item(k).checkState() == Qt.Checked}

    def poner(self, ks):
        ks = set(ks)
        self.lista.blockSignals(True)
        for k in range(self.lista.count()):
            self.lista.item(k).setCheckState(Qt.Checked if k in ks else Qt.Unchecked)
        self.lista.blockSignals(False)
        self._marco()

    def alternar(self, k):
        self.poner(self.elegidos() ^ {k})
        self.lista.scrollToItem(self.lista.item(k))

    def _marco(self, *_):
        n = len(self.elegidos())
        self.boton.setText(f"{self.confirma} ({n})")
        self.boton.setEnabled(n > 0)
        self.avisar("")
        self.cambio.emit()

    def avisar(self, texto):
        self.error.setText(texto)
        self.error.setVisible(bool(texto))
