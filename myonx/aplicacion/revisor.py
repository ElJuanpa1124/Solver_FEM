"""Revisión de lo que encuentra una búsqueda: se eligen los hallazgos y se confirma la operación."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from ..errores import ModelError


def ordenes(accion, dato, elegidos, modelo):
    """Las líneas del script que aplican `accion` a los hallazgos elegidos (sus posiciones en la lista)."""
    hacer = {"bond": _unir, "imprint": _imprimir, "subtract": _restar, "close": _cerrar, "fill": _rellenar}[accion]
    return hacer(dato, [(k, dato["hallazgos"][k]) for k in sorted(elegidos)], modelo)


def _grupos(parejas):
    """Junta las parejas que tienen algún cuerpo en común."""
    grupos = []
    for p in parejas:
        tocan = [g for g in grupos if set(g) & set(p)]
        grupos = [g for g in grupos if g not in tocan] + [list(dict.fromkeys([*sum(tocan, []), *p]))]
    return grupos


def _unir(dato, elegidos, m):
    marcados = {k for k, _ in elegidos}
    pedidos = list(dict.fromkeys(c for _, h in elegidos for c in h["cuerpos"]))
    lineas = []
    # Lo ya unido cuenta: al unir una pieza se vuelve a armar todo su grupo.
    for g in _grupos([h["cuerpos"] for _, h in elegidos] + dato["uniones"]):
        propios = [c for c in pedidos if c in g]
        if not propios:
            continue
        for a, b in dato["encimados"]:
            if {a, b} <= set(g):
                raise ModelError(f"{a} and {b} overlap, so they cannot be in the same bonded group. Use Interference first")
        for k, h in enumerate(dato["hallazgos"]):
            if k not in marcados and set(h["cuerpos"]) <= set(g):
                raise ModelError(
                    f"{' and '.join(h['cuerpos'])} also touch each other, and this would join them too. "
                    "Select that contact as well, or leave out another one of the group"
                )
        lineas.append(f"{m}.bond({', '.join(propios)})")
    return lineas


def _imprimir(dato, elegidos, m):
    return [f"{m}.imprint({', '.join(h['cuerpos'])})" for _, h in elegidos]


def _restar(dato, elegidos, m):
    """El cuerpo mayor pierde lo que ocupa el menor. De dos iguales, sobra el segundo."""
    borrados = list(dict.fromkeys(h["cuerpos"][1] for _, h in elegidos if h["clase"] == "duplicate"))
    lineas = [f"{m}.delete({', '.join(borrados)})"] if borrados else []
    for _, h in elegidos:
        if h["clase"] != "duplicate" and not set(h["cuerpos"]) & set(borrados):
            (_, _, menor), (_, _, mayor) = sorted((v, -k, c) for k, (v, c) in enumerate(zip(h["volumenes"], h["cuerpos"])))
            lineas.append(f"{m}.subtract({mayor}, {menor}, keep=True)")
    return lineas


def _cerrar(dato, elegidos, m):
    """El grupo unido más grande se queda fijo y los demás se le acercan, del más próximo al más lejano."""
    volumen = {c: v for h in dato["hallazgos"] for c, v in zip(h["cuerpos"], h["volumenes"])}
    rigidos = _grupos([[c] for c in volumen] + dato["uniones"])
    de = {c: k for k, g in enumerate(rigidos) for c in g}
    peso = [sum(volumen.get(c, 0) for c in g) for g in rigidos]
    faltan = [h["cuerpos"] for _, h in elegidos]
    lineas, colocados = [], set()
    while faltan:
        unidos = [(a, b) if de[a] in colocados else (b, a) for a, b in faltan if {de[a], de[b]} & colocados]
        if not unidos:
            colocados.add(max((de[c] for p in faltan for c in p), key=lambda k: (peso[k], -k)))
            continue
        fijo, movil = unidos[0]
        if de[movil] in colocados:
            raise ModelError(
                f"the gap between {fijo} and {movil} cannot be closed together with the others: one of them would have to "
                "move twice. Leave one gap of that group out"
            )
        lineas.append(f"{m}.close_gap({fijo}, {movil})")
        colocados.add(de[movil])
        faltan = [p for p in faltan if set(p) != {fijo, movil}]
    return lineas


def _rellenar(dato, elegidos, m):
    """Primero los agujeros chicos: cerrarlos puede ser necesario para cerrar uno grande que cruzan."""
    return [
        f"{m}.remove_faces({h['cuerpos'][0]}, {' + '.join(h['caras'])})" for _, h in sorted(elegidos, key=lambda x: x[1]["valor"])
    ]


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
            i = QListWidgetItem(h["texto"] + (f" ({h['problema']})" if h["problema"] else ""))
            i.setFlags(Qt.NoItemFlags if h["problema"] else Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            if not h["problema"]:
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
            if self.lista.item(k).flags() & Qt.ItemIsUserCheckable:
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
