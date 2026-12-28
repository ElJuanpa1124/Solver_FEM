"""Ventana con la curva de una propiedad según la temperatura, tal como la usa el programa."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..archivos import PROPIEDADES

TINTA, GRIS, REJILLA, LINEA = QColor("#20262d"), QColor("#5d6875"), QColor("#e4e8ec"), QColor("#2f6fb5")


def marcas(a, b, cuantas=6):
    """Valores redondos entre a y b para los ejes."""
    paso = 10 ** math.floor(math.log10((b - a) / cuantas))
    paso *= next(k for k in (1, 2, 5, 10) if (b - a) / (paso * k) <= cuantas)
    return [k * paso for k in range(math.ceil(a / paso - 1e-9), math.floor(b / paso + 1e-9) + 1)]


class Grafica(QWidget):
    """Puntos del archivo, la interpolación lineal entre ellos y el valor constante fuera del intervalo."""

    def __init__(self, curva):
        super().__init__()
        self.curva = curva
        self.setMinimumSize(420, 300)
        self.setMouseTracking(True)
        self._raton = None
        T, y = np.array(curva.T), np.array(curva.y)
        margen = 0.08 * (np.ptp(T) or max(abs(T[0]), 1.0))
        self._x = float(T[0] - margen), float(T[-1] + margen)
        alto = 0.12 * (np.ptp(y) or max(abs(y[0]), 1e-300))
        self._y = float(y.min() - alto), float(y.max() + alto)

    def _marco(self):
        return QRectF(78, 14, max(self.width() - 96, 10), max(self.height() - 66, 10))

    def _lugar(self, T, y):
        m, (a, b), (c, d) = self._marco(), self._x, self._y
        return QPointF(m.left() + (T - a) / (b - a) * m.width(), m.bottom() - (y - c) / (d - c) * m.height())

    def mouseMoveEvent(self, e):
        self._raton = e.position()
        self.update()

    def leaveEvent(self, _):
        self._raton = None
        self.update()

    def paintEvent(self, _):
        c, m = self.curva, self._marco()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), Qt.white)
        ut, uy = c.unidades
        for v in marcas(*self._x):
            x = self._lugar(v, 0).x()
            p.setPen(REJILLA)
            p.drawLine(QPointF(x, m.top()), QPointF(x, m.bottom()))
            p.setPen(GRIS)
            p.drawText(QRectF(x - 40, m.bottom() + 4, 80, 18), Qt.AlignCenter, f"{v:g}")
        for v in marcas(*self._y):
            y = self._lugar(0, v).y()
            p.setPen(REJILLA)
            p.drawLine(QPointF(m.left(), y), QPointF(m.right(), y))
            p.setPen(GRIS)
            p.drawText(QRectF(0, y - 9, m.left() - 6, 18), Qt.AlignRight | Qt.AlignVCenter, f"{v:.4g}")
        p.setPen(TINTA)
        titulo = PROPIEDADES[c.propiedad][1]
        p.drawText(QRectF(m.left(), m.bottom() + 24, m.width(), 20), Qt.AlignCenter,
                   f"Temperature [{ut}]" if ut else "Temperature")  # fmt: skip
        p.save()
        p.translate(12, m.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-m.height() / 2, -10, m.height(), 20), Qt.AlignCenter, f"{titulo} [{uy}]" if uy else titulo)
        p.restore()
        puntos = [self._lugar(T, y) for T, y in zip(c.T, c.y)]
        p.setPen(QPen(LINEA, 1.5, Qt.DashLine))
        p.drawLine(QPointF(m.left(), puntos[0].y()), puntos[0])
        p.drawLine(puntos[-1], QPointF(m.right(), puntos[-1].y()))
        p.setPen(QPen(LINEA, 2))
        p.drawPolyline(QPolygonF(puntos))
        p.setBrush(Qt.white)
        for x in puntos if len(puntos) <= 60 else ():
            p.drawEllipse(x, 4, 4)
        if self._raton is not None and m.contains(self._raton):
            a, b = self._x
            T = a + (self._raton.x() - m.left()) / m.width() * (b - a)
            y = float(np.interp(T, c.T, c.y))
            q = self._lugar(T, y)
            p.setPen(QPen(GRIS, 1, Qt.DotLine))
            p.drawLine(QPointF(q.x(), m.top()), QPointF(q.x(), m.bottom()))
            p.setPen(Qt.NoPen)
            p.setBrush(LINEA)
            p.drawEllipse(q, 4, 4)
            texto = f"{T:.5g} {ut}:  {y:.5g} {uy}"
            ancho = p.fontMetrics().horizontalAdvance(texto) + 14
            caja = QRectF(min(q.x() + 10, m.right() - ancho), max(q.y() - 32, m.top()), ancho, 22)
            p.setBrush(QColor("#ffffff"))
            p.setPen(QPen(GRIS, 1))
            p.drawRoundedRect(caja, 3, 3)
            p.setPen(TINTA)
            p.drawText(caja, Qt.AlignCenter, texto)
        p.end()


class VentanaCurva(QDialog):
    def __init__(self, padre, curva, archivo):
        super().__init__(padre)
        self.setWindowTitle(f"{PROPIEDADES[curva.propiedad][1]} - {archivo}")
        self.setAttribute(Qt.WA_DeleteOnClose)
        ut, uy = curva.unidades
        t = self.tabla = QTableWidget(len(curva.T), 2)
        t.setHorizontalHeaderLabels([f"T [{ut}]" if ut else "T", f"Value [{uy}]" if uy else "Value"])
        t.verticalHeader().hide()
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for i, par in enumerate(zip(curva.T, curva.y)):
            for j, v in enumerate(par):
                t.setItem(i, j, QTableWidgetItem(f"{v:.8g}"))
        t.setMaximumWidth(230)
        nota = QLabel(
            "Linear interpolation between points. The dashed line is the value used outside the range of the file. Move the "
            "cursor over the plot to read values."
        )
        nota.setWordWrap(True)
        nota.setStyleSheet("color: #5d6875;")
        fila = QHBoxLayout()
        self.grafica = Grafica(curva)
        fila.addWidget(self.grafica, 1)
        fila.addWidget(t)
        c = QVBoxLayout(self)
        c.addLayout(fila, 1)
        c.addWidget(nota)
        self.resize(780, 440)
