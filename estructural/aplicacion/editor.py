"""Editor del script, con colores, números de línea y marca de error."""

from __future__ import annotations

import builtins
import keyword
import re

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QSyntaxHighlighter, QTextCharFormat, QTextCursor, QTextFormat
from PySide6.QtWidgets import QPlainTextEdit, QTextEdit, QWidget


class _Colores(QSyntaxHighlighter):
    def __init__(self, documento):
        super().__init__(documento)

        def formato(color, negrita=False):
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            if negrita:
                f.setFontWeight(QFont.Bold)
            return f

        self.texto = formato("#2f7d4f")
        self.reglas = [
            (re.compile(r"\b(" + "|".join(keyword.kwlist) + r")\b"), formato("#8a3ea8", True)),
            (re.compile(r"\b(" + "|".join(n for n in dir(builtins) if n[0].islower()) + r")\b(?=\()"), formato("#1f6fb2")),
            (re.compile(r"(?<=\.)\w+(?=\()"), formato("#1f6fb2")),
            (re.compile(r"(?<![\w.])\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?"), formato("#b3541e")),
        ]
        self.comentario = formato("#7a8490")
        self.piezas = re.compile(r"""[rbf]*("(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?)|#.*""", re.I)

    def highlightBlock(self, linea):
        inicio = 0
        self.setCurrentBlockState(0)
        if self.previousBlockState() == 1:
            fin = linea.find('"""')
            if fin < 0:
                self.setFormat(0, len(linea), self.texto)
                self.setCurrentBlockState(1)
                return
            inicio = fin + 3
            self.setFormat(0, inicio, self.texto)
        for regla, f in self.reglas:
            for m in regla.finditer(linea, inicio):
                self.setFormat(m.start(), len(m[0]), f)
        while m := self.piezas.search(linea, inicio):
            if linea.startswith('"""', m.start()):
                fin = linea.find('"""', m.start() + 3)
                self.setFormat(m.start(), (fin + 3 if fin >= 0 else len(linea)) - m.start(), self.texto)
                if fin < 0:
                    self.setCurrentBlockState(1)
                    return
                inicio = fin + 3
                continue
            self.setFormat(m.start(), len(m[0]), self.comentario if m[0][0] == "#" else self.texto)
            inicio = m.end()


class _Numeros(QWidget):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self):
        return QSize(self.editor.ancho_numeros(), 0)

    def paintEvent(self, e):
        self.editor.pintar_numeros(e)


class Editor(QPlainTextEdit):
    def __init__(self, padre=None):
        super().__init__(padre)
        f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        f.setPointSize(10)
        self.setFont(f)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))
        self._colores = _Colores(self.document())
        self._numeros = _Numeros(self)
        self.linea_error = None
        self.blockCountChanged.connect(self._margen)
        self.updateRequest.connect(self._desplazar)
        self.textChanged.connect(lambda: self.marcar_error(None))
        self._margen()

    def codigo(self):
        # toPlainText cambia los espacios duros y U+2028, que pueden estar dentro de un texto.
        return self.document().toRawText().replace("\u2029", "\n")

    def poner(self, texto, linea=None):
        """Cambia todo el texto en un solo paso, que se puede deshacer."""
        if texto != self.codigo():
            viejo, c = self.codigo(), self.textCursor()
            # Solo se toca la parte distinta, para no perder el lugar ni los colores.
            a = 0
            while a < min(len(viejo), len(texto)) and viejo[a] == texto[a]:
                a += 1
            b = 0
            while b < min(len(viejo), len(texto)) - a and viejo[-1 - b] == texto[-1 - b]:
                b += 1

            def lugar(s):  # Qt cuenta en UTF-16
                return len(s.encode("utf-16-le")) // 2

            c.beginEditBlock()
            c.setPosition(lugar(viejo[:a]))
            c.setPosition(lugar(viejo[: len(viejo) - b]), QTextCursor.KeepAnchor)
            c.insertText(texto[a : len(texto) - b])
            c.endEditBlock()
        if linea:
            self.ir_a(linea)

    def ir_a(self, linea):
        c = QTextCursor(self.document().findBlockByNumber(linea - 1))
        self.setTextCursor(c)
        self.centerCursor()

    def marcar_error(self, linea):
        self.linea_error = linea
        marcas = []
        if linea:
            m = QTextEdit.ExtraSelection()
            m.format.setBackground(QColor("#fbdcdc"))
            m.format.setProperty(QTextFormat.FullWidthSelection, True)
            m.cursor = QTextCursor(self.document().findBlockByNumber(linea - 1))
            marcas = [m]
        self.setExtraSelections(marcas)
        self._numeros.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Tab and not self.textCursor().hasSelection():
            self.insertPlainText(" " * (4 - self.textCursor().positionInBlock() % 4))
            return
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            linea = self.textCursor().block().text()[: self.textCursor().positionInBlock()]
            sangria = linea[: len(linea) - len(linea.lstrip())] + ("    " if linea.rstrip().endswith(":") else "")
            self.insertPlainText("\n" + sangria)
            self.ensureCursorVisible()
            return
        super().keyPressEvent(e)

    # ---- números de línea --------------------------------------------------------
    def ancho_numeros(self):
        return 14 + self.fontMetrics().horizontalAdvance("9") * max(3, len(str(self.blockCount())))

    def _margen(self, *_):
        self.setViewportMargins(self.ancho_numeros(), 0, 0, 0)

    def _desplazar(self, zona, dy):
        if dy:
            self._numeros.scroll(0, dy)
        else:
            self._numeros.update(0, zona.y(), self._numeros.width(), zona.height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        r = self.contentsRect()
        self._numeros.setGeometry(QRect(r.left(), r.top(), self.ancho_numeros(), r.height()))

    def pintar_numeros(self, e):
        p = QPainter(self._numeros)
        p.fillRect(e.rect(), QColor("#f0f2f5"))
        b = self.firstVisibleBlock()
        y = self.blockBoundingGeometry(b).translated(self.contentOffset()).top()
        while b.isValid() and y <= e.rect().bottom():
            n = b.blockNumber() + 1
            p.setPen(QColor("#c0392b" if n == self.linea_error else "#8a94a0"))
            alto = self.blockBoundingRect(b).height()
            p.drawText(0, int(y), self._numeros.width() - 6, int(alto), Qt.AlignRight, str(n))
            y += alto
            b = b.next()
