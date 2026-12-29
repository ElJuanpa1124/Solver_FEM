"""Avisos de avance del cálculo. Sin nadie que los escuche, no hacen nada."""

from __future__ import annotations

import time

_oyente = None


def escuchar(f):
    """Manda cada aviso a `f`, una función que recibe un texto. Devuelve la anterior; None los apaga."""
    global _oyente
    anterior, _oyente = _oyente, f
    return anterior


def informar(texto):
    if _oyente is not None:
        _oyente(texto)


def con_advertencias(f):
    """Corre `f` y devuelve (resultado, advertencias que dio)."""
    dadas = []

    def oir(texto):
        if texto.startswith("Warning"):
            dadas.append(texto)
        if anterior is not None:
            anterior(texto)

    anterior = escuchar(oir)
    try:
        return f(), dadas
    finally:
        escuchar(anterior)


class Avance:
    """Avisa de una tarea de muchos pasos, sin pasar de un aviso por intervalo."""

    def __init__(self, intervalo=0.5):
        self.intervalo, self._ultimo = intervalo, -1e9

    def __call__(self, texto, siempre=False):
        """`texto` es una función, para no escribirlo cuando no toca avisar."""
        ahora = time.monotonic()
        if _oyente is not None and (siempre or ahora - self._ultimo >= self.intervalo):
            self._ultimo = ahora
            informar(texto())
