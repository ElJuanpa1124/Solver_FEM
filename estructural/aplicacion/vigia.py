"""Sigue al script del usuario mientras corre: cuenta lo que hace, lo detiene donde toca y guarda
las temperaturas ya calculadas para no repetirlas.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

from .. import __version__
from ..errores import ErrorModelo
from ..informe import escuchar
from ..modelo import Modelo

MODOS = ("geometria", "malla", "temperaturas", "resolver")
REPETIDAS = 3  # llamadas de una misma línea que se cuentan una por una; de las demás, solo el total
LENTAS = ("mallar", "resolver", "resolver_termico", "resolver_transitorio")
ESPACIO = 1e9  # bytes que pueden ocupar las temperaturas guardadas
SALTADO = "– no hace falta en este paso"
CALLADAS = ("caras", "aristas", "puntos", "calidad", "cerrar")


class Alto(BaseException):
    """Detiene el script: lo que sigue no hace falta para lo que se pidió."""


class HaceFalta(BaseException):
    """El script usa un resultado que se había saltado; hay que calcularlo."""


class Pendiente:
    """Ocupa el lugar de un resultado térmico que en este paso no se calcula.

    Deja pasar lo que solo informa o guarda. Si el script necesita sus números, avisa.
    """

    def __getattr__(self, nombre):
        if nombre.startswith("__"):
            raise AttributeError(nombre)
        return self

    def __call__(self, *a, **k):
        return self

    def __getitem__(self, i):
        return self

    def __str__(self):
        return "(sin calcular)"

    def __format__(self, formato):
        return str(self)

    def _falta(self, *_):
        raise HaceFalta

    __float__ = __int__ = __index__ = __bool__ = __iter__ = __len__ = __array__ = __neg__ = __abs__ = _falta
    __lt__ = __le__ = __gt__ = __ge__ = _falta
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __pow__ = _falta


_actual = None  # el vigía en curso; el gancho de auditoría no se puede quitar
_enganchado = False


def _auditar(evento, argumentos):
    if evento == "open" and _actual is not None:
        _actual.abrio(*argumentos[:2])


class Vigia:
    """Anota los modelos y resultados que crea el script.

    apartado: "termico" o "estructural", lo que se pidió calcular; vacío para todo el script.
    de_verdad: calcula las temperaturas aunque el modo no las pida.
    """

    def __init__(self, codigo, archivo, modo, apartado="", guardados=None, de_verdad=False):
        self.codigo, self.archivo, self.modo, self.apartado = codigo, archivo, modo, apartado
        self.guardados, self.de_verdad = guardados, de_verdad
        self.modelos, self.resultados, self.interpoladas = [], [], []
        self.pendientes = 0
        self._originales, self._nivel, self._abierta = [], 0, False
        self._veces, self._tiempos, self._silencio = {}, {}, None
        self._llamadas, self._leidos = 0, set()
        self._fuera = tuple({str(Path(p).resolve()) for p in (sys.prefix, sys.base_prefix, Path(__file__).parents[2])})
        try:
            self._sentencias = [(s.lineno, s.end_lineno) for s in ast.parse(codigo).body]
        except (SyntaxError, ValueError):
            self._sentencias = []

    # ---- lo que se cuenta ------------------------------------------------------------
    def decir(self, texto=""):
        if self._abierta:
            self._abierta = False
            print()
        print(texto, flush=True)

    def _donde(self):
        """(línea, texto) de la llamada del script que se está ejecutando."""
        m = sys._getframe(1)
        while m is not None and m.f_code.co_filename != self.archivo:
            m = m.f_back
        if m is None:
            return None, ""
        linea, fin, desde, hasta = m.f_lineno, m.f_lineno, None, None
        if hasattr(m.f_code, "co_positions"):
            for k, p in enumerate(m.f_code.co_positions()):
                if k == m.f_lasti // 2:
                    if None not in p:
                        linea, fin, desde, hasta = p
                    break
        renglones = [x.encode() for x in self.codigo.split("\n")[linea - 1 : fin]]
        if desde is not None and renglones:
            renglones[-1] = renglones[-1][:hasta]
            renglones[0] = renglones[0][desde:]
        texto = " ".join(b" ".join(renglones).decode("utf-8", "replace").split())
        return (linea, desde), texto if len(texto) <= 140 else texto[:139] + "…"

    def contar(self, nombre, original):
        """Envuelve un comando del modelo para mostrar su línea, si terminó bien y cuánto tardó."""

        @functools.wraps(original)
        def comando(modelo, *a, **k):
            if self._nivel:
                return original(modelo, *a, **k)
            (lugar, texto), lenta = self._donde(), nombre in LENTAS
            if lugar is None:
                return original(modelo, *a, **k)
            n = self._veces[lugar] = self._veces.get(lugar, 0) + 1
            callar = n > REPETIDAS and not lenta
            if not callar:
                self._resumir()
                print(f"[línea {lugar[0]}] {texto}", end="", flush=True)
                self._abierta = True
            inicio = time.perf_counter()
            self._nivel += 1
            try:
                r = original(modelo, *a, **k)
            except (Alto, HaceFalta) as e:
                if not callar:
                    seguido, self._abierta = self._abierta, False
                    print(f"{'' if seguido else f'[línea {lugar[0]}]'}  {e.args[0] if e.args else SALTADO}", flush=True)
                raise
            except BaseException:
                if callar:
                    self._resumir()
                    print(f"[línea {lugar[0]}] {texto}", end="")
                self._abierta = False
                print("  ✗ falló", flush=True)
                raise
            finally:
                self._nivel -= 1
            tardo = time.perf_counter() - inicio
            if isinstance(r, Pendiente):
                if not callar:
                    seguido, self._abierta = self._abierta, False
                    print(f"{'' if seguido else f'[línea {lugar[0]}]'}  {SALTADO}", flush=True)
            elif callar:
                cuantas, suma = self._tiempos.get(lugar, (0, 0.0))
                self._tiempos[lugar] = cuantas + 1, suma + tardo
            else:
                seguido, self._abierta = self._abierta, False
                print(f"{'' if seguido else f'[línea {lugar[0]}]'}  ✓ {tardo:.2f} s", flush=True)
            return r

        return comando

    def _resumir(self):
        for (linea, _), (n, suma) in self._tiempos.items():
            print(f"[línea {linea}] y {n} veces más  ✓ {suma:.2f} s", flush=True)
        self._tiempos = {}

    # ---- archivos que usa el script --------------------------------------------------------
    def abrio(self, ruta, modo):
        if self._nivel or not isinstance(ruta, (str, bytes, os.PathLike)):
            return
        escribe = isinstance(modo, str) and any(c in modo for c in "wax+")
        ruta = os.path.abspath(os.fsdecode(ruta))
        if escribe:
            if self.pendientes and ruta != os.path.abspath(os.devnull):
                raise HaceFalta  # no se escribe un archivo con resultados que faltan
        elif not ruta.startswith(self._fuera):
            self._leidos.add(ruta)

    def _clave(self, nombre):
        """Identifica un cálculo térmico por todo lo que el script hizo hasta él."""
        m, linea = sys._getframe(1), None
        while m is not None:
            if m.f_code.co_filename == self.archivo and m.f_code.co_name == "<module>":
                linea = m.f_lineno
            m = m.f_back
        fin = next((b for a, b in self._sentencias if linea and a <= linea <= b), None)
        if fin is None:
            return None
        self._llamadas += 1
        antes = "\n".join(self.codigo.split("\n")[:fin])
        archivos = []
        for r in sorted(self._leidos):
            try:
                e = os.stat(r)
                archivos.append((r, e.st_mtime_ns, e.st_size))
            except OSError:
                archivos.append((r, 0, 0))
        dato = repr((__version__, self.archivo, nombre, self._llamadas, archivos, antes))
        return self.guardados / f"termico-{hashlib.sha256(dato.encode()).hexdigest()[:32]}"

    def _termico(self, nombre, original, modelo, a, k, volver_a_calcular):
        """Resuelve las temperaturas, o las lee si nada de lo que las produce ha cambiado."""
        ruta = self._clave(nombre) if self.guardados else None
        if self.modo == "geometria" and not (self.de_verdad and ruta and ruta.is_file()):
            if self.de_verdad:
                raise Alto  # el script necesita temperaturas que aún no se han calculado
            self.pendientes += 1
            return Pendiente()
        if ruta and not volver_a_calcular and ruta.is_file():
            with open(ruta, "rb") as f:
                r = pickle.load(f)
            r.modelo = modelo
            self.decir("  Se usan las temperaturas ya calculadas")
            return r
        if not (volver_a_calcular or self.modo in ("temperaturas", "resolver") or self.de_verdad):
            self.pendientes += 1
            return Pendiente()
        r = original(modelo, *a, **k)
        if ruta:
            r.modelo = None
            aparte = ruta.with_suffix(".nuevo")
            with open(aparte, "wb") as f:
                pickle.dump(r, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(aparte, ruta)
            self._recortar(ruta)
            r.modelo = modelo
        return r

    def _recortar(self, ultimo):
        """Borra las temperaturas guardadas más viejas cuando ocupan más de ESPACIO."""
        archivos = sorted(self.guardados.glob("termico-*"), key=lambda r: r.stat().st_mtime_ns)
        total = sum(r.stat().st_size for r in archivos)
        for r in archivos:
            if total > ESPACIO and r != ultimo:
                total -= r.stat().st_size
                r.unlink(missing_ok=True)

    # ---- enganche -------------------------------------------------------------------------
    def __enter__(self):
        global _actual, _enganchado
        from ..geometria import ModeloSolido

        if not _enganchado:
            sys.addaudithook(_auditar)
            _enganchado = True

        def cambiar(clase, nombre, nueva):
            self._originales.append((clase, nombre, clase.__dict__[nombre]))
            setattr(clase, nombre, nueva)

        for clase in (Modelo, ModeloSolido):
            nombres = [n for n, f in vars(clase).items() if callable(f) and not n.startswith("_") and n not in CALLADAS]
            especiales = {
                "resolver": self._al_resolver, "mallar": self._al_mallar, "aplicar_temperatura": self._al_aplicar,
                "importar": self._al_importar,
            }  # fmt: skip
            for n in nombres:
                original = clase.__dict__[n]
                f = original
                if n in ("resolver_termico", "resolver_transitorio"):
                    f = self._al_resolver_termico(n, original)
                elif n in especiales:
                    f = especiales[n](original)
                cambiar(clase, n, self.contar(n, f))
            cambiar(clase, "__init__", self._al_crear(clase.__init__))
        self._oyente = escuchar(lambda t: self.decir(t if t.startswith(" ") else f"  {t}"))
        _actual = self
        return self

    def __exit__(self, *_):
        global _actual
        _actual = None
        escuchar(self._oyente)
        for clase, nombre, original in reversed(self._originales):
            setattr(clase, nombre, original)
        self._resumir()
        if self._abierta:
            self.decir()

    def _al_crear(self, original):
        def crear(modelo, *a, **k):
            original(modelo, *a, **k)
            self.modelos.append(modelo)

        return crear

    def _al_importar(self, original):
        def importar(modelo, archivo, *a, **k):
            self._leidos.add(os.path.abspath(archivo))
            return original(modelo, archivo, *a, **k)

        return importar

    def _ajeno(self, modelo):
        """Si el modelo va por el apartado que no se pidió."""
        en = getattr(modelo, "_analisis", None)
        return bool(self.apartado and en and en != self.apartado)

    def _mallar(self, modelo, original):
        """Malla mostrando lo que escribe Gmsh."""
        import gmsh

        if self._abierta:
            self._abierta = False
            print(flush=True)
        gmsh.option.setNumber("General.Terminal", 1)
        try:
            return original(modelo)
        finally:
            gmsh.option.setNumber("General.Terminal", 0)

    def _al_mallar(self, original):
        def mallar(modelo):
            if self.modo == "geometria":
                self.pendientes += 1
                return Pendiente()
            if self._ajeno(modelo):
                if self.modo == "resolver" and self.apartado == "termico":
                    raise Alto
                if self.modo == "malla" and not self.de_verdad:
                    self.pendientes += 1
                    return Pendiente()
            r = self._mallar(modelo, original)
            if self.modo == "malla" and not self._ajeno(modelo) and self._nivel <= 1:
                raise Alto("✓ malla lista")  # la pidió el script; las de un cálculo las detiene el cálculo
            return r

        return mallar

    def _al_aplicar(self, original):
        def aplicar(modelo, fuente, *a, **k):
            if isinstance(fuente, Pendiente):
                modelo._temperatura = None
                return None
            return original(modelo, fuente, *a, **k)

        return aplicar

    def _al_resolver_termico(self, nombre, original):
        def resolver(modelo, *a, **k):
            if self.modo == "malla" and self.apartado in ("", "termico"):
                modelo.malla
                raise Alto("✓ malla lista")
            directo = self.modo == "resolver" and self.apartado in ("", "termico")
            r = self._termico(nombre, original, modelo, a, k, directo)
            if not isinstance(r, Pendiente):
                self.resultados.append(r)
            return r

        return resolver

    def _al_resolver(self, original):
        def resolver(modelo, *a, **k):
            solido = not isinstance(modelo, Modelo)
            if self.modo == "geometria" or self.apartado == "termico":
                raise Alto
            if self.modo in ("malla", "temperaturas"):
                if solido:
                    modelo.malla
                    self.interpolar(modelo)
                    raise Alto("✓ malla lista" if self.modo == "malla" else "✓ temperaturas en la malla estructural")
                raise Alto
            r = original(modelo, *a, **k)
            self.resultados.append(r)
            return r

        return resolver

    def interpolar(self, modelo):
        """En el modo "temperaturas", las calcula en los nodos de la malla estructural."""
        if self.modo == "temperaturas" and modelo not in [m for m, _ in self.interpoladas]:
            T, _ = modelo._temperaturas()
            if T is not None:
                self.interpoladas.append((modelo, T))

    def terminar(self):
        """Lo que falta cuando el script acaba sin llegar a la malla o a la interpolación pedidas."""
        if self.modo not in ("malla", "temperaturas"):
            return
        self._nivel += 1
        for m in self.modelos:
            if isinstance(m, Modelo) or not any(c.ids for c in m.cuerpos):
                continue
            if self.apartado and m._analisis:
                m.analisis(self.apartado)
            if m._malla is None:
                try:
                    m.mallar()
                except Alto:
                    pass
            self.interpolar(m)
        if self.modo == "temperaturas" and not self.interpoladas:
            raise ErrorModelo("no hay temperaturas que pasar: resuelve primero el análisis térmico")
