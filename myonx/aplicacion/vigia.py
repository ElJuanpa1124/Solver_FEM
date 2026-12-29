"""Sigue al script del usuario mientras corre: cuenta lo que hace, lo detiene donde toca y guarda
las mallas y las temperaturas ya calculadas para no repetirlas.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import os
import pickle
import sys
import time
import types
from pathlib import Path

import gmsh

from .. import __version__
from ..archivos import localizar
from ..errores import ModelError
from ..informe import escuchar
from ..model import FrameModel
from .guion import TERMICOS

MODOS = ("geometria", "solidos", "mesh", "temperaturas", "solve")
REPETIDAS = 3  # llamadas de una misma línea que se cuentan una por una; de las demás, solo el total
TODOS = (*TERMICOS, "solve")
CALCULOS = {"": TODOS, "thermal": TERMICOS, "structural": ("solve",)}  # los de cada apartado
SIN_CALCULAR = ("geometria", "solidos")  # modos que no llegan a ningún cálculo
LENTAS = ("generate_mesh", "solve", "solve_thermal", "solve_transient")
ESPACIO = 1e9  # bytes que pueden ocupar las mallas guardadas, y otro tanto las temperaturas
SALTADO = "– not needed in this step"
CALLADAS = ("faces", "edges", "points", "quality", "close")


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
        return "(not solved)"

    def __format__(self, formato):
        return str(self)


def _falta(*_, **__):
    if _actual is not None:
        _actual.falta = True  # por si el script atrapa la excepción
    raise HaceFalta


for _n in (
    "float int index complex bool iter len contains array round trunc floor ceil neg pos abs invert "
    "eq ne lt le gt ge setitem delitem enter reduce_ex"
).split():
    setattr(Pendiente, f"__{_n}__", _falta)
for _n in "add sub mul truediv floordiv mod divmod pow matmul and or xor".split():
    setattr(Pendiente, f"__{_n}__", _falta)
    setattr(Pendiente, f"__r{_n}__", _falta)
Pendiente.__hash__ = object.__hash__

_actual = None  # el vigía en curso; el gancho de auditoría no se puede quitar
_enganchado = False
_de_inicio = frozenset()  # los módulos que ya estaban antes de correr un script


def _auditar(evento, argumentos):
    if evento == "open" and _actual is not None:
        _actual.abrio(*argumentos[:2])


class Guardados:
    """Mallas y temperaturas de corridas anteriores, un archivo por cada una."""

    def __init__(self, carpeta):
        self.carpeta = carpeta

    def leer(self, clave):
        """Lo guardado con esa clave, o None si no está o no se puede leer."""
        ruta = self.carpeta / clave
        try:
            with open(ruta, "rb") as f:
                dato = pickle.load(f)
        except Exception:  # un archivo dañado puede dar cualquier error: se calcula otra vez
            return None
        with contextlib.suppress(OSError):
            os.utime(ruta)  # las más viejas son las que hace más que no se usan
        return dato

    def guardar(self, clave, dato):
        """Guarda, y borra lo más viejo de su clase si se pasa de ESPACIO. Si algo falla, solo no guarda."""
        ruta = self.carpeta / clave
        aparte = ruta.with_suffix(".nuevo")
        try:
            with open(aparte, "wb") as f:
                pickle.dump(dato, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(aparte, ruta)
            archivos = sorted((r.stat().st_mtime_ns, r.stat().st_size, r) for r in self.carpeta.glob(clave.split("-")[0] + "-*"))
            total = sum(n for _, n, _ in archivos)
            for _, n, r in archivos:
                if total > ESPACIO and r != ruta:
                    total -= n
                    r.unlink(missing_ok=True)
        except Exception:
            with contextlib.suppress(OSError):
                aparte.unlink(missing_ok=True)


class _Mallas:
    """Las mallas entre lo guardado. No se usan si el script maneja Gmsh por su cuenta: podría cambiar la malla."""

    def __init__(self, guardados, codigo, fuera):
        self.guardados, self.codigo, self.fuera = guardados, codigo, fuera

    def _aparte(self):
        if "gmsh" in self.codigo:
            return True
        modulos = [m for n, m in list(sys.modules.items()) if n not in _de_inicio]
        return any(
            any(x is gmsh for x in list(vars(m).values())) and not str(getattr(m, "__file__", "")).startswith(self.fuera)
            for m in modulos if isinstance(m, types.ModuleType)
        )  # fmt: skip

    def leer(self, clave):
        return None if self._aparte() else self.guardados.leer(f"malla-{clave[:32]}")

    def guardar(self, clave, dato):
        if not self._aparte():
            self.guardados.guardar(f"malla-{clave[:32]}", dato)


class Vigia:
    """Anota los modelos y resultados que crea el script.

    apartado: "termico" o "estructural", lo que se pidió calcular; vacío para todo el script.
    de_verdad: calcula las temperaturas aunque el modo no las pida.
    """

    def __init__(self, codigo, archivo, modo, apartado="", guardados=None, de_verdad=False):
        self.codigo, self.archivo, self.modo, self.apartado = codigo, archivo, modo, apartado
        self.guardados, self.de_verdad = Guardados(guardados) if guardados else None, de_verdad
        self.modelos, self.resultados, self.interpoladas = [], [], []
        self.pendientes = 0
        self._originales, self._nivel, self._abierta = [], 0, False
        self._veces, self._tiempos, self._silencio = {}, {}, None
        self._llamadas, self.leidos = 0, set()
        # Python y este programa no cuentan entre los archivos que lee el script.
        propias = (sys.prefix, sys.base_prefix, Path(__file__).parents[1])
        self._fuera = tuple({str(Path(p).resolve()) + os.sep for p in propias})
        self.falta = False  # si el script necesitó un resultado que se había saltado
        self._comando = ""  # el que llamó el script y está en curso
        self._hechos = {}
        try:
            self._sentencias = ast.parse(codigo).body
        except (SyntaxError, ValueError):
            self._sentencias = []
        self._funciones = {
            f.name: f for s in self._sentencias for f in ast.walk(s) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    # ---- lo que se cuenta ------------------------------------------------------------
    def decir(self, texto=""):
        if self._abierta:
            self._abierta = False
            print()
        print(texto, flush=True)

    # ---- lo que falta por correr ---------------------------------------------------------
    def _en_curso(self):
        """Posición de la sentencia del nivel principal que se está ejecutando, o None."""
        m, linea = sys._getframe(1), None
        while m is not None:
            if m.f_code.co_filename == self.archivo and m.f_code.co_name == "<module>":
                linea = m.f_lineno
            m = m.f_back
        return next((k for k, s in enumerate(self._sentencias) if linea and s.lineno <= linea <= s.end_lineno), None)

    def _cuantos(self, s, nombres, vistas=()):
        """(llamadas a esos métodos que tiene una sentencia, si están en un ciclo), con las funciones que usa."""
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not vistas:
            return 0, False
        n, ciclo = 0, False
        for x in ast.walk(s):
            if isinstance(x, ast.Attribute) and x.attr in nombres:
                n += 1
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id not in vistas:
                if f := self._funciones.get(x.func.id):
                    k, c = self._cuantos(f, nombres, (*vistas, x.func.id))
                    n, ciclo = n + k, ciclo or c
        bucles = (ast.For, ast.While, ast.comprehension)
        return n, ciclo or (n > 0 and any(isinstance(x, bucles) for x in ast.walk(s)))

    def _quedan(self, nombres):
        """Si después de lo que se ejecuta ahora el script todavía llama a alguno de esos métodos."""
        k = self._en_curso()
        if k is None:
            return False
        if any(self._cuantos(s, nombres)[0] for s in self._sentencias[k + 1 :]):
            return True
        if self.modo in SIN_CALCULAR:
            return False  # de un ciclo basta dibujar el primer caso
        n, ciclo = self._cuantos(self._sentencias[k], nombres)
        return ciclo or n > sum(self._hechos.get((k, x), 0) for x in nombres)

    def _saltar(self, nombres, texto=SALTADO):
        """Deja sin hacer un cálculo: sigue si el script tiene más de los que interesan; si no, lo detiene."""
        if not self._quedan(nombres):
            raise Alto(texto)
        self.pendientes += 1
        return Pendiente()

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
                print(f"[line {lugar[0]}] {texto}", end="", flush=True)
                self._abierta = True
            inicio = time.perf_counter()
            self._nivel += 1
            self._comando = nombre
            en = self._en_curso(), nombre
            self._hechos[en] = self._hechos.get(en, 0) + 1
            try:
                r = original(modelo, *a, **k)
            except (Alto, HaceFalta) as e:
                if not callar:
                    seguido, self._abierta = self._abierta, False
                    print(f"{'' if seguido else f'[line {lugar[0]}]'}  {e.args[0] if e.args else SALTADO}", flush=True)
                raise
            except BaseException:
                if callar:
                    self._resumir()
                    print(f"[line {lugar[0]}] {texto}", end="")
                self._abierta = False
                print("  ✗ failed", flush=True)
                raise
            finally:
                self._nivel -= 1
            tardo = time.perf_counter() - inicio
            if isinstance(r, Pendiente):
                if not callar:
                    seguido, self._abierta = self._abierta, False
                    print(f"{'' if seguido else f'[line {lugar[0]}]'}  {SALTADO}", flush=True)
            elif callar:
                cuantas, suma = self._tiempos.get(lugar, (0, 0.0))
                self._tiempos[lugar] = cuantas + 1, suma + tardo
            else:
                seguido, self._abierta = self._abierta, False
                print(f"{'' if seguido else f'[line {lugar[0]}]'}  ✓ {tardo:.2f} s", flush=True)
            return r

        return comando

    def _resumir(self):
        for (linea, _), (n, suma) in self._tiempos.items():
            print(f"[line {linea}] and {n} more times  ✓ {suma:.2f} s", flush=True)
        self._tiempos = {}

    # ---- archivos que usa el script --------------------------------------------------------
    def abrio(self, ruta, modo):
        if self._nivel or not isinstance(ruta, (str, bytes, os.PathLike)):
            return
        escribe = isinstance(modo, str) and any(c in modo for c in "wax+")
        ruta = os.path.abspath(os.fsdecode(ruta))
        if escribe:
            if self.pendientes and ruta != os.path.abspath(os.devnull):
                self.falta = True
                raise HaceFalta  # no se escribe un archivo con resultados que faltan
        elif not ruta.startswith(self._fuera):
            self.leidos.add(ruta)

    def _clave(self, nombre):
        """Identifica un cálculo térmico por todo lo que el script hizo hasta él."""
        en = self._en_curso()
        if en is None:
            return None
        fin = self._sentencias[en].end_lineno
        self._llamadas += 1
        antes = "\n".join(self.codigo.split("\n")[:fin])
        archivos = []
        for r in sorted(self.leidos):
            try:
                e = os.stat(r)
                archivos.append((r, e.st_mtime_ns, e.st_size))
            except OSError:
                archivos.append((r, 0, 0))
        dato = repr((__version__, self.archivo, nombre, self._llamadas, archivos, antes))
        return f"termico-{hashlib.sha256(dato.encode()).hexdigest()[:32]}"

    def _termico(self, nombre, original, modelo, a, k, volver_a_calcular):
        """Resuelve las temperaturas, o las lee si nada de lo que las produce ha cambiado."""
        clave = self._clave(nombre) if self.guardados else None
        if self.modo in SIN_CALCULAR and not self.de_verdad:
            self.pendientes += 1
            return Pendiente()
        r = self.guardados.leer(clave) if clave and not volver_a_calcular else None
        if r is not None:
            r.model = modelo
            self.decir("  Using the temperatures already computed")
            return r
        if self.modo in SIN_CALCULAR:
            raise Alto  # el script necesita temperaturas que aún no se han calculado
        if not (volver_a_calcular or self.modo in ("temperaturas", "solve") or self.de_verdad):
            self.pendientes += 1
            return Pendiente()
        r = original(modelo, *a, **k)
        if clave:
            r.model = None
            self.guardados.guardar(clave, r)
            r.model = modelo
        return r

    # ---- enganche -------------------------------------------------------------------------
    def __enter__(self):
        global _actual, _enganchado, _de_inicio
        from ..geometria import SolidModel

        if not _enganchado:
            sys.addaudithook(_auditar)
            _enganchado = True
            _de_inicio = frozenset(sys.modules)

        def cambiar(clase, nombre, nueva):
            self._originales.append((clase, nombre, clase.__dict__[nombre]))
            setattr(clase, nombre, nueva)

        for clase in (FrameModel, SolidModel):
            nombres = [n for n, f in vars(clase).items() if callable(f) and not n.startswith("_") and n not in CALLADAS]
            especiales = {
                "solve": self._al_resolver, "generate_mesh": self._al_mallar, "apply_temperature": self._al_aplicar,
                "import_cad": self._al_importar, "material": self._al_definir_material,
            }  # fmt: skip
            for n in nombres:
                original = clase.__dict__[n]
                f = original
                if n in ("solve_thermal", "solve_transient"):
                    f = self._al_resolver_termico(n, original)
                elif n in especiales:
                    f = especiales[n](original)
                cambiar(clase, n, self.contar(n, f))
            cambiar(clase, "__init__", self._al_crear(clase.__init__))
        if self.guardados:
            cambiar(SolidModel, "_guardadas", _Mallas(self.guardados, self.codigo, self._fuera))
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
        def importar(modelo, file, *a, **k):
            self.leidos.add(os.path.abspath(file))
            return original(modelo, file, *a, **k)

        return importar

    def _al_definir_material(self, original):
        def material(modelo, *a, **k):
            r = original(modelo, *a, **k)
            if not isinstance(modelo, FrameModel):
                # Las temperaturas guardadas dependen también de los archivos de propiedades.
                valores = (v for c, v in (*enumerate(a), *k.items()) if c not in (0, "name"))
                self.leidos.update(str(localizar(v)) for v in valores if isinstance(v, (str, Path)))
            return r

        return material

    def _ajeno(self, modelo):
        """Si el modelo va por el apartado que no se pidió."""
        en = getattr(modelo, "_analisis", None)
        return bool(self.apartado and en and en != self.apartado)

    def _mallar(self, modelo, original, *cuerpos):
        """Malla mostrando lo que escribe Gmsh."""
        import gmsh

        if self._abierta:
            self._abierta = False
            print(flush=True)
        gmsh.option.setNumber("General.Terminal", 1)
        try:
            return original(modelo, *cuerpos)
        finally:
            gmsh.option.setNumber("General.Terminal", 0)

    def _al_mallar(self, original):
        def mallar(modelo, *cuerpos):
            # "solidos" solo hace las mallas que el script pide de un sólido en especial.
            if self.modo == "geometria" or (self.modo == "solidos" and (not cuerpos or self._ajeno(modelo))):
                self.pendientes += 1
                return Pendiente()
            if self._ajeno(modelo):
                if self.modo == "mesh" and not self.de_verdad:
                    self.pendientes += 1
                    return Pendiente()
            r = self._mallar(modelo, original, *cuerpos)
            if cuerpos and self.modo in ("mesh", "solidos"):
                return r  # los demás sólidos vienen después
            # Una malla que pide un cálculo la detiene ese cálculo. Sin apartados, una malla pedida antes
            # de un cálculo del otro análisis es de ese otro.
            otros = CALCULOS[self.apartado] + (() if modelo._analisis else TERMICOS)
            if self.modo == "mesh" and self._comando == "generate_mesh" and not self._ajeno(modelo) and not self._quedan(otros):
                raise Alto("✓ mesh ready")
            return r

        return mallar

    def _al_aplicar(self, original):
        def aplicar(modelo, source, *a, **k):
            if isinstance(source, (str, Path)):
                self.leidos.add(str(localizar(source)))  # las temperaturas guardadas dependen de él
            if isinstance(source, Pendiente):
                modelo._temperatura = None
                return None
            if isinstance(source, (str, Path)) and self.modo not in ("temperaturas", "solve"):
                # Basta con que exista: un archivo grande tarda en leerse.
                modelo._temperatura = None
                return None
            return original(modelo, source, *a, **k)

        return aplicar

    def _al_resolver_termico(self, nombre, original):
        def resolver(modelo, *a, **k):
            if self.modo == "mesh" and self.apartado in ("", "thermal"):
                self._hacer_malla(modelo)
                if not self.de_verdad:
                    return self._saltar(TERMICOS, "✓ mesh ready")
            directo = self.modo == "solve" and self.apartado in ("", "thermal")
            r = self._termico(nombre, original, modelo, a, k, directo)
            if not isinstance(r, Pendiente):
                self.resultados.append((modelo, r))
                if self.modo == "mesh" and self.apartado in ("", "thermal") and not self._quedan(TERMICOS):
                    raise Alto("✓ mesh ready")
            return r

        return resolver

    def _hacer_malla(self, modelo):
        if modelo._malla is None:
            modelo.generate_mesh()

    def _al_resolver(self, original):
        def resolver(modelo, *a, **k):
            solido = not isinstance(modelo, FrameModel)
            if self.modo in SIN_CALCULAR:
                if self.de_verdad:
                    raise Alto
                return self._saltar(TODOS)
            if self.apartado == "thermal":
                if not self._quedan(TERMICOS):
                    raise Alto
                return original(modelo, *a, **k) if self.de_verdad else self._saltar(TERMICOS)
            if self.modo in ("mesh", "temperaturas"):
                texto = SALTADO
                if solido:
                    self._hacer_malla(modelo)
                    texto = "✓ mesh ready"
                    if self.interpolar(modelo):
                        texto = "✓ temperatures on the structural mesh"
                if self.de_verdad and self._quedan(CALCULOS[self.apartado]):
                    return original(modelo, *a, **k)
                return self._saltar(CALCULOS[self.apartado], texto)
            r = original(modelo, *a, **k)
            self.resultados.append((modelo, r))
            return r

        return resolver

    def interpolar(self, modelo):
        """En el modo "temperaturas", las calcula en los nodos de la malla estructural."""
        if self.modo != "temperaturas" or modelo._temperatura is None:
            return False
        T, _ = modelo._temperaturas()
        if T is None:
            return False
        # De un modelo que se resuelve varias veces quedan las últimas.
        self.interpoladas = [x for x in self.interpoladas if x[0] is not modelo] + [(modelo, modelo.mesh, T)]
        return True

    def terminar(self):
        """Lo que falta cuando el script acaba sin llegar a la malla o a la interpolación pedidas."""
        if self.modo not in ("mesh", "temperaturas"):
            return
        self._nivel += 1
        self._comando = ""
        for m in self.modelos:
            if isinstance(m, FrameModel) or not any(c.ids for c in m.bodies):
                continue
            if self.apartado and m._analisis:
                m.analysis(self.apartado)
            if m._malla is None:
                try:
                    m.generate_mesh()
                except Alto:
                    pass
            if not any(x[0] is m for x in self.interpoladas):
                self.interpolar(m)
        if self.modo == "temperaturas" and not self.interpoladas:
            raise ModelError("the script never applies temperatures to a structural analysis")
