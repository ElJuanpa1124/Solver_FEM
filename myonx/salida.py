"""Archivos de salida de un cálculo, junto al script: como los de un trabajo de Ansys APDL.

Para `ménsula.py` se escriben en la carpeta `ménsula_results`. Cada análisis lleva un `.out` con la
consola y, por cada resultado, un `.myx` (se vuelve a leer desde el programa), un `.vtk` (ParaView) y un
`.csv` con los valores en los nodos.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import __version__
from .errores import ModelError
from .informe import informar
from .mesh import Bloque, Malla

NUMEROS_CSV = 5e6  # con más, el .csv de un transitorio lleva solo el instante final


def carpeta_de(script):
    script = Path(script)
    return script.with_name(f"{script.stem}_results")


class Consola:
    """Copia en un archivo lo que el script escribe en la consola, renglón por renglón."""

    def __init__(self, ruta, script, analisis):
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(exist_ok=True)
        self.archivo = open(self.ruta, "w", encoding="utf-8", newline="\n")
        ahora = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.archivo.write(f"Myon-X {__version__}\nScript:   {script}\nAnalysis: {analisis}\nStarted:  {ahora}\n\n")
        self._flujos = []

    def __enter__(self):
        self._flujos = [sys.stdout, sys.stderr]
        sys.stdout, sys.stderr = (_Doble(f, self) for f in self._flujos)
        return self

    def __exit__(self, *_):
        sys.stdout, sys.stderr = self._flujos

    def escribir(self, texto):
        try:
            self.archivo.write(texto)
            if "\n" in texto:
                self.archivo.flush()
        except (OSError, ValueError):
            pass  # sin espacio en el disco, el cálculo sigue

    def cerrar(self, texto=""):
        ahora = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.escribir(f"{texto}\nFinished: {ahora}\n")
        try:
            self.archivo.close()
        except OSError:
            pass


class _Doble:
    def __init__(self, flujo, consola):
        self._flujo, self._consola = flujo, consola

    def write(self, texto):
        self._consola.escribir(texto)
        return self._flujo.write(texto)

    def __getattr__(self, nombre):
        return getattr(self._flujo, nombre)


LISTA = "files.json"  # qué archivos escribió el programa en la carpeta, por análisis


def escritos_antes(carpeta):
    """{análisis: nombres} de los archivos que dejó el programa. Los demás son del usuario."""
    try:
        d = json.loads((Path(carpeta) / LISTA).read_text(encoding="utf-8"))
        return {str(a): [Path(str(n)).name for n in v] for a, v in d.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def guardar_todos(resultados, carpeta, leidos=()):
    """Escribe los resultados de un cálculo y quita los que quedaron del anterior.

    resultados: [(análisis, nombre, resultado)]. Cada archivo se termina aparte y luego reemplaza al que
    había, así que nunca queda uno a medias. No se borra lo que el script leyó (`leidos`) ni lo que el
    programa no escribió. Devuelve ([nombres por resultado], [nombres que no se pudieron reemplazar]).
    """
    carpeta = Path(carpeta)
    lista, grupos, fallos = escritos_antes(carpeta), [], []
    with tempfile.TemporaryDirectory(prefix="writing_", dir=carpeta, ignore_cleanup_errors=True) as t:
        for analisis, nombre, r in resultados:
            grupos.append(guardar(r, Path(t) / f"{analisis}_{nombre}"))
            for n in grupos[-1]:
                try:
                    os.replace(Path(t) / n, carpeta / n)
                except OSError:
                    fallos.append(n)
    nuevos = {}
    for (analisis, *_), nombres in zip(resultados, grupos):
        nuevos.setdefault(analisis, []).extend(nombres)
    leidos = {os.path.normcase(os.path.abspath(x)) for x in leidos}
    for analisis, nombres in nuevos.items():
        for n in set(lista.get(analisis, ())) - set(nombres):
            if os.path.normcase(os.path.abspath(carpeta / n)) in leidos:
                nombres.append(n)  # sigue siendo del programa: se quita cuando el script ya no lo lea
                continue
            try:
                (carpeta / n).unlink(missing_ok=True)
            except OSError:
                fallos.append(n)
                nombres.append(n)
    (carpeta / LISTA).write_text(json.dumps({**lista, **nuevos}, indent=1, ensure_ascii=False), encoding="utf-8")
    return grupos, fallos


def guardar(r, base):
    """Escribe un resultado en base.myx, base.vtk y base.csv. Devuelve los nombres."""
    from .resultados import FrameResults
    from .termico import ThermalResults

    base = Path(base)
    if isinstance(r, FrameResults):
        return _guardar_barras(r, base)
    nodos = r.mesh.nodes
    if isinstance(r, ThermalResults):
        q = r.heat_flux()
        _guardar_myx(base, "thermal", r.mesh, times=r.times, T=r.T, heat_flux=q, transient=np.array(r.is_transient))
        T = r.T if r.T.size + nodos.size <= NUMEROS_CSV else r.T[-1:]
        tiempos = r.times[-len(T) :]
        nombres = [f"T(t={t:g})" for t in tiempos] if r.is_transient else ["T"]
        columnas = {"x": nodos[:, 0], "y": nodos[:, 1], "z": nodos[:, 2], **dict(zip(nombres, T))}
        columnas.update({f"q{e}": q[:, k] for k, e in enumerate("xyz")})
    else:
        from .solidos import COMPONENTES, von_mises

        s = r.stress()
        datos = {"u": r.u, "stress": s, "reactions": r.reactions}
        if r.T is not None:
            datos["T"] = r.T
        _guardar_myx(base, "structural", r.mesh, **datos)
        columnas = {"x": nodos[:, 0], "y": nodos[:, 1], "z": nodos[:, 2]}
        columnas.update({f"u{e}": r.u[:, k] for k, e in enumerate("xyz")})
        columnas["von_mises"] = von_mises(s)
        columnas.update({n: s[:, k] for n, k in COMPONENTES.items()})
        columnas.update({f"R{e}": r.reactions[:, k] for k, e in enumerate("xyz")})
        if r.T is not None:
            columnas["T"] = r.T
    r.save_vtk(f"{base}.vtk")
    tabla = np.column_stack([np.arange(1, len(nodos) + 1), *columnas.values()])
    np.savetxt(f"{base}.csv", tabla, ["%d"] + ["%.8g"] * len(columnas), ",", header=",".join(["node", *columnas]), comments="",
               encoding="utf-8")  # fmt: skip
    return [f"{base.name}{x}" for x in (".myx", ".vtk", ".csv")]


def _guardar_barras(r, base):
    m = r.model
    _escribir(
        base, kind=np.array("frame"), nodes=np.array(list(m.nodes.values())),
        elements=np.array([(e.i, e.j) for e in m.elements.values()], int), u=r._u, reactions=r._r,
        forces=np.array([r.forces(k) for k in m.elements]),
    )  # fmt: skip
    nombres = [f"{base.name}.myx"]
    with tempfile.TemporaryDirectory() as t:
        r.save_csv(t)
        for a in sorted(Path(t).glob("*.csv")):
            destino = base.with_name(f"{base.name}_{a.name}")
            destino.write_bytes(a.read_bytes())
            nombres.append(destino.name)
    return nombres


def _guardar_myx(base, kind, mesh, **datos):
    bloques = {f"block{k}": b.con for k, b in enumerate(mesh.bloques)}
    descripcion = json.dumps([{"kind": b.kind, "body": int(b.body)} for b in mesh.bloques])
    _escribir(base, kind=np.array(kind), nodes=mesh.nodes, blocks=np.array(descripcion), **bloques, **datos)


def _escribir(base, **datos):
    with open(f"{base}.myx", "wb") as a:
        np.savez_compressed(a, myonx=np.array(__version__), **datos)


def leer_termico(ruta):
    """El resultado térmico de un archivo .myx."""
    from .termico import ThermalResults

    nombre = Path(ruta).name
    if not zipfile.is_zipfile(ruta):
        raise ModelError(f"{nombre} is not a results file of Myon-X")
    try:
        with np.load(ruta, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if "myonx" not in d:
            raise ModelError(f"{nombre} is not a results file of Myon-X")
        if str(d["kind"]) != "thermal":
            raise ModelError(f"{nombre} contains a {d['kind']} result, and a thermal one is needed")
        bloques = [
            Bloque(b["kind"], d[f"block{k}"], b["body"]) for k, b in enumerate(json.loads(str(d["blocks"])))
        ]
        mesh = Malla(d["nodes"], bloques)
        informar(f"{nombre}: thermal result, {len(mesh.nodes)} nodes, {len(d['times'])} time point(s)")
        return ThermalResults.de_archivo(mesh, d["times"], d["T"], bool(d["transient"]))
    except ModelError:
        raise
    except Exception as e:
        raise ModelError(f"could not read {nombre}: the file is damaged or incomplete ({e})") from None
