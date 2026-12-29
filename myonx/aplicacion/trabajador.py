"""Ejecuta el script del usuario en otro proceso y guarda lo que la ventana va a mostrar.

Va aparte para que la ventana siga respondiendo, se pueda detener el cálculo y un fallo
de Gmsh no la cierre.
"""

from __future__ import annotations

import itertools
import pickle
import re
import sys
import traceback
from pathlib import Path

import numpy as np

from ..errores import ModelError
from ..model import FrameModel
from .vigia import Alto, HaceFalta, Vigia


def ejecutar(archivo, salida, modo="solve", original=None, apartado="", guardados=None, carpeta=None, revisar=None):
    """Ejecuta `archivo` y guarda la escena en `salida`. Devuelve True si no hubo errores.

    modo: "geometria", "solidos" (solo los que el script malla aparte), "malla", "temperaturas" (llevarlas
    a la malla estructural) o "resolver".
    original: ruta del script del usuario cuando `archivo` es una copia sin guardar.
    apartado: "termico" o "estructural" para calcular solo eso; vacío, todo el script.
    guardados: carpeta donde quedan las temperaturas, para no repetir un cálculo que no cambió.
    revisar: búsqueda que se hace sobre la geometría al terminar, por ejemplo "m.find_contacts()".
    carpeta: donde se escriben la consola y los resultados al resolver; None, en ninguna parte.
    """
    if not carpeta or modo != "solve":
        return _ejecutar(archivo, salida, modo, original, apartado, guardados, None, revisar)
    from .. import salida as archivos

    carpeta, analisis = Path(carpeta), apartado or "solve"
    try:
        consola = archivos.Consola(carpeta / f"{analisis}.out", Path(original or archivo).resolve(), ANALISIS[apartado])
    except OSError as e:
        print(f"Warning: the output files could not be written in {carpeta}: {e.strerror or e}", flush=True)
        return _ejecutar(archivo, salida, modo, original, apartado, guardados, None)
    resumenes = []
    try:
        with consola:
            bien = _ejecutar(archivo, salida, modo, original, apartado, guardados, (carpeta, resumenes))
            if resumenes:
                print(f"Output files: {carpeta}", flush=True)
    finally:
        consola.cerrar("".join(f"\n---- {t} ----\n{r}\n" for t, r in resumenes))
    return bien


ANALISIS = {"": "whole script", "thermal": "thermal", "structural": "structural"}


def _escribir_resultados(vigia, nombres, apartado, carpeta, resumenes):
    """Deja cada resultado del análisis en la carpeta de salida. Un fallo al escribir no invalida el cálculo."""
    from .. import salida as archivos
    from ..termico import ThermalResults

    pedidos = [apartado] if apartado else ["thermal", "structural"]
    lista, usados = [], set()
    for i, (_, r) in enumerate(vigia.resultados):
        a = "thermal" if isinstance(r, ThermalResults) else "structural"
        if a not in pedidos:
            continue
        nombre = re.sub(r"\W+", "_", nombres.get(id(r), f"result{i + 1}")).strip("_")
        while (a, nombre.lower()) in usados:
            nombre += "_"
        usados.add((a, nombre.lower()))
        lista.append((a, nombre, r))
    try:
        escritos, fallos = archivos.guardar_todos(lista, carpeta, vigia.leidos)
    except OSError as e:
        print(
            f"Warning: the results could not be written in {carpeta}: {e.strerror or e}. "
            "The result files there may be from a previous run",
            flush=True,
        )
        return
    if fallos:
        print(
            f"Warning: another program is using {', '.join(fallos)}, so it could not be replaced and still has the results "
            "of a previous run. Close it and solve again",
            flush=True,
        )
    for (a, nombre, r), e in zip(lista, escritos):
        resumenes.append((f"{a} result {nombre}", f"{r.summary()}\nFiles: {', '.join(e)}"))


def _ejecutar(archivo, salida, modo, original, apartado, guardados, resultados, revisar=None):
    codigo = Path(archivo).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    archivo = Path(original or archivo).resolve()
    guardados = Path(guardados) if guardados else None
    if guardados:
        guardados.mkdir(parents=True, exist_ok=True)
    vigia, espacio, error, falta = _correr(codigo, archivo, modo, apartado, guardados, False)
    if falta:
        print("The script uses the numbers of the thermal solution: they are needed to continue", flush=True)
        vigia, espacio, error, _ = _correr(codigo, archivo, modo, apartado, guardados, True)
    escena = {"modo": modo, "apartado": apartado, "error": error, "modelos": [], "resultados": []}
    nombres = _nombres(espacio)
    lugar = {}
    for m in vigia.modelos:
        try:
            nombre = nombres.get(id(m), "")
            escena["modelos"].append(_barras(m, nombre) if isinstance(m, FrameModel) else _solido(m, nombre, nombres, modo))
            lugar[id(m)] = len(escena["modelos"]) - 1
        except Exception as e:
            # Por ejemplo, un modelo que el script ya cerró.
            if error is None and not isinstance(e, ModelError):
                raise
    for i, (m, r) in enumerate(vigia.resultados):
        dato = _resultado(r, nombres.get(id(r), f"result {i + 1}"))
        escena["resultados"].append({**dato, "model": lugar.get(id(m)), "con_nombre": id(r) in nombres})
    for m, malla, T in vigia.interpoladas:
        escena["resultados"].append({
            "clase": "thermal", "titulo": "Mapped temperature", "mesh": _malla(malla), "campos": {"T": T},
            "model": lugar.get(id(m)),
            "times": None, "interpolada": True,
            "summary": f"Temperature on the structural mesh: {T.min():.5g} to {T.max():.5g} at {len(T)} nodes",
        })  # fmt: skip
    if revisar and error is None:
        escena["revision"] = _revisar(revisar, espacio, vigia.modelos, escena["modelos"], lugar, nombres)
    if resultados and error is None:
        _escribir_resultados(vigia, nombres, apartado, *resultados)
    with open(salida, "wb") as f:
        pickle.dump(escena, f, protocol=pickle.HIGHEST_PROTOCOL)
    return error is None


def _revisar(orden, espacio, modelos, escenas, lugar, nombres):
    """Hace una búsqueda y describe lo encontrado con los números y nombres de la escena."""
    try:
        hallazgos = eval(orden, dict(espacio))
    except Exception as e:
        texto = str(e) if isinstance(e, ModelError) else "".join(traceback.format_exception_only(e)).strip()
        print(f"✗ {texto}", file=sys.stderr, flush=True)
        return {"error": texto, "hallazgos": [], "modelo": 0}
    r, k, nombre = [], 0, lambda c: nombres.get(id(c)) or f"{escenas[k]['variable']}.bodies[{c.model.bodies.index(c)}]"
    for h in hallazgos:
        m = (h.surfaces or h.bodies[0]).model
        k = lugar[id(m)]
        if h.surfaces:
            r.append(_suelto(h, nombres.get(id(h.surfaces)) or f"{escenas[k]['variable']}.surfaces[{m.surfaces.index(h.surfaces)}]"))
            continue
        escritos = [nombre(c) for c in h.bodies]
        texto = h.text
        for c, e in zip(h.bodies, escritos):
            texto = texto.replace(c.name, f"\0{escritos.index(e)}", 1)
        for i, e in enumerate(escritos):
            texto = texto.replace(f"\0{i}", e)
        region = h.faces or h.edges
        ids = sorted(region.ids) if region else []
        r.append({
            "clase": h.kind, "valor": h.value, "texto": texto, "cuerpos": escritos, "volumenes": [c.volume for c in h.bodies],
            "ids": [(region.dim, i) for i in sorted((h.shown or region).ids)] if region else [],
            "punto": h.point, "dibujo": h.drawing,
            "igual": h.matched, "problema": h.problem,
            "caras": [escenas[k]["expresiones"].get((region.dim, i)) for i in ids],
        })  # fmt: skip
    dato = {"error": None, "hallazgos": r, "modelo": k, "uniones": [], "encimados": []}
    if r and r[0]["clase"] in ("contact", "gap"):
        # Lo que ya está unido se mueve y se une en grupo; lo que se encima no se puede unir.
        dato["uniones"] = [[nombre(c) for c in h.bodies] for h in m.find_connections()]
        if r[0]["clase"] == "contact":
            dato["encimados"] = [[nombre(c) for c in h.bodies] for h in m.find_interference()]
    return dato


def _suelto(h, escrito):
    """Un hallazgo entre las superficies importadas. Se señala por sus aristas, si las tiene, o por sus caras."""
    caras, aristas = h.surfaces.drawn
    return {
        "clase": h.kind, "valor": h.value, "texto": h.text, "cuerpos": [], "volumenes": [], "igual": False, "problema": h.problem,
        "ids": [(1, aristas[e]) for e in h.lines] or [(2, caras[k]) for k in h.pieces], "caras": [],
        "superficies": escrito, "piezas": list(h.pieces), "todas": set(h.pieces) == set(h.surfaces.pieces), "cierra": h.closes > 0, "tolerancia": h.tolerance,
    }  # fmt: skip


def _correr(codigo, archivo, modo, apartado, guardados, de_verdad):
    """Ejecuta el script. Devuelve (vigía, variables, error, si faltó un resultado que se saltó)."""
    espacio = {"__name__": "__main__", "__file__": str(archivo)}
    error, falta = None, False
    sys.path.insert(0, str(archivo.parent))
    vigia = Vigia(codigo, str(archivo), modo, apartado, guardados, de_verdad)
    try:
        with vigia:
            try:
                exec(compile(codigo, str(archivo), "exec"), espacio)
            except Alto:
                pass
            except HaceFalta:
                falta = True
            if not (falta or vigia.falta):
                vigia.terminar()
    except SystemExit as e:
        if e.code not in (None, 0):
            error = {"texto": f"the script ended with sys.exit({e.code!r})", "linea": None}
    except BaseException as e:
        error = _describir(e, str(archivo))
    finally:
        if str(archivo.parent) in sys.path:
            sys.path.remove(str(archivo.parent))
    if error and not vigia.falta:
        print(f"✗ {error['texto']}", file=sys.stderr, flush=True)
    return vigia, espacio, error, falta or vigia.falta


def _nombres(espacio):
    """{id del objeto: cómo se escribe en el script}, también dentro de listas como `partes[0]`."""
    r = {}
    propios = {k: v for k, v in espacio.items() if not k.startswith("_")}
    for k, v in propios.items():
        r.setdefault(id(v), k)
    for k, v in propios.items():
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                r.setdefault(id(x), f"{k}[{i}]")
    return r


def _describir(e, archivo):
    linea = e.lineno if isinstance(e, SyntaxError) and e.filename == archivo else None
    for marco in traceback.extract_tb(e.__traceback__):
        if marco.filename == archivo:
            linea = marco.lineno
    if isinstance(e, ModelError):
        texto = str(e)
    elif isinstance(e, SyntaxError):
        texto = f"syntax error: {e.msg}"
    elif isinstance(e, KeyboardInterrupt):
        texto = "execution interrupted"
    else:
        texto = "".join(traceback.format_exception_only(e)).strip()
    return {"texto": f"Line {linea}: {texto}" if linea else texto, "linea": linea}


# ---- sólidos -------------------------------------------------------------------
def _solido(m, variable, nombres, modo=""):
    mallas = m._mallas(parciales=modo == "solidos")
    escena = {
        "kind": "solido",
        "variable": variable,
        "bodies": [
            {
                "variable": nombres.get(id(c), ""), "name": c.name, "ids": sorted(c.ids), "volume": c.volume,
                "faces": _caras_de(m, c), "material": _material_de(m, c), "lugar": k,
            }  # fmt: skip
            for k, c in enumerate(m.bodies)
            if c.ids
        ],
        "materials": list(m.materials),
        "marcas": _marcas(m),
        "uniones": _uniones(m),
        # Por análisis; la de un script que no los separa va con la clave vacía.
        "mallas": {a or "": _malla(x) for a, x in mallas.items()},
    }
    escena.update(_geometria(m, escena["bodies"], variable))
    escena["surfaces"] = [{"name": s.name, "faces": len(s)} for s in m.surfaces if len(s)]
    if escena["surfaces"]:
        _dibujar_sueltas(m, escena)
    return escena


def _dibujar_sueltas(m, escena):
    """Agrega al dibujo las superficies importadas. Sus caras y aristas llevan números negativos: no son de Gmsh."""
    from .. import reparacion

    n = 0
    for s in m.surfaces:
        if not len(s):
            continue
        ks = sorted(s.pieces)
        puntos, triangulos, cara, segmentos, arista, cuales = reparacion.dibujar([s.pieces[k] for k in ks], s.size)
        base = len(escena["points"])
        escena["points"] = np.vstack([escena["points"], puntos])
        for clave, x in (("triangles", triangulos + base), ("cara", -(cara + n + 1)), ("segmentos", segmentos + base),
                         ("arista", -(arista + n + 1))):  # fmt: skip
            escena[clave] = np.concatenate([escena[clave], x])
        s.drawn = {k: -(i + n + 1) for i, k in enumerate(ks)}, reparacion.Mapa((e, -(i + n + 1)) for i, e in enumerate(cuales))
        n += max(len(ks), len(cuales))


def _caras_de(m, cuerpo):
    import gmsh

    m._activar()
    return sorted({t for _, t in gmsh.model.getBoundary([(3, i) for i in cuerpo.ids], False, False)})


def _material_de(m, cuerpo):
    nombres = {m._material_de[i] for i in cuerpo.ids if i in m._material_de}
    if not nombres and len(m.materials) == 1:
        nombres = set(m.materials)
    return ", ".join(sorted(nombres))


def _marcas(m):
    """Qué caras, aristas y puntos llevan cada apoyo y cada carga."""
    titulos = {
        "pressure": "Pressure", "traction": "Traction", "force": "Force", "moment": "Moment",
        "temperature": "Temperature", "convection": "Convection", "heat_flux": "Heat flux", "heat_flow": "Heat flow",
    }  # fmt: skip
    r = [("support", "Support " + " ".join(n), z) for z, n, _ in m._apoyos]
    r += [("load", titulos[t], z) for z, t, _ in m._cargas]
    r += [("termica", titulos[t], z) for t, z, *_ in m._termicas if t != "heat_generation"]
    return [{"clase": c, "titulo": t, "region": z.texto, "dim": z.dim, "ids": sorted(z.ids)} for c, t, z in r]


def _uniones(m):
    """Las uniones entre mallas distintas y las caras o aristas que juntan."""
    r = []
    for a, b, maxima, texto in m._uniones:
        try:
            partes = m._partes_de_union(a, b, maxima)
        except ModelError:  # uno de los cuerpos ya no existe; se avisa al mallar
            partes = []
        r.append({"titulo": texto, "ids": [(x.dim, i) for x in partes for i in sorted(x.ids)]})
    return r


def _malla(malla):
    from ..mesh import ORDEN_VTK, TIPOS_VTK

    return {
        "points": malla.nodes,
        "bloques": [(TIPOS_VTK[b.kind], b.con[:, ORDEN_VTK.get(b.kind, slice(None))], b.body) for b in malla.bloques],
        "quality": malla.quality,
    }


def _geometria(m, cuerpos, variable):
    """Triángulos de cada cara y polilíneas de cada arista, solo para dibujar y elegir."""
    import gmsh

    vivos = set().union(*(c["ids"] for c in cuerpos)) if cuerpos else set()
    vacia = {"points": np.zeros((0, 3)), "triangles": np.zeros((0, 3), int), "cara": np.zeros(0, int)}
    vacia.update(segmentos=np.zeros((0, 2), int), arista=np.zeros(0, int), vertices={}, expresiones={}, dimensions={})
    if not vivos:
        return vacia
    m._activar()
    dt = [(3, i) for i in vivos]
    caras = sorted({t for _, t in gmsh.model.getBoundary(dt, False, False)})
    aristas = sorted({t for f in caras for _, t in gmsh.model.getBoundary([(2, f)], False, False)})
    vertices = sorted({t for a in aristas for _, t in gmsh.model.getBoundary([(1, a)], False, False)})
    cajas = np.array([gmsh.model.occ.getBoundingBox(*x) for x in dt])
    talla = float(np.linalg.norm(cajas[:, 3:].max(0) - cajas[:, :3].min(0)))

    mm, opcion = gmsh.model.mesh, gmsh.option.setNumber
    mm.clear()
    mm.removeConstraints()
    for t in mm.field.list():
        mm.field.remove(t)
    opcion("Mesh.MeshSizeMax", talla / 12)
    opcion("Mesh.MeshSizeMin", talla / 2000)
    opcion("Mesh.MeshSizeExtendFromBoundary", 0)
    opcion("Mesh.MeshSizeFromCurvature", 30)
    opcion("General.AbortOnError", 0)
    try:
        mm.generate(2)
    except Exception as e:
        print(f"The whole geometry could not be drawn: {e}", file=sys.stderr)
    finally:
        opcion("General.AbortOnError", 2)
    etiquetas, xyz, _ = mm.getNodes()
    lugar = np.zeros(int(etiquetas.max(initial=0)) + 1, int)
    lugar[etiquetas.astype(int)] = np.arange(len(etiquetas))

    def leer(dim, ids, tipo, n):
        con, de = [np.zeros((0, n), int)], [np.zeros(0, int)]
        for i in ids:
            nodos = lugar[mm.getElementsByType(tipo, i)[1].astype(int)].reshape(-1, n)
            con.append(nodos)
            de.append(np.full(len(nodos), i))
        return np.concatenate(con), np.concatenate(de)

    triangulos, cara = leer(2, caras, 2, 3)
    segmentos, arista = leer(1, aristas, 1, 2)
    mm.clear()
    medida = gmsh.model.occ.getMass
    return {
        "points": xyz.reshape(-1, 3),
        "triangles": triangulos,
        "cara": cara,
        "segmentos": segmentos,
        "arista": arista,
        "vertices": {i: np.array(gmsh.model.getValue(0, i, [])) for i in vertices},
        "dimensions": {(d, i): medida(d, i) for d, ids in ((2, caras), (1, aristas)) for i in ids},
        "expresiones": {
            **_expresiones(m, 2, caras, cuerpos, variable, talla),
            **_expresiones(m, 1, aristas, cuerpos, variable, talla),
            **_expresiones(m, 0, vertices, cuerpos, variable, talla),
        },
    }


def _numero(v, talla):
    """Número corto que no pierde precisión respecto al tamaño del modelo."""
    v = round(float(v), max(0, 8 - int(np.floor(np.log10(talla)))))
    return repr(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)


def _expresiones(m, dim, ids, cuerpos, variable, talla):
    """{(dim, id): texto} con una selección del script que da justo esa entidad.

    Prefiere filtros que siguen valiendo si cambian las medidas, como x="max".
    """
    import gmsh

    tol = 1e-6 * talla
    metodo = {2: "faces", 1: "edges", 0: "points"}[dim]
    muestra = {i: m._muestra(dim, i) for i in ids}
    interiores = set()
    if dim == 2:
        interiores = set(m._interiores(set().union(*(c["ids"] for c in cuerpos))))
    centro = {i: muestra[i][0] if dim == 0 else np.array(gmsh.model.occ.getCenterOfMass(dim, i)) for i in ids}
    radio = {i: _radio(m, dim, i) for i in ids}
    # Entidades de cada cuerpo con variable, para poder escribir m.caras(pieza, ...).
    de = {"": set(ids)}
    for c in cuerpos:
        if c["variable"]:
            t = {f for _, f in gmsh.model.getBoundary([(3, i) for i in c["ids"]], False, False)}
            for d in range(2, dim, -1):
                t = {x for i in t for _, x in gmsh.model.getBoundary([(d, i)], False, False)}
            de[c["variable"]] = t
    grupos = {}
    for cuerpo, propias in de.items():
        for k, eje in enumerate("xyz"):
            planas = {i: muestra[i][:, k].mean() for i in propias if np.ptp(muestra[i][:, k]) <= tol}
            if not planas:
                continue
            for texto, v in (("min", min(planas.values())), ("max", max(planas.values()))):
                grupos[cuerpo, f'{eje}="{texto}"'] = {i for i, x in planas.items() if abs(x - v) <= tol}
        for i in propias:
            if radio[i]:
                texto = f"radius={_numero(radio[i], talla)}"
                grupos[cuerpo, texto] = {j for j in propias if radio[j] and abs(radio[j] / radio[i] - 1) < 1e-4}
    unicas = {}
    # Con pocos filtros mejor; el radio al final, porque es una medida que puede cambiar.
    for i in ids:
        for cuerpo, propias in de.items():
            if i not in propias:
                continue
            filtros = []
            for eje in "xyz":
                f = next((f for t in ("min", "max") if i in grupos.get((cuerpo, f := f'{eje}="{t}"'), ())), None)
                filtros += [f] * bool(f)
            if radio[i]:
                filtros.append(f"radius={_numero(radio[i], talla)}")
            for n in range(1, len(filtros) + 1):
                for juntos in itertools.combinations(filtros, n):
                    g = set.intersection(*(grupos[cuerpo, f] for f in juntos))
                    if i not in interiores:
                        g = g - interiores
                    if g == {i}:
                        partes = [cuerpo] * bool(cuerpo) + ["internal=True"] * (i in interiores) + [*juntos]
                        unicas[i] = f"{variable}.{metodo}({', '.join(partes)})"
                        break
                if i in unicas:
                    break
            if i in unicas:
                break
    for i in ids:
        if i not in unicas:
            # Última opción: el lugar de su centro. Si dos coinciden, se separan por el cuerpo o el radio.
            for cuerpo, propias in de.items():
                if i in propias and (partes := _por_lugar(i, propias, centro, radio, interiores, talla)):
                    unicas[i] = f"{variable}.{metodo}({', '.join([cuerpo] * bool(cuerpo) + partes)})"
                    break
    return {(dim, i): e for i, e in unicas.items()}


def _por_lugar(i, propias, centro, radio, interiores, talla):
    otras = [j for j in propias if j != i]
    d = dict(zip(otras, np.linalg.norm(np.array([centro[j] for j in otras]).reshape(-1, 3) - centro[i], axis=1)))
    partes = ["internal=True"] if i in interiores else []
    juntas = [j for j in otras if d[j] <= 1e-4 * talla and (partes or j not in interiores)]
    if juntas:
        if not radio[i] or any(radio[j] and abs(radio[j] / radio[i] - 1) < 1e-4 for j in juntas):
            return None
        partes.append(f"radius={_numero(radio[i], talla)}")
    cerca = min((x for j, x in d.items() if j not in juntas), default=talla) / 3
    p = ", ".join(_numero(v, talla) for v in centro[i])
    return [*partes, f"near=(({p}), {cerca:.3g})"]


def _radio(m, dim, i):
    import gmsh

    if dim == 0 or gmsh.model.getType(dim, i) not in ("Cylinder", "Sphere", "Circle"):
        return None
    medio = m._medio(dim, i)
    if dim == 1:
        curva = abs(gmsh.model.getCurvature(1, i, medio)[0])
    else:
        a, b = gmsh.model.getPrincipalCurvatures(i, medio)[:2]
        curva = max(abs(a[0]), abs(b[0]))
    return float(f"{1 / curva:.8g}") if curva > 0 else None


# ---- barras ----------------------------------------------------------------------
def _barras(m, variable):
    return {
        "kind": "barras",
        "variable": variable,
        "points": np.array(list(m.nodes.values())).reshape(-1, 3),
        "elements": np.array([(e.i - 1, e.j - 1) for e in m.elements.values()], int).reshape(-1, 2),
        "clases": [e.kind for e in m.elements.values()],
        "apoyados": sorted({n - 1 for n, _ in (*m.fijos, *m.resortes)}),
        "cargas": {n - 1: np.asarray(f, float) for n, f in m.cargas.items()},
        "materials": list(m.materials),
        "sections": list(m.sections),
        "modulos": [x.E for x in m.materials.values()],
        **_forma_real(m),
    }


def _forma_real(m):
    """Con qué se dibuja cada elemento como sólido: sus ejes y el contorno de su sección, en ellos."""
    from ..seccion import girar

    contornos = {n: [girar(x, s.giro) for x in s.contorno] for n, s in m.sections.items()}
    nombre = {id(s): n for n, s in m.sections.items()}
    return {
        "axes": np.array([e.R for e in m.elements.values()]).reshape(-1, 3, 3),
        "contornos": contornos,
        "seccion_de": [nombre.get(id(e.section), "") for e in m.elements.values()],
    }


# ---- resultados ---------------------------------------------------------------------
def _resultado(r, titulo):
    from ..solidos import COMPONENTES, SolidResults, principales, von_mises
    from ..termico import ThermalResults

    if isinstance(r, ThermalResults):
        q = [r.heat_flux(t) for t in r.times] if r.is_transient else [r.heat_flux()]
        q = np.array(q, np.float32)
        campos = {"T": r.T, "q": np.linalg.norm(q, axis=2), "qx": q[..., 0], "qy": q[..., 1], "qz": q[..., 2]}
        return {
            "clase": "thermal", "titulo": titulo, "mesh": _malla(r.mesh), "campos": campos,
            "times": r.times if r.is_transient else None, "summary": r.summary(),
        }  # fmt: skip
    if isinstance(r, SolidResults):
        s = r.stress()
        campos = {"vm": von_mises(s), "u": np.linalg.norm(r.u, axis=1)}
        campos.update({f"u{e}": r.u[:, k] for k, e in enumerate("xyz")})
        campos.update({n: s[:, k] for n, k in COMPONENTES.items()})
        campos.update(zip(("s1", "s2", "s3"), principales(s).T))
        if r.T is not None:
            campos["T"] = r.T
        return {
            "clase": "solido", "titulo": titulo, "mesh": _malla(r.mesh), "campos": campos, "u": r.u,
            "reactions": r.reactions, "times": None, "summary": r.summary(),
        }  # fmt: skip
    m, n = r.model, 21
    puntos, u, campos = [], [], {k: [] for k in ("N", "Vy", "Vz", "T", "My", "Mz")}
    for k, e in m.elements.items():
        d = r.diagram(k, n)
        puntos.append(m.nodes[e.i] + np.outer(d["x"] / e.L, m.nodes[e.j] - m.nodes[e.i]))
        u.append(np.column_stack([d["u"], d["v"], d["w"]]) @ e.R)
        for c, lista in campos.items():
            lista.append(d[c])
    campos = {c: np.concatenate(v) if v else np.zeros(0) for c, v in campos.items()}
    u = np.concatenate(u) if u else np.zeros((0, 3))
    campos = {"u": np.linalg.norm(u, axis=1), **campos}
    return {
        "clase": "barras", "titulo": titulo, "points": np.concatenate(puntos) if puntos else np.zeros((0, 3)),
        "por_elemento": n, "u": u, "campos": campos, "times": None, "summary": r.summary(),
        **_forma_real(m),
    }  # fmt: skip


def main(argv):
    modo, archivo, salida, original, apartado, guardados, carpeta, revisar = (*argv, *[""] * 8)[:8]
    sys.dont_write_bytecode = True  # el script no debe dejar archivos junto al modelo
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", line_buffering=True)
    bien = ejecutar(
        archivo, salida, modo, original or None, apartado, guardados or None, carpeta or None, revisar or None
    )  # fmt: skip
    return 0 if bien else 1
