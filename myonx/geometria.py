"""Geometría paramétrica, malla y análisis de sólidos 3D con Gmsh y OpenCASCADE."""

from __future__ import annotations

import copy
import itertools
import math
import time
from pathlib import Path

import gmsh
import numpy as np

from . import soldadura, solidos, termico, uniones, vigas
from .archivos import localizar
from .errores import ModelError
from .huella import huella, huella_geometria
from .informe import con_advertencias, informar
from .mallador import ALGORITMO_2D, ALGORITMO_3D, Ajustes, Mallador, avances, ensamblar
from .piezas import Piezas, Topologia
from .propiedades import MaterialSolido, Pelicula, Serie
from .revision import CERO, DESVIO, Revision, Sueltas, _cerca, caras_de, distancia, sin_caras
from .salida import leer_termico

EJES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
GDL = ("ux", "uy", "uz")
ANALISIS = ("thermal", "structural")
_contador = itertools.count(1)


def _vector(v, name="vector"):
    if isinstance(v, str):
        if v.lower() not in EJES:
            raise ModelError(f'{name} must be "x", "y", "z" or three numbers')
        return np.array(EJES[v.lower()])
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ModelError(f"{name} must have three finite numbers")
    return a


def _unitario(v, name="direction"):
    a = _vector(v, name)
    n = np.linalg.norm(a)
    if n == 0:
        raise ModelError(f"{name} cannot be zero")
    return a / n


def _positivo(name, v):
    if not (math.isfinite(v) and v > 0):
        raise ModelError(f"{name} must be greater than zero, and it is {v!r}")
    return float(v)


class Body:
    """Reference to a body. It stays valid after splitting, uniting or moving it."""

    def __init__(self, model, ids, name):
        self.model, self.ids, self.name = model, set(ids), name

    def __repr__(self):
        return f"<Body {self.name}>"

    @property
    def volume(self):
        self.model._activar()
        return sum(gmsh.model.occ.getMass(3, i) for i in self.ids)

    @property
    def center(self):
        self.model._activar()
        m = [(gmsh.model.occ.getMass(3, i), gmsh.model.occ.getCenterOfMass(3, i)) for i in self.ids]
        return sum(v * np.array(c) for v, c in m) / sum(v for v, _ in m)

    @property
    def box(self):
        """(minimum, maximum) of its bounding box."""
        self.model._activar()
        c = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in self.ids])
        return c[:, :3].min(0), c[:, 3:].max(0)

    def faces(self, **filtros):
        return self.model.faces(self, **filtros)

    def edges(self, **filtros):
        return self.model.edges(self, **filtros)


def _giro(e, a):
    """Matriz de un giro de `a` radianes alrededor de la dirección e."""
    K = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class Selection:
    """Faces, edges or points that meet a condition.

    The condition is evaluated when it is used, so it stays valid if the geometry changes.
    Combine them with +, - and &.
    """

    def __init__(self, model, dim, buscar, texto):
        self.model, self.dim, self._buscar, self.texto = model, dim, buscar, texto

    def __repr__(self):
        return f"<{self.texto}>"

    @property
    def ids(self):
        self.model._activar()
        return set(self._buscar())

    def __len__(self):
        return len(self.ids)

    def _con(self, otra, op, signo):
        if not isinstance(otra, Selection) or otra.dim != self.dim or otra.model is not self.model:
            raise ModelError("only selections of the same type and model can be combined")
        return Selection(
            self.model, self.dim, lambda: op(self.ids, otra.ids), f"{self.texto} {signo} {otra.texto}"
        )

    def __add__(self, otra):
        return self._con(otra, set.union, "+")

    def __sub__(self, otra):
        return self._con(otra, set.difference, "-")

    def __and__(self, otra):
        return self._con(otra, set.intersection, "&")

    @property
    def measure(self):
        """Area of the faces or length of the edges."""
        return sum(gmsh.model.occ.getMass(self.dim, i) for i in self.ids)


class Surfaces:
    """Imported faces that do not form a solid yet. Join them with `stitch`.

    `pieces` is {number: face}. The numbers do not change when other faces are joined or removed.
    """

    def __init__(self, model, name, caras):
        from . import reparacion

        self.model, self.name = model, name
        self.pieces = dict(enumerate(caras))
        self.drawn = {}, {}  # números con que la ventana dibuja sus caras y sus aristas
        p = np.vstack([reparacion.puntos_de(e) for f in caras for e in reparacion.aristas_de(f)])
        self.size = float(np.linalg.norm(np.ptp(p, axis=0)))
        self.tolerance = max(1e-5 * self.size, 1e-7)  # separación que se debe solo a cómo se escribió el archivo

    def __repr__(self):
        return f"<Surfaces {self.name}: {len(self.pieces)} faces>"

    def __len__(self):
        return len(self.pieces)

    def groups(self, pieces=None):
        """Lists of faces that are already joined; with `pieces`, only the groups that contain them."""
        from . import reparacion

        r = []
        for k, f in self.pieces.items():
            suyas = reparacion.Mapa((e, True) for e in reparacion.aristas_de(f))
            tocan = [g for g in r if any(e in suyas for e in g[1])]
            r = [g for g in r if not any(g is t for t in tocan)]
            r.append((sum((g[0] for g in tocan), [k]), sum((g[1] for g in tocan), [e for e, _ in suyas.items()])))
        return [sorted(g) for g, _ in r if pieces is None or set(g) & set(pieces)]


class SolidModel:
    """3D solids: geometry, mesh, loads and linear static or thermal solution.

    Use any consistent system of units. Two touching bodies are not bonded until you
    join them with `bond` (each keeps its material) or `unite`.
    """

    _con_unidad = False  # si ya se importó un archivo pidiendo una unidad
    _guardadas = None  # mallas de corridas anteriores: un objeto con leer(clave) y guardar(clave, dato)

    def __init__(self, name="model"):
        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            gmsh.option.setNumber("General.Terminal", 0)
        self._nombre = f"{name}-{next(_contador)}"
        gmsh.model.add(self._nombre)
        self.bodies: list[Body] = []
        self.surfaces: list[Surfaces] = []  # caras importadas que no forman un sólido
        self.materials: dict[str, MaterialSolido] = {}
        self._material_de: dict[int, str] = {}  # por volumen
        self._descendientes: dict[int, list[int]] = {}
        self._apoyos, self._cargas = [], []
        self._termicas = []
        self._temperatura = None
        self._gravedad = np.zeros(3)
        self._uniones = []  # [(una parte, la otra, holgura mayor, texto)]: mallas distintas que se mueven juntas
        self._cordones = []  # [(cordón de soldadura, cuerpo del que toma el material, talla de su malla, sus uniones)]
        self._limpiar_malla_opciones()
        self._malla = None  # la de todos los sólidos; None si falta alguno o cambió un ajuste
        self._piezas, self._separados = Piezas(), frozenset()  # lo mallado, y qué volúmenes se pidieron aparte
        self._diagonal = None  # de la caja que encierra al modelo
        self._en_gmsh = None  # las piezas de la malla que tiene Gmsh
        self._analisis = None  # análisis en curso; None antes de llamar a `analisis`
        self._otros = {}  # {análisis: (ajustes, mallas)} de los que no están en curso

    def close(self):
        """Frees the memory of Gmsh. Results already computed stay valid."""
        self._activar()
        gmsh.model.remove()

    def _activar(self):
        try:
            gmsh.model.setCurrent(self._nombre)
        except Exception:
            raise ModelError("this model is already closed") from None

    # ---- cuerpos básicos ---------------------------------------------------
    def _nuevo(self, crear, name):
        self._activar()
        try:
            ids = crear()
        except Exception as e:
            raise ModelError(f"could not create {name}: {e}") from None
        return self._registrar([ids] if isinstance(ids, int) else ids, name)

    def _registrar(self, ids, name):
        self._olvidar_mallas()
        gmsh.model.occ.synchronize()
        c = Body(self, ids, f"{name} {len(self.bodies) + 1}")
        self.bodies.append(c)
        return c

    def box(self, corner, dimensions):
        """Block of `dimensions` (dx, dy, dz) from `corner`."""
        p, d = _vector(corner), _vector(dimensions)
        for v in d:
            _positivo("each dimension", v)
        return self._nuevo(lambda: gmsh.model.occ.addBox(*p, *d), "box")

    def cylinder(self, base, axis, radius, height=None, angle=360):
        """Cylinder from the center of its `base`. Without `height`, it is as long as `axis`."""
        p, d = _vector(base), _vector(axis)
        if height is not None:
            d = _unitario(d) * _positivo("height", height)
        _positivo("radius", radius)
        return self._nuevo(
            lambda: gmsh.model.occ.addCylinder(*p, *d, radius, angle=math.radians(angle)), "cylinder"
        )

    def cone(self, base, axis, radius1, radius2):
        p, d = _vector(base), _vector(axis)
        return self._nuevo(lambda: gmsh.model.occ.addCone(*p, *d, radius1, radius2), "cone")

    def sphere(self, center, radius):
        p = _vector(center)
        _positivo("radius", radius)
        return self._nuevo(lambda: gmsh.model.occ.addSphere(*p, radius), "sphere")

    def torus(self, center, radius, tube_radius):
        p = _vector(center)
        return self._nuevo(lambda: gmsh.model.occ.addTorus(*p, radius, tube_radius), "torus")

    def elliptic_cylinder(self, center, radius_x, radius_y, height):
        """Cylinder with an elliptical base in the X-Y plane, extruded along Z."""
        p = _vector(center)
        _positivo("radius_x", radius_x), _positivo("radius_y", radius_y), _positivo("height", height)

        def crear():
            o = gmsh.model.occ
            giro = 0 if radius_x >= radius_y else math.pi / 2
            s = o.addDisk(*p, max(radius_x, radius_y), min(radius_x, radius_y))
            o.rotate([(2, s)], *p, 0, 0, 1, giro)
            return self._extruir(s, (0, 0, height))

        return self._nuevo(crear, "elliptic cylinder")

    @staticmethod
    def _extruir(superficie, v):
        r = gmsh.model.occ.extrude([(2, superficie)], *v)
        gmsh.model.occ.remove([(2, superficie)])
        return [t for d, t in r if d == 3]

    @staticmethod
    def _poligono(profile, holes=()):
        o = gmsh.model.occ
        lazos = []
        for c in (profile, *holes):
            pts = [o.addPoint(*_vector((*p, 0) if len(p) == 2 else p)) for p in c]
            if len(pts) < 3:
                raise ModelError("a profile needs at least three points")
            lineas = [o.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]
            lazos.append(o.addCurveLoop(lineas))
        return o.addPlaneSurface(lazos)

    def extrude(self, profile, vector, holes=()):
        """Extrudes a polygon, given by points (x, y) or (x, y, z), along `vector`."""
        v = _vector(vector)
        return self._nuevo(lambda: self._extruir(self._poligono(profile, holes), v), "extrusion")

    def revolve(self, profile, point, axis, angle=360, holes=()):
        """Rotates a polygon about the axis through `point`."""
        p, e = _vector(point), _unitario(axis)

        def crear():
            # En dos mitades: así ninguna cara se cierra sobre sí misma.
            partes, o = [], gmsh.model.occ
            steps = 2 if angle > 180 else 1
            a = math.radians(angle) / steps
            for k in range(steps):
                s = self._poligono(profile, holes)
                if k:
                    o.rotate([(2, s)], *p, *e, a * k)
                partes += [(3, t) for d, t in o.revolve([(2, s)], *p, *e, a) if d == 3]
                o.remove([(2, s)])
            if steps == 1:
                return [t for _, t in partes]
            return [t for d, t in o.fuse(partes[:1], partes[1:])[0] if d == 3]

        return self._nuevo(crear, "revolution")

    def import_cad(self, file, unit=None):
        """Imports the solids of a STEP, IGES or BREP file and returns a list of bodies.

        `unit` ("M", "MM", "INCH") converts the dimensions of the file; without it the
        numbers are kept. Faces that belong to no solid are added to `surfaces`: join them
        with `stitch`.
        """
        ruta = Path(file)
        if not ruta.is_file():
            raise ModelError(f"file not found: {file}")
        self._activar()
        o, antes = gmsh.model.occ, set(gmsh.model.occ.getEntities())
        # Sin pedir unidad, OpenCASCADE conservaría la que se pidió para otro archivo.
        gmsh.option.setString("Geometry.OCCTargetUnit", unit or ("MM" if SolidModel._con_unidad else ""))
        SolidModel._con_unidad = SolidModel._con_unidad or bool(unit)
        try:
            ids = [t for d, t in o.importShapes(str(ruta), highestDimOnly=False) if d == 3]
            o.synchronize()
            sueltas = self._sueltas(antes)
        except Exception as e:
            o.remove([x for x in o.getEntities() if x not in antes], recursive=True)
            o.synchronize()
            raise ModelError(f"could not read {ruta.name}: {e}") from None
        finally:
            gmsh.option.setString("Geometry.OCCTargetUnit", "")
        if not ids and not sueltas:
            raise ModelError(f"{ruta.name} contains no solids or surfaces")
        if sueltas:
            self.surfaces.append(Surfaces(self, ruta.stem, sueltas))
            informar(f"{ruta.name}: {len(sueltas)} faces do not form a solid. Join them with Stitch")
        return [self._registrar([i], ruta.stem) for i in dict.fromkeys(ids)]

    @staticmethod
    def _sueltas(antes):
        """Saca de Gmsh lo importado que no es de ningún volumen y devuelve sus caras."""
        g = gmsh.model
        nuevas = [x for x in g.occ.getEntities() if x not in antes and x[0] < 3]
        libres = {d: [x for x in nuevas if x[0] == d and not len(g.getAdjacencies(*x)[0])] for d in range(3)}
        caras = []
        if libres[2]:
            from . import reparacion

            todas = reparacion.partes(reparacion.desde_gmsh(), reparacion.CARA)
            pedidas = {t for _, t in libres[2]}
            suyas = reparacion.emparejar(todas, sorted(t for _, t in g.getEntities(2)), 2)
            caras = [f for f, t in suyas.items() if t in pedidas]
        for d in (2, 1, 0):
            vivos = set(g.occ.getEntities())
            g.occ.remove([x for x in libres[d] if x in vivos], recursive=True)
        g.occ.synchronize()
        return caras

    def export_cad(self, file):
        """Saves the geometry (.step, .brep) or the mesh (.msh, .stl, .inp, ...)."""
        self._activar()
        p = self._piezas
        if Path(file).suffix.lower() not in (".step", ".stp", ".brep", ".iges", ".igs") and p.volumenes and self._en_gmsh is not p:
            # Gmsh tiene la malla de otro análisis, o ninguna si esta se leyó de una corrida anterior.
            ensamblar(p, Topologia(), p.order)
            self._en_gmsh = p
        gmsh.write(str(file))

    # ---- operaciones ---------------------------------------------------------
    def _lista(self, bodies):
        planos = []
        for c in bodies:
            planos += self._lista(c) if isinstance(c, (list, tuple)) else [c]
        for c in planos:
            if not isinstance(c, Body) or c.model is not self:
                raise ModelError(f"{c!r} is not a body of this model")
            if not c.ids:
                raise ModelError(f"{c.name} no longer exists: it was consumed by another operation")
        return list(dict.fromkeys(planos))

    @staticmethod
    def _dt(bodies):
        return [(3, i) for i in sorted(set().union(*(c.ids for c in bodies)))]

    def _booleana(self, op, objetos, tools, **opciones):
        """Aplica la operación, conserva las caras pegadas y actualiza las referencias."""
        self._activar()
        entrada = objetos + tools
        pares = self._pares()
        try:
            _, mapa = op(objetos, tools, **opciones)
        except Exception as e:
            raise ModelError(f"the geometric operation failed: {e}") from None
        self._reemplazar({t: [x for d, x in m if d == 3] for (d3, t), m in zip(entrada, mapa) if d3 == 3})
        self._volver_a_pegar(pares)
        return mapa

    def _reemplazar(self, nuevos):
        """Cambia volúmenes por los que resultaron de ellos, en cuerpos y materiales."""
        gmsh.model.occ.synchronize()
        self._olvidar_mallas()
        for c in self.bodies:
            c.ids = set().union(*(nuevos.get(i, [i]) for i in c.ids), set())
        self._material_de = {i: m for v, m in self._material_de.items() for i in nuevos.get(v, [v])}
        self._descendientes = nuevos
        if set().union(*(c.ids for c in self.bodies), set()) != {t for _, t in gmsh.model.getEntities(3)}:
            raise ModelError("Gmsh returned an incomplete result for the geometric operation")

    def _pares(self):
        """Parejas de volúmenes que comparten alguna cara."""
        return {frozenset(p) for p in self._interiores(set().union(*(c.ids for c in self.bodies), set())).values()}

    def _volver_a_pegar(self, pares, juntar=()):
        """Repone las uniones que la última operación deshizo, y pega los volúmenes de `juntar`.

        Una operación solo conoce los cuerpos que recibe. Si cambia una cara pegada, el
        vecino se queda con la anterior y la unión se pierde.
        """
        nuevos = self._descendientes
        actuales = [[nuevos.get(i, [i]) for i in p] for p in pares]
        permitidos = {frozenset((i, j)) for a, b in actuales for i in a for j in b}
        for grupo in (*nuevos.values(), juntar):
            permitidos |= {frozenset(p) for p in itertools.combinations(grupo, 2)}
        # Todo lo que está pegado, directa o indirectamente, a un volumen que cambió.
        grupo = {i for v in nuevos.values() for i in v} | set(juntar)
        crece = True
        while crece:
            crece = [p for p in permitidos if len(p & grupo) == 1]
            grupo |= set().union(*crece)
        if len(grupo) > 1 and any(p <= grupo for p in permitidos):
            dt = [(3, i) for i in sorted(grupo)]
            antes = sum(gmsh.model.occ.getMass(*x) for x in dt)
            _, mapa = gmsh.model.occ.fragment(dt[:1], dt[1:])
            cambio = {t: [x for d, x in m if d == 3] for (_, t), m in zip(dt, mapa)}
            self._reemplazar(cambio)
            despues = sum(gmsh.model.occ.getMass(3, i) for i in set().union(*cambio.values()))
            if despues < antes * (1 - 1e-6):
                raise ModelError("two bodies overlap; subtract one from the other or adjust their dimensions before bonding "
                                 "their faces")
            permitidos = {
                frozenset((i, j)) for a, b in map(tuple, permitidos) for i in cambio.get(a, [a]) for j in cambio.get(b, [b])
            }  # fmt: skip
        if self._pares() - permitidos:
            raise ModelError(
                "the operation would bond two touching bodies that were separate. Bond them all in a single "
                "call to bond, or perform the operation before bonding faces"
            )

    def unite(self, *bodies):
        """Merges several bodies into one, without boundaries and with the material of the first."""
        cs = self._lista(bodies)
        if len(cs) < 2:
            raise ModelError("unite needs at least two bodies")
        dt = [(3, i) for c in cs for i in sorted(c.ids)]
        dt = list(dict.fromkeys(dt))
        usados, primero = {i for _, i in dt}, set(cs[0].ids)
        # El resultado queda en el primer cuerpo y en los que lo contenían completo.
        contienen = [c for c in self.bodies if c.ids >= primero]
        self._activar()
        pares = self._pares()
        try:
            salida, _ = gmsh.model.occ.fuse(dt[:1], dt[1:])
        except Exception as e:
            raise ModelError(f"the geometric operation failed: {e}") from None
        for c in self.bodies:
            c.ids -= usados
        nuevos = [t for d, t in salida if d == 3]
        cs[0].ids |= set(nuevos)
        for c in contienen:
            c.ids |= set(nuevos)
        material = next((self._material_de[i] for i in sorted(primero) if i in self._material_de), None)
        for i in usados:
            self._material_de.pop(i, None)
        self._reemplazar({})
        if material:
            self._material_de.update(dict.fromkeys(nuevos, material))
        self._descendientes = dict.fromkeys(usados, nuevos)
        self._volver_a_pegar({p for p in pares if not p <= usados})
        return cs[0]

    def subtract(self, body, *tools, keep=False):
        """Removes from `body` the volume of the tools, which disappear unless `keep` is set."""
        (c,), hs = self._lista([body]), self._lista(tools)
        self._activar()
        # Se resta una copia: la herramienta conservada quedaría pegada al hueco sin pedirlo.
        dt = [self._copia(i) for _, i in self._dt(hs)] if keep else self._dt(hs)
        self._booleana(gmsh.model.occ.cut, self._dt([c]), dt)
        if not c.ids:
            raise ModelError("the subtraction left nothing of the body")
        return c

    @staticmethod
    def _copia(i):
        return gmsh.model.occ.copy([(3, i)])[0]

    def intersect(self, body, *others):
        """Leaves in `body` only the volume it shares with the others."""
        (c,), hs = self._lista([body]), self._lista(others)
        for h in hs:
            self._booleana(gmsh.model.occ.intersect, self._dt([c]), self._dt([h]))
            h.ids = set()
            if not c.ids:
                raise ModelError("the bodies do not intersect")
        return c

    def split(self, body, point, normal, bonded=True):
        """Cuts a body with a plane and returns the pieces, sorted along `normal`.

        With `bonded` the pieces stay joined at the cut; without it they are independent.
        The original reference covers all the pieces.
        """
        (c,) = self._lista([body])
        p, n = _vector(point, "point"), _unitario(normal, "normal")
        a, b = c.box
        lado = 4 * (np.linalg.norm(b - a) + np.linalg.norm((a + b) / 2 - p))
        o = gmsh.model.occ
        plano = o.addRectangle(p[0] - lado / 2, p[1] - lado / 2, p[2], lado, lado)
        axis = np.cross([0, 0, 1], n)
        if np.linalg.norm(axis) > 1e-12:
            o.rotate([(2, plano)], *p, *axis, math.atan2(np.linalg.norm(axis), n[2]))
        antes, volume = len(c.ids), c.volume
        if not bonded and any(p & c.ids for p in self._pares()):
            o.remove([(2, plano)], recursive=True)
            raise ModelError("to split with bonded=False, do it before bonding its faces to another body")
        limpiar = self._cortar(c, [(2, plano)])
        o.remove(limpiar, recursive=True)
        o.synchronize()
        if len(c.ids) == antes:
            raise ModelError("the plane does not cut the body")
        if not math.isclose(c.volume, volume, rel_tol=1e-6):
            raise ModelError("the split changed the volume of the body")
        if not bonded:
            # De uno en uno: copiados juntos conservarían la cara común.
            sueltos = {i: [self._copia(i)[1]] for i in c.ids}
            o.remove(self._dt([c]), recursive=True)
            self._reemplazar(sueltos)
        order = sorted(c.ids, key=lambda i: float(np.array(o.getCenterOfMass(3, i)) @ n))
        return [self._parte(c, i) for i in order]

    def _cortar(self, c, caras):
        """Corta y devuelve los pedazos de esas caras que quedaron fuera del cuerpo."""
        self._booleana(gmsh.model.occ.fragment, self._dt([c]), caras)
        usadas = {int(f) for _, i in gmsh.model.getEntities(3) for f in gmsh.model.getAdjacencies(3, i)[1]}
        return [(2, f) for _, f in gmsh.model.getEntities(2) if f not in usadas]

    def _parte(self, body, i):
        parte = Body(self, [i], f"{body.name}.{len(self.bodies) + 1}")
        self.bodies.append(parte)
        return parte

    def bond(self, *bodies):
        """Bonds the bodies at their touching faces; each one keeps its material.

        The mesh is continuous across the joint, as in a bonded contact. Returns the
        selection of bonded faces.
        """
        cs = self._lista(bodies)
        dt = self._dt(cs)
        if len(dt) < 2:
            raise ModelError("bond needs at least two bodies")
        self._activar()
        self._descendientes = {}
        self._volver_a_pegar(self._pares(), {i for _, i in dt})
        unidas = self._interiores(set().union(*(c.ids for c in cs)))
        grupos = {i: {i} for _, i in self._dt(cs)}
        for a, b in unidas.values():
            g = grupos[a] | grupos[b]
            for i in g:
                grupos[i] = g
        sueltos = [c.name for c in cs if all(len(grupos[i]) == len(grupos[i] & c.ids) for i in c.ids)]
        if sueltos:
            raise ModelError(f"these bodies share no face with the others: {', '.join(sueltos)}")
        return Selection(
            self, 2, lambda: self._interiores(set().union(*(c.ids for c in cs))), "bonded faces"
        )

    @staticmethod
    def _interiores(volumenes):
        """{cara: (volumen, volumen)} de las caras compartidas."""
        r = {}
        for v in volumenes:
            for f in gmsh.model.getAdjacencies(3, v)[1]:
                r.setdefault(int(f), []).append(v)
        return {f: tuple(v) for f, v in r.items() if len(v) == 2}

    # ---- uniones entre mallas distintas --------------------------------------------------
    def tie(self, region, other, max_gap=None):
        """Joins two regions that do not share nodes, such as faces that almost touch, without moving them.

        region, other: faces, edges or bodies. Each part of one side that faces the other follows it, in
        the structural and in the thermal analysis: a perfect joint, also across a gap. Two bodies are
        joined at their facing faces. max_gap: farther parts stay free; without it, any distance is
        accepted between faces or edges, and 1% of the model size between bodies.
        """
        lados = [self._lado(x) for x in (region, other)]
        if max_gap is not None:
            _positivo("max_gap", max_gap)
        nombres = [x.name if isinstance(x, Body) else x.texto for x in (region, other)]
        if all(isinstance(x, Selection) for x in (region, other)):
            if region.dim == other.dim == 1 and not (region.ids - other.ids):
                raise ModelError("the two regions are the same edges")
            for x in (region, other):
                self._ids(x, 1, 2)
        elif region is other:
            raise ModelError("tie needs two different bodies")
        self._uniones.append((*lados, max_gap, f"Tie between {nombres[0]} and {nombres[1]}"))

    def spot_weld(self, body, other, points, diameter, max_gap=None):
        """Joins two bodies with spot welds of a given diameter at the points, on facing flat faces.

        points: one point (x, y, z) or a list of them; each one is projected on both faces. The circle of
        the spot is marked on both bodies and tied, so the rest of the faces stays free. max_gap: largest
        distance between the two faces; by default, 1% of the model size.
        """
        (a,), (b,) = self._lista([body]), self._lista([other])
        d = _positivo("diameter", diameter)
        self._activar()
        r = Revision(self)
        maxima = 0.01 * r.talla if max_gap is None else _positivo("max_gap", max_gap)
        lista = [_vector(p, "point") for p in ([points] if np.ndim(points) == 1 else points)]
        pares = [x for x in r.enfrentadas(a, b, maxima) if all(soldadura.plano(f) for f in x)]
        if not pares or not lista:
            raise ModelError(f"{a.name} and {b.name} have no flat faces facing each other within {maxima:.3g}")
        discos = []
        for p in lista:
            # De las caras que tienen el punto enfrente, las más cercanas.
            sobre = []
            for f, g in pares:
                q = [np.array(gmsh.model.getClosestPoint(2, i, list(p))[0]) for i in (f, g)]
                if all(gmsh.model.isInside(2, i, list(x)) for i, x in zip((f, g), q)):
                    sobre.append((sum(np.linalg.norm(x - p) for x in q), q, soldadura.plano(f)[1]))
            if not sobre:
                raise ModelError(f"the point ({', '.join(f'{v:.4g}' for v in p)}) is not between facing faces of the two bodies")
            discos.append(min(sobre, key=lambda x: x[0])[1:])
        o = gmsh.model.occ
        for k, c in enumerate((a, b)):
            antes = c.volume
            caras = [(2, o.addDisk(*q[k], d / 2, d / 2, zAxis=list(n))) for q, n in discos]
            sobran = self._cortar(c, caras)
            if sobran:
                o.remove(sobran, recursive=True)
                o.synchronize()
                raise ModelError(f"a spot weld of diameter {d:.4g} does not fit at one of the points: it crosses an edge of {c.name}")
            if not math.isclose(c.volume, antes, rel_tol=1e-9):
                raise ModelError("the spot welds changed the volume of the body")
        for q, _ in discos:
            lados = [self._en_lugar(c, x, math.pi * d * d / 4) for c, x in zip((a, b), q)]
            if not all(x.ids for x in lados):
                raise ModelError("two spot welds overlap; use a larger spacing")
            self._uniones.append((*lados, None, f"Spot weld between {a.name} and {b.name}"))

    def _en_lugar(self, cuerpo, centro, area):
        """La cara de un cuerpo con ese centro y esa área."""
        return Revision(self).caras({
            f for f in self._caras_de(cuerpo)
            if math.isclose(gmsh.model.occ.getMass(2, f), area, rel_tol=1e-6)
            and np.linalg.norm(np.array(gmsh.model.occ.getCenterOfMass(2, f)) - centro) < 1e-3 * math.sqrt(area)
        }, (cuerpo,))  # fmt: skip

    def weld(self, edges, other, size, max_gap=None):
        """Adds a fillet weld along edges of one body that rest on a flat face of another.

        edges: straight or circular edges, for example the outline of the end of a tube on a plate.
        size: leg of the bead, equal on both bodies. Returns the body of the bead, which is tied to both
        and takes the material of the first one unless you assign another. max_gap: largest distance from
        the edge to the other body; by default, 1% of the model size.
        """
        (b,), s = self._lista([other]), _positivo("size", size)
        self._activar()
        r = Revision(self)
        maxima = 0.01 * r.talla if max_gap is None else _positivo("max_gap", max_gap)
        # Las orillas de otros cordones caen en el mismo lugar que las del cuerpo soldado.
        ids = self._ids(edges, 1)
        ids = ids - {e for x, *_ in self._cordones if x.ids for e in x.edges().ids} or ids
        duenos = [c for c in r.vivos if c is not b and ids <= c.edges().ids]
        if not duenos:
            raise ModelError("the edges must belong to one body, different from the other one")
        a = min(duenos, key=lambda c: len(c.ids))
        caras = {c: self._caras_de(c) for c in (a, b)}
        hallados = {
            x.arista: x for c, x in soldadura.rincones(caras, a, b, r.enfrentadas(a, b, maxima), maxima + CERO) if c is a
        }  # fmt: skip
        if faltan := ids - hallados.keys():
            if {frozenset((i, j)) for i in a.ids for j in b.ids} & self._pares():
                raise ModelError(f"{a.name} and {b.name} are already bonded; a weld joins bodies that are not")
            raise ModelError(
                f"{len(faltan)} of the edges form no open corner with {b.name}. A fillet weld goes on an edge that rests on a "
                "face, where that face continues beyond it"
            )
        volumenes, uniones_ = [], []
        for i in sorted(ids):
            x = hallados[i]
            if not x.abierto(s):
                raise ModelError(f"a bead of size {s:.4g} does not fit on {b.name} next to one of the edges")
            v = soldadura.cordon(x, s)
            volumenes.append(v)
            uniones_.append((v, x.libre, x.base))
        nuevo, antes = self._registrar(volumenes, "weld"), len(self._uniones)
        r = Revision(self)
        for v, libre, base in uniones_:
            for cuerpo, f in ((a, libre), (b, base)):
                mias = [g for g in caras_de(v) if r._de_frente(g, f, CERO)]
                if not mias:
                    self.delete(nuevo)
                    raise ModelError("the bead would not rest on both bodies along the whole edge; the faces must be flat along it")
                area = sum(gmsh.model.occ.getMass(2, g) for g in mias)
                if area > gmsh.model.occ.getMass(2, f) * (1 + 1e-6):
                    self.delete(nuevo)
                    raise ModelError(f"a bead of size {s:.4g} is larger than the faces of {cuerpo.name} next to it")
                self._uniones.append((
                    r.caras(mias, (nuevo,)), r.caras({f}, (cuerpo,)), 1e-3 * s, f"Weld between {a.name} and {b.name}",
                ))  # fmt: skip
        self._cordones.append((nuevo, a, s, self._uniones[antes:]))
        otros = [w for c in r.vivos if c not in (a, b, nuevo) and all(c is not x for x, *_ in self._cordones) for w in c.ids]
        pisa = {r.de[w].name for v in nuevo.ids for w in otros if _cerca(r.cajas[v], r.cajas[w], 0) and r.encimados(v, w)}
        if pisa:
            informar(f"The bead goes through {' and '.join(sorted(pisa))}, and is not joined there")
        return nuevo

    def _lado(self, x):
        if isinstance(x, Selection) and x.model is self and x.dim in (1, 2):
            return x
        if isinstance(x, Body):
            return self._lista([x])[0]
        raise ModelError("tie joins faces, edges or bodies of this model")

    def _partes_de_union(self, a, b, maxima):
        """Las selecciones que une un `tie`. De un cuerpo se toman las caras que están frente al otro lado."""
        if isinstance(a, Selection) and isinstance(b, Selection):
            return a, b
        r = Revision(self)
        maxima = 0.01 * r.talla if maxima is None else maxima
        if isinstance(a, Body) and isinstance(b, Body):
            pares = r.enfrentadas(a, b, maxima)
        else:
            cuerpo, zona = (a, b) if isinstance(a, Body) else (b, a)
            ids = self._ids(zona, 1, 2)
            propias = self._caras_de(cuerpo) - (ids if zona.dim == 2 else set())
            pares = [
                (f, g) if cuerpo is a else (g, f) for f in sorted(propias) for g in sorted(ids)
                if distancia((2, f), (zona.dim, g))[0] <= maxima + CERO
            ]  # fmt: skip
        dims = [2 if isinstance(x, Body) else x.dim for x in (a, b)]
        return [Selection(self, d, lambda k=k: {p[k] for p in pares}, "") for k, d in enumerate(dims)]

    def _uniones_de_malla(self):
        """Las uniones llevadas a la malla, o None si no hay."""
        parejas = []
        for a, b, maxima, texto in self._uniones:
            for x in (a, b):
                if isinstance(x, Body):
                    self._vivo(x)
            partes = self._partes_de_union(a, b, maxima)
            ids = [x.ids for x in partes]
            if not all(ids):
                raise ModelError(f"{texto}: no faces of the bodies face each other" if any(isinstance(x, Body) for x in (a, b))
                                 else f"{texto}: a region has no faces or edges now; if a body was moved or changed after, join it later")  # fmt: skip
            nodos, caras = [], []
            for x, i in zip(partes, ids):
                f = i
                if x.dim == 1:
                    f = {int(t) for e in i for t in gmsh.model.getAdjacencies(1, e)[0]} if partes[0].dim == partes[1].dim else None
                nodos.append(self._nodos(x))
                caras.append(None if f is None else self._facetas(f))
            if isinstance(a, Body) or isinstance(b, Body):
                maxima = 0.01 * self._talla() if maxima is None else maxima
            parejas.append(uniones.Pareja(tuple(nodos), tuple(caras), np.inf if maxima is None else maxima, texto, all(x.dim == 2 for x in partes)))
        return uniones.Uniones(self._malla, parejas) if parejas else None

    def _talla(self):
        return Revision(self).talla

    # ---- volumen interior ------------------------------------------------------------------
    def find_cavities(self, *bodies):
        """Interior volumes: closed voids, holes and passages, also those enclosed by several touching bodies.

        Turn them into a body with `extract_volume`.
        """
        return Revision(self).cavidades(bodies)

    def extract_volume(self, *bodies, inside):
        """Creates a body that fills an interior volume, for example the fluid inside a tube.

        bodies: the ones that enclose it; without them, all. inside: any point (x, y, z) of that volume. Its
        openings are closed flush with the face where they are. The new body touches the walls without
        being bonded to them, and does not include the space that other bodies occupy inside.
        """
        from . import cavidades

        p = _vector(inside, "inside")
        r = Revision(self)
        # Un hueco puede ser parte del que encierran varios cuerpos juntos: el pedido es el mayor.
        hallada = next((c for _, c in sorted(r.huecos(bodies), key=lambda x: -x[1].volumen) if cavidades.contiene(c, p)), None)
        if hallada is None:
            raise ModelError(
                f"the point ({', '.join(f'{v:.4g}' for v in p)}) is not in an interior volume of the bodies: it has to be closed, "
                "or open only through holes in their faces"
            )
        hechos = cavidades.libre_de(hallada, r.adentro(hallada))
        if not hechos:
            raise ModelError("the interior volume is already filled")
        return self._registrar([self._traer(x) for x in hechos], "volume")

    # ---- de sólidos a vigas -----------------------------------------------------------
    def find_beams(self, *bodies):
        """Slender bodies of constant section, which can be modeled as beams. Convert them with `to_beams`."""
        return Revision(self).vigas(bodies)

    def to_beams(self, *bodies, shear=True):
        """Builds a `FrameModel` from straight bodies of constant section, one beam per body.

        Each beam goes along the centroid of its body, with the exact properties of its section. Where two
        bodies touch, their beams share a node: the ends are extended or trimmed to the axis of the other
        body, and two axes that do not intersect are joined by a short beam. Without bodies it converts all
        of them. The solids stay as they were; add the supports and loads to the new model.
        """
        cs = self._lista(bodies) if bodies else [c for c in self.bodies if c.ids]
        self._activar()
        ids = [(i, c.name) for c in cs for i in sorted(c.ids)]
        ids = list({i: (i, n) for i, n in ids}.values())
        if not ids:
            raise ModelError("the model has no bodies")
        materiales = self._material_por_volumen({i for i, _ in ids})
        nombres = {id(m): n for n, m in self.materials.items()}
        tramos = []
        for i, n in ids:
            t = vigas.tramo(i)
            if t is None:
                raise ModelError(
                    f"{n} is not a straight body with a constant section between two flat ends. Fill its holes and remove the "
                    "details at its ends first"
                )
            if t.largo < t.ancho:
                raise ModelError(f"{n} is shorter than the width of its section, so it does not behave as a beam")
            tramos.append(t)
        cajas = [np.array(gmsh.model.occ.getBoundingBox(3, i)) for i, _ in ids]
        d = 1e-6 * max(t.largo for t in tramos) + CERO
        tocan = [
            (a, b) for a, b in itertools.combinations(range(len(ids)), 2)
            if (cajas[a][:3] <= cajas[b][3:] + d).all() and (cajas[b][:3] <= cajas[a][3:] + d).all()
            and distancia((3, ids[a][0]), (3, ids[b][0]))[0] <= d
        ]  # fmt: skip
        return vigas.armar(self, tramos, tocan, [nombres[id(materiales[i])] for i, _ in ids], shear, [n for _, n in ids])

    # ---- preparación: buscar y corregir -----------------------------------------------
    def find_contacts(self, *bodies):
        """Pairs of bodies whose faces touch and are not bonded. Join them with `bond`.

        The searches return a list of findings, each with `bodies`, `faces`, `value` and `text`,
        and do not change the model. Without bodies they look at all of them.
        """
        return Revision(self).contactos(bodies)

    def find_interference(self, *bodies):
        """Pairs of bodies that occupy the same space. Fix them with `subtract(..., keep=True)`."""
        return Revision(self).interferencias(bodies)

    def find_gaps(self, *bodies, max_gap=None):
        """Pairs of bodies closer than `max_gap` that do not touch; by default, 1% of the model size."""
        r = Revision(self)
        return r.holguras(bodies, 0.01 * r.talla if max_gap is None else _positivo("max_gap", max_gap))

    def find_holes(self, *bodies, max_radius=None):
        """Round holes, through or blind, up to `max_radius`. Fill them with `remove_faces`."""
        return Revision(self).agujeros(bodies, None if max_radius is None else _positivo("max_radius", max_radius))

    def find_connections(self, *bodies):
        """Pairs of bodies that are bonded, with their shared faces."""
        return Revision(self).uniones(bodies)

    def find_ties(self, *bodies, max_gap=None):
        """Pairs of bodies not bonded that touch or are closer than `max_gap`. Join them with `tie`."""
        r = Revision(self)
        return r.por_unir(bodies, 0.01 * r.talla if max_gap is None else _positivo("max_gap", max_gap))

    def find_spot_welds(self, *bodies, diameter, spacing=None, edge_distance=None, max_gap=None):
        """Places for spot welds between facing flat faces, in rows. Create them with `spot_weld`.

        spacing: between centers, by default 5 diameters. edge_distance: from the center to the edges, by
        default 1.5 diameters.
        """
        r, d = Revision(self), _positivo("diameter", diameter)
        paso = 5 * d if spacing is None else _positivo("spacing", spacing)
        if paso < 1.05 * d:
            raise ModelError("the spacing must be greater than the diameter")
        borde = 1.5 * d if edge_distance is None else _positivo("edge_distance", edge_distance)
        return r.puntos_de_soldadura(bodies, d, paso, borde, 0.01 * r.talla if max_gap is None else _positivo("max_gap", max_gap))

    def find_welds(self, *bodies, max_gap=None):
        """Edges of a body on a face of another one where a fillet weld fits. Create it with `weld`."""
        r = Revision(self)
        return r.cordones(bodies, 0.01 * r.talla if max_gap is None else _positivo("max_gap", max_gap))

    def close_gap(self, fixed, moving):
        """Moves `moving` along the shortest distance until one of its faces rests on `fixed`.

        The bodies bonded to `moving` go with it. If they already touch, nothing moves.
        """
        a, b = self._lista([fixed])[0], self._lista([moving])[0]
        self._activar()
        grupo, crece = set(b.ids), True
        while crece:
            crece = [p for p in self._pares() if len(p & grupo) == 1]
            grupo |= set().union(*crece)
        if a.ids & grupo:
            raise ModelError(f"{a.name} and {b.name} are bonded or the same body")
        d, vector = min((distancia((3, i), (3, j)) for i in b.ids for j in a.ids), key=lambda x: x[0])
        if d <= CERO:
            return b
        antes = {frozenset(x.bodies) for x in Revision(self).interferencias(())}

        def mover(v):
            gmsh.model.occ.translate([(3, i) for i in sorted(grupo)], *v)
            self._llevar_soldaduras(grupo, lambda p: p + np.array(v))
            gmsh.model.occ.synchronize()
            self._olvidar_mallas()

        mover(vector)
        r = Revision(self)
        nuevas = [x for x in r.interferencias(()) if frozenset(x.bodies) not in antes]
        if nuevas or not r.contactos((a, b)):
            mover(-vector)
            if nuevas:
                raise ModelError(f"closing the gap would make {nuevas[0].bodies[0].name} and {nuevas[0].bodies[1].name} overlap")
            raise ModelError(
                f"{b.name} would touch {a.name} only at a line or a point, not on a face. Change its dimensions instead"
            )
        return b

    def imprint(self, body, other):
        """Marks on each body the outline of the other where they touch, without bonding them.

        The marked region becomes a face of its own, where you can apply loads or refine the mesh.
        If both already have the same outline, nothing changes.
        """
        (a,), (b,) = self._lista([body]), self._lista([other])
        self._activar()
        contactos = [x for x in Revision(self).contactos((a, b)) if set(x.bodies) != {a} and set(x.bodies) != {b}]
        if not contactos:
            raise ModelError(f"{a.name} and {b.name} do not touch, or they are already bonded")
        if all(x.matched for x in contactos):
            return a
        tocan, o = set().union(*(x.faces.ids for x in contactos)), gmsh.model.occ
        # Copias de las caras de contacto de cada uno, tomadas antes de cambiar al otro.
        moldes = [o.copy([(2, f) for f in sorted(tocan & self._caras_de(c))]) for c in (a, b)]
        for c, molde, falta in ((a, moldes[1], moldes[0]), (b, moldes[0], [])):
            o.remove([x for x in self._cortar(c, molde) if x not in falta], recursive=True)
            o.synchronize()
        return a

    @staticmethod
    def _caras_de(c):
        return {f for v in c.ids for f in caras_de(v)}

    def remove_faces(self, body, faces):
        """Removes details such as holes or bosses and extends the faces around them to close the body."""
        (c,) = self._lista([body])
        if len(c.ids) != 1:
            raise ModelError("remove the faces before splitting the body")
        if any(p & c.ids for p in self._pares()):
            raise ModelError("remove the faces before bonding the body to another one")
        ids = sorted(self._ids(faces, 2) & self._caras_de(c))
        if not ids:
            raise ModelError("the faces do not belong to the body")
        (viejo,) = c.ids
        nuevo = sin_caras(viejo, ids)
        if nuevo is None:
            raise ModelError(
                "these faces could not be removed: the faces around them cannot close the body. Select all the faces of the "
                "detail, with its bottom"
            )
        gmsh.model.occ.remove([(3, viejo)], recursive=True)
        self._reemplazar({viejo: [nuevo]})
        return c

    # ---- reparación -----------------------------------------------------------------------
    def find_short_edges(self, *bodies, max_length=None):
        """Edges up to `max_length`; by default, 1% of the model size or 10% of the thickness of the body. Fix: `collapse_edges`."""
        return Revision(self).aristas_cortas(bodies, None if max_length is None else _positivo("max_length", max_length))

    def find_small_faces(self, *bodies, max_width=None):
        """Tiny or sliver faces, up to `max_width` wide. Fix: `remove_small_faces`."""
        return Revision(self).caras_chicas(bodies, None if max_width is None else _positivo("max_width", max_width))

    def find_split_edges(self, *bodies):
        """Edges divided by points that are not needed. Fix: `merge_edges`."""
        return Revision(self).aristas_partidas(bodies)

    def find_extra_edges(self, *bodies):
        """Edges between faces of the same surface, which are not needed to define the body. Fix: `remove_edges`."""
        return Revision(self).aristas_sobrantes(bodies)

    def find_inexact_edges(self, *bodies, min_error=None):
        """Edges farther than `min_error` from the intersection of their faces. Fix: `refine_edges`."""
        return Revision(self).aristas_imprecisas(bodies, None if min_error is None else _positivo("min_error", min_error))

    def find_bad_faces(self, *bodies):
        """Faces with geometric errors. Fix: `repair_faces`."""
        return Revision(self).caras_danadas(bodies)

    def find_smooth_faces(self, *bodies, max_angle=5):
        """Pairs of neighboring faces that meet at less than `max_angle` degrees, without counting fillets. Fix: `merge_faces`."""
        return Revision(self).caras_suaves(bodies, _positivo("max_angle", max_angle))

    def find_stitches(self, tolerance=None):
        """Groups of imported `surfaces` whose edges coincide within `tolerance`. Fix: `stitch`."""
        return Sueltas(self).costuras(None if tolerance is None else _positivo("tolerance", tolerance))

    def find_surface_gaps(self, max_gap=None):
        """Edges of the imported `surfaces` that almost coincide. Fix: `stitch` with the gap as tolerance."""
        return Sueltas(self).rendijas(None if max_gap is None else _positivo("max_gap", max_gap))

    def find_duplicate_faces(self):
        """Imported `surfaces` that occupy the same place as another. Fix: `remove_surfaces`."""
        return Sueltas(self).repetidas()

    def collapse_edges(self, body, edges):
        """Turns each short edge into a point. Faces left without width disappear."""
        return self._reparar(body, edges, 1, "collapse_edges", lambda r: r.colapsar_aristas)

    def remove_small_faces(self, body, faces):
        """Removes tiny or sliver faces and joins the ones around them."""
        return self._reparar(body, faces, 2, "remove_small_faces", lambda r: r.quitar_caras_chicas)

    def merge_edges(self, body, edges):
        """Joins the parts of a divided edge, removing the points between the selected ones."""
        return self._reparar(body, edges, 1, "merge_edges", lambda r: r.unir_aristas)

    def remove_edges(self, body, edges):
        """Removes edges that separate faces of the same surface; those faces become one."""
        return self._reparar(body, edges, 1, "remove_edges", lambda r: r.quitar_aristas)

    def refine_edges(self, body, edges):
        """Computes the edges again as the exact intersection of their faces."""
        return self._reparar(body, edges, 1, "refine_edges", lambda r: r.precisar_aristas)

    def repair_faces(self, body, faces):
        """Corrects faces with geometric errors, or builds them again on their outline."""
        return self._reparar(body, faces, 2, "repair_faces", lambda r: r.reparar_caras)

    def merge_faces(self, body, faces, max_deviation=None):
        """Replaces neighboring faces by a single one, so the mesh does not have to follow the edges between them.

        If they are not on the same surface the new face is an approximation, at most `max_deviation`
        away from them (by default, 0.5% of the body size).
        """
        (c,) = self._lista([body])
        a, b = c.box
        mayor = DESVIO * float(np.linalg.norm(b - a)) if max_deviation is None else _positivo("max_deviation", max_deviation)

        def con(r):
            def unir(s, fs):
                if len(fs) < 2:
                    raise ModelError("merge_faces needs at least two faces")
                hecho = r.unir_caras(s, fs, mayor)
                if hecho and hecho[1] > 0:
                    informar(f"The new face is at most {hecho[1]:.3g} away from the original ones")
                return hecho and hecho[0]

            return unir

        return self._reparar(c, faces, 2, "merge_faces", con)

    def _reparar(self, body, sel, dim, nombre, op):
        """Aplica una corrección de `reparacion` a un cuerpo entero y sin unir."""
        from . import reparacion

        (c,) = self._lista([body])
        self._activar()
        que = "faces" if dim == 2 else "edges"
        if len(c.ids) != 1 or any(p & c.ids for p in self._pares()):
            raise ModelError(f"use {nombre} before splitting the body or bonding it to another one")
        (viejo,) = c.ids
        pieza = reparacion.Pieza(viejo)
        formas = pieza.formas(self._ids(sel, dim), dim)
        if not formas:
            raise ModelError(f"the {que} do not belong to the body")
        try:
            s = op(reparacion)(pieza.solido, formas)
        except ModelError:
            raise
        except Exception:  # OpenCASCADE no pudo con esa forma
            s = None
        if s is not None and not reparacion.se_malla(s) and reparacion.se_malla(pieza.solido):
            s = None
        if s is None:
            raise ModelError(f"{nombre} could not fix these {que} without damaging the body. Select them in another combination")
        nuevo = self._traer(s)
        gmsh.model.occ.remove([(3, viejo)], recursive=True)
        self._reemplazar({viejo: [nuevo]})
        return c

    @staticmethod
    def _traer(solido):
        from . import reparacion

        try:
            return reparacion.a_gmsh(solido)
        except Exception as e:
            raise ModelError(f"the resulting body is not valid: {e}") from None

    def _suelta(self, surfaces, faces):
        if not isinstance(surfaces, Surfaces) or surfaces.model is not self:
            raise ModelError("expected one of the imported surfaces of this model, for example m.surfaces[0]")
        ks = list(surfaces.pieces) if faces is None else [int(k) for k in faces]
        faltan = [k for k in ks if k not in surfaces.pieces]
        if faltan or not ks:
            raise ModelError(f"{surfaces.name} has no face {faltan[0]}" if faltan else f"{surfaces.name} has no faces left")
        return ks

    def stitch(self, surfaces, faces=None, tolerance=None):
        """Joins imported faces at their edges and returns the list of bodies that become closed.

        faces: numbers of the faces to join, with those already joined to them; without it, all of them.
        tolerance: largest gap between edges that is closed.
        """
        from . import reparacion

        ks = self._suelta(surfaces, faces)
        tol = surfaces.tolerance if tolerance is None else _positivo("tolerance", tolerance)
        self._activar()
        antes = surfaces.groups(ks)
        ks = sorted({k for g in antes for k in g})
        hechos = reparacion.coser([surfaces.pieces[k] for k in ks], tol)
        if len(hechos) == len(antes) and not any(s for _, s, _ in hechos):
            libres = sum(len(a) for *_, a in hechos)
            if libres >= len(reparacion.libres([surfaces.pieces[k] for k in ks])):
                raise ModelError(f"no edges of {surfaces.name} coincide within {tol:.3g}. Look for gaps with find_surface_gaps")
        nuevos = []
        for mapa, cerrados, _ in hechos:
            for s in cerrados:
                nuevos.append(self._registrar([self._traer(s)], surfaces.name))
                if not reparacion.se_malla(s):
                    informar(f"{nuevos[-1].name} cannot be meshed yet. Look for short edges, inexact edges and small faces in it")
            for k, f in mapa.items():
                if cerrados:
                    del surfaces.pieces[ks[k]]
                else:
                    surfaces.pieces[ks[k]] = f
        return nuevos

    def remove_surfaces(self, surfaces, faces=None):
        """Discards imported faces, by their numbers; without `faces`, all of them."""
        for k in self._suelta(surfaces, faces):
            surfaces.pieces.pop(k, None)

    def fillet(self, body, edges, radius):
        """Rounds the selected edges."""
        return self._borde(body, edges, lambda v, a: gmsh.model.occ.fillet(v, a, [radius]))

    def chamfer(self, body, edges, distance):
        """Bevels the selected edges."""

        def op(v, a):
            faces = [int(gmsh.model.getAdjacencies(1, i)[0][0]) for i in a]
            return gmsh.model.occ.chamfer(v, a, faces, [distance])

        return self._borde(body, edges, op)

    def _borde(self, body, edges, op):
        (c,) = self._lista([body])
        if len(c.ids) != 1:
            raise ModelError("apply fillets or chamfers before splitting the body")
        if self._interiores(set().union(*(k.ids for k in self.bodies))).keys() & self.faces(c, internal=True).ids:
            raise ModelError("apply fillets or chamfers before bonding faces to another body")
        ids = sorted(self._ids(edges, 1) & c.edges().ids)
        if not ids:
            raise ModelError("the edges do not belong to the body")
        viejo = set(c.ids)
        try:
            r = op(list(c.ids), ids)
        except Exception as e:
            raise ModelError(f"could not modify the edge; try a smaller dimension ({e})") from None
        gmsh.model.occ.synchronize()
        nuevos = {t for d, t in r if d == 3}
        self._reemplazar({i: sorted(nuevos) for i in viejo})
        return c

    def _transformar(self, bodies, op, lugar):
        cs = self._lista(bodies)
        self._activar()
        ids = {i for _, i in self._dt(cs)}
        if any(len(p & ids) == 1 for p in self._pares()):
            raise ModelError("the body is bonded to another one; move them together")
        op(self._dt(cs))
        gmsh.model.occ.synchronize()
        self._llevar_soldaduras(ids, lugar)
        self._olvidar_mallas()
        return cs[0] if len(cs) == 1 else cs

    def move(self, *bodies, vector):
        v = _vector(vector)
        return self._transformar(bodies, lambda dt: gmsh.model.occ.translate(dt, *v), lambda p: p + np.array(v))

    def rotate(self, *bodies, point, axis, angle):
        """Rotates by an angle in degrees about the axis through `point`."""
        p, e = _vector(point), _unitario(axis)
        return self._transformar(
            bodies, lambda dt: gmsh.model.occ.rotate(dt, *p, *e, math.radians(angle)),
            lambda x: p + (x - p) @ _giro(e, math.radians(angle)).T,
        )  # fmt: skip

    def _llevar_soldaduras(self, ids, f):
        """Mueve también las marcas de las soldaduras, que reconocen a sus caras por el lugar que ocupan."""
        for x in (x for u in self._uniones for x in u[:2]):
            puntos, cuerpos = getattr(x, "lugar", (None, ()))
            if puntos is not None and all(c.ids <= set(ids) for c in cuerpos):
                puntos[:] = f(puntos)

    def copy(self, body, vector=(0, 0, 0)):
        """Independent copy of the body, displaced by `vector`, with the same material."""
        (c,), v = self._lista([body]), _vector(vector)
        self._activar()
        original = self._dt([c])
        dt = gmsh.model.occ.copy(original)
        gmsh.model.occ.translate(dt, *v)
        nueva = self._registrar([t for _, t in dt], "copia")
        for (_, i), (_, j) in zip(original, dt):
            if i in self._material_de:
                self._material_de[j] = self._material_de[i]
        return nueva

    def delete(self, *bodies):
        cs = self._lista(bodies)
        self._activar()
        dt = self._dt(cs)
        gmsh.model.occ.remove(dt, recursive=True)
        gmsh.model.occ.synchronize()
        for _, i in dt:
            self._material_de.pop(i, None)
        self._reemplazar({i: [] for _, i in dt})
        # Con un cordón se van las uniones que lo sujetaban.
        for c in [x for x in self._cordones if not x[0].ids]:
            self._cordones.remove(c)
            self._uniones = [u for u in self._uniones if all(u is not x for x in c[3])]

    # ---- selecciones -----------------------------------------------------------
    def faces(self, body=None, internal=False, **filtros):
        """Selects faces. The filters are combined (all of them must be met):

        x, y, z: the face lies on that plane; accepts a number, or "min" or "max" for the
            farthest of the faces perpendicular to that axis.
        normal: planar face perpendicular to that direction, for example "z".
        radius: cylindrical or spherical face with that radius.
        near: (point, distance), with the center of the face within that distance.
        inside: ((xmin, ymin, zmin), (xmax, ymax, zmax)), the face fits in that box.
        "min" and "max" also count the faces bonded to another body.
        Faces between two bonded bodies only appear with `internal=True`.
        """
        return self._seleccion(2, body, internal, filtros)

    def edges(self, body=None, **filtros):
        """Selects edges with the filters x, y, z, near, inside, radius and

        direction: straight edge parallel to that direction.
        """
        return self._seleccion(1, body, True, filtros)

    def points(self, body=None, **filtros):
        """Selects vertices of the geometry with the filters x, y, z, near and inside."""
        return self._seleccion(0, body, True, filtros)

    def _seleccion(self, dim, body, internal, filtros):
        validos = {"x", "y", "z", "near", "inside"} | {2: {"normal", "radius"}, 1: {"direction", "radius"}, 0: set()}[dim]
        malos = set(filtros) - validos
        if malos:
            raise ModelError(f"unknown filter: {', '.join(sorted(malos))}")
        for axis in "xyz":
            v = filtros.get(axis)
            if v is not None and v not in ("min", "max") and not isinstance(v, (int, float, np.number)):
                raise ModelError(f'{axis} must be a number, "min" or "max"')
        cs = self._lista([body]) if body is not None else None
        name = {2: "faces", 1: "edges", 0: "points"}[dim]
        texto = f"{name}({', '.join(f'{k}={v}' for k, v in filtros.items())})"
        return Selection(self, dim, lambda: self._filtrar(dim, cs, internal, filtros), texto)

    def _filtrar(self, dim, bodies, internal, filtros):
        cs = [c for c in (bodies or self.bodies) if c.ids]
        if not cs:
            return set()
        dt = self._dt(cs)
        ids = {t for d, t in gmsh.model.getBoundary(dt, combined=False, oriented=False) if d == 2}
        for d in range(2, dim, -1):
            ids = {t for i in ids for _, t in gmsh.model.getBoundary([(d, i)], False, False)}
        cajas = np.array([gmsh.model.occ.getBoundingBox(*x) for x in dt])
        tol = 1e-6 * np.linalg.norm(cajas[:, 3:].max(0) - cajas[:, :3].min(0))
        points = {i: self._muestra(dim, i) for i in ids}
        for k, axis in enumerate("xyz"):
            if filtros.get(axis) is None:
                continue
            planas = {i: p[:, k].mean() for i, p in points.items() if np.ptp(p[:, k]) <= tol}
            v = filtros[axis]
            if isinstance(v, str) and planas:
                v = min(planas.values()) if v == "min" else max(planas.values())
            points = {i: points[i] for i, x in planas.items() if abs(x - v) <= tol}
        ids = set(points)
        if dim == 2 and not internal:
            ids -= self._interiores(set().union(*(c.ids for c in self.bodies))).keys()
        return {i for i in ids if self._cumple(dim, i, filtros, tol)}

    @staticmethod
    def _muestra(dim, i):
        """Puntos que bastan para saber si una entidad está en un plano."""
        if dim == 0:
            return np.array([gmsh.model.getValue(0, i, [])])
        if dim == 1:
            a, b = gmsh.model.getParametrizationBounds(1, i)
            return gmsh.model.getValue(1, i, np.linspace(a[0], b[0], 9)).reshape(-1, 3)
        if gmsh.model.getType(2, i) != "Plane":
            return np.array(gmsh.model.occ.getBoundingBox(2, i)).reshape(2, 3)
        lados = gmsh.model.getBoundary([(2, i)], False, False)
        return np.vstack([SolidModel._muestra(1, t) for _, t in lados])

    @staticmethod
    def _caja(dim, i):
        if dim == 0:
            p = np.array(gmsh.model.getValue(0, i, []))
            return p, p
        c = np.array(gmsh.model.occ.getBoundingBox(dim, i))
        return c[:3], c[3:]

    @staticmethod
    def _cumple(dim, i, filtros, tol):
        o = gmsh.model.occ
        c1, c2 = SolidModel._caja(dim, i)
        if filtros.get("inside") is not None:
            q1, q2 = map(_vector, filtros["inside"])
            tol = 10 * tol + 3e-7  # OpenCASCADE agranda cada caja unos 1e-7
            if (c1 < q1 - tol).any() or (c2 > q2 + tol).any():
                return False
        if filtros.get("near") is not None:
            point, dist = filtros["near"]
            center = c1 if dim == 0 else np.array(o.getCenterOfMass(dim, i))
            if np.linalg.norm(center - _vector(point)) > dist + tol:
                return False
        if filtros.get("normal") is not None:
            if gmsh.model.getType(2, i) != "Plane":
                return False
            n = np.array(gmsh.model.getNormal(i, SolidModel._medio(2, i)))
            if abs(n @ _unitario(filtros["normal"])) < 1 - 1e-6:
                return False
        if filtros.get("direction") is not None:
            if gmsh.model.getType(1, i) != "Line":
                return False
            t = np.array(gmsh.model.getDerivative(1, i, SolidModel._medio(1, i)))
            if abs(t @ _unitario(filtros["direction"])) < (1 - 1e-6) * np.linalg.norm(t):
                return False
        if filtros.get("radius") is not None:
            if gmsh.model.getType(dim, i) not in ("Cylinder", "Sphere", "Circle"):
                return False
            medio = SolidModel._medio(dim, i)
            if dim == 2:
                minima, maxima = gmsh.model.getPrincipalCurvatures(i, medio)[:2]
                curva = max(abs(minima[0]), abs(maxima[0]))
            else:
                curva = abs(gmsh.model.getCurvature(1, i, medio)[0])
            if abs(curva * filtros["radius"] - 1) > 1e-4:
                return False
        return True

    @staticmethod
    def _medio(dim, i):
        a, b = gmsh.model.getParametrizationBounds(dim, i)
        return [(x + y) / 2 for x, y in zip(a, b)]

    def _ids(self, sel, *dims):
        if not isinstance(sel, Selection) or sel.model is not self or sel.dim not in dims:
            nombres = " o ".join({2: "faces", 1: "edges", 0: "points"}[d] for d in dims)
            raise ModelError(f"expected a selection of {nombres} of this model")
        ids = sel.ids
        if not ids:
            raise ModelError(f"the selection {sel.texto} is empty")
        return ids

    # ---- control de la malla ------------------------------------------------------
    def _limpiar_malla_opciones(self):
        self._general = {"size": None, "order": 2, "curvature": 12, "min_size": None}
        self._locales, self._divisiones, self._metodos, self._formas_caras, self._capas = [], [], [], [], []

    def analysis(self, name):
        """Switches to the "thermal" or "structural" analysis. Each one has its own mesh.

        The mesh settings that follow apply only to that analysis. Those given before the
        first call are common to both. You can go back to a previous one: it keeps its
        settings and its mesh.
        """
        if name not in ANALISIS:
            raise ModelError(f"analysis must be {' or '.join(repr(a) for a in ANALISIS)}")
        if name == self._analisis:
            return
        actual = self._ajustes_malla(), (self._malla, self._piezas, self._separados)
        if self._analisis is None:
            # Los dos parten de los ajustes comunes, y de la malla si ya estaba hecha.
            self._otros = {a: actual for a in ANALISIS}
        else:
            self._otros[self._analisis] = actual
        self._analisis = name
        ajustes, (self._malla, self._piezas, self._separados) = self._otros.pop(name)
        self._general, self._locales, self._divisiones, self._metodos, self._formas_caras, self._capas = (
            copy.copy(x) for x in ajustes
        )

    def _ajustes_malla(self):
        return self._general, self._locales, self._divisiones, self._metodos, self._formas_caras, self._capas

    def _mallas(self, parciales=False):
        """{análisis: malla} de las que están hechas; con `parciales`, también si les faltan sólidos."""
        hechas = {a: (m, p) for a, (_, (m, p, _)) in self._otros.items()}
        hechas[self._analisis] = self._malla, self._piezas
        r = {a: p.mesh if parciales and m is None else m for a, (m, p) in hechas.items()}
        return {a: m for a, m in r.items() if m is not None}

    def _olvidar_mallas(self):
        """La geometría cambió: ninguna malla sirve."""
        nada = None, Piezas(), frozenset()
        self._diagonal = None
        self._malla, self._piezas, self._separados = nada
        self._otros = {a: (ajustes, nada) for a, (ajustes, _) in self._otros.items()}

    def mesh_settings(self, size=None, order=None, curvature=None, min_size=None):
        """General mesh settings.

        size: size of the elements (default: 1/10 of the bounding box of the model).
        order: 2 (quadratic, recommended) or 1 (linear).
        curvature: elements per full turn on curved faces; 0 disables it.
        min_size: smallest element size (default: 1/200 of the general size).
        """
        if size is not None:
            self._general["size"] = _positivo("size", size)
        if order is not None:
            if order not in (1, 2):
                raise ModelError("order must be 1 or 2")
            self._general["order"] = order
        if curvature is not None:
            if curvature < 0:
                raise ModelError("curvature cannot be negative")
            self._general["curvature"] = curvature
        if min_size is not None:
            self._general["min_size"] = _positivo("min_size", min_size)
        self._malla = None

    def reset_mesh(self):
        """Deletes the meshes and all their settings, and restores the defaults."""
        self._limpiar_malla_opciones()
        self._malla, self._piezas, self._separados = None, Piezas(), frozenset()

    def refine(self, region, size, transition=None):
        """Uses elements of `size` in a region.

        region: a body, a selection of faces, edges or points, a box
        ((x1, y1, z1), (x2, y2, z2)) or a sphere (center, radius). From the boundary of the
        region, the size grows to the general one over the distance `transition` (default:
        five elements).
        """
        _positivo("size", size)
        if isinstance(region, Body):
            self._lista([region])
        elif isinstance(region, Selection):
            self._ids(region, 0, 1, 2)
        elif len(region) == 2:
            _vector(region[0]), _positivo("radius", region[1]) if np.isscalar(region[1]) else _vector(region[1])
        else:
            raise ModelError("region must be a body, a selection, a box or a sphere")
        self._locales.append((region, size, 5 * size if transition is None else transition))
        self._malla = None

    def divide_edges(self, edges, n, ratio=1, toward="ends"):
        """Places exactly `n` elements along each edge.

        ratio: size ratio between consecutive elements; greater than 1 concentrates them.
        toward: where they concentrate: "ends", "center", or a selection of points, edges or
        faces that they approach.
        """
        self._ids(edges, 1)
        if isinstance(toward, str):
            if toward not in ("ends", "center"):
                raise ModelError('toward must be "ends", "center" or a selection')
        else:
            self._ids(toward, 0, 1, 2)
        self._divisiones.append((edges, self._cuenta(n), _positivo("ratio", ratio), toward))
        self._malla = None

    def mapped_mesh(self, body, nx, ny, nz, ratio=(1, 1, 1), hexahedra=True, ends=""):
        """Structured mesh in a body with six faces, straight or curved.

        nx, ny and nz are the elements along the direction closest to each axis. The `ratio`
        is the size ratio between consecutive elements in each direction. In the directions
        listed in `ends`, for example "xz", the size grows from both sides. With
        hexahedra=False each hexahedron is split into six tetrahedra. A more complex body can
        be cut with `split` into six-faced blocks. Calling it again replaces the settings.
        """
        n = tuple(self._cuenta(v) for v in (nx, ny, nz))
        p = tuple(_positivo("ratio", v) for v in ratio)
        if len(p) != 3 or not set(ends) <= set("xyz"):
            raise ModelError('ratio takes three numbers and ends only accepts "x", "y" and "z"')
        opciones = {"n": n, "ratio": p, "ends": [e in ends for e in "xyz"], "hexahedra": bool(hexahedra)}
        self._metodo([body], "ordenada", opciones)

    def _metodo(self, bodies, method, opciones):
        """Cada cuerpo lleva un solo método: el último que se le dio."""
        for c in self._lista(bodies) if bodies else [None]:
            self._metodos = [m for m in self._metodos if c is not None and m[0] is not c]
            self._metodos.append((c, method, opciones))
        self._malla = None

    def automatic_mesh(self, *bodies, sweep=True):
        """Meshes each body with mapped hexahedra if its shape allows it.

        It tries the mapped mesh first, then the sweep (if `sweep` allows it) and leaves
        tetrahedra where neither is possible. The divisions follow the element size.
        Without bodies it applies to all of them.
        """
        self._metodo(bodies, "automatica", {"sweep": bool(sweep)})

    def sweep_mesh(self, body, layers=None, source=None, ratio=1, ends=False, elements="hexahedra"):
        """Meshes one face of the body and repeats it in layers up to the opposite face.

        It suits plates with holes, profiles, tubes and disks, and segments that revolve about
        an axis. `source` is the starting face; without it, it is chosen automatically. Without
        `layers`, their number follows the element size. With elements="prisms" the face has
        triangles.
        """
        if elements not in ("hexahedra", "prisms"):
            raise ModelError('elements must be "hexahedra" or "prisms"')
        if source is not None:
            self._ids(source, 2)
        opciones = {
            "layers": None if layers is None else self._cuenta(layers), "source": source,
            "ratio": _positivo("ratio", ratio), "ends": bool(ends), "elements": elements,
        }  # fmt: skip
        self._metodo([body], "barrida", opciones)

    def tetrahedra(self, *bodies, algorithm="delaunay"):
        """Tetrahedral mesh with the "delaunay", "frontal" or "hxt" method. Without bodies, all of them."""
        if algorithm not in ALGORITMO_3D:
            raise ModelError(f"algorithm must be {', '.join(repr(a) for a in ALGORITMO_3D)}")
        self._metodo(bodies, "tetrahedra", {"algorithm": algorithm})

    def split_into_hexahedra(self, *bodies):
        """Meshes with tetrahedra and splits each one into four hexahedra. It works for any shape.

        The hexahedra are distorted: with the same number of nodes, quadratic tetrahedra usually
        give better stresses. Without bodies it applies to all of them.
        """
        self._metodo(bodies, "hexahedra", {})

    def face_mesh(self, faces, shape="quadrilaterals", algorithm=None):
        """Meshes faces with "triangles" or "quadrilaterals".

        algorithm: "delaunay", "frontal", "meshadapt" or "packing"; without it, it is automatic. A
        tetrahedral body connects to quadrilaterals with pyramids.
        """
        self._ids(faces, 2)
        if shape not in ("triangles", "quadrilaterals"):
            raise ModelError('shape must be "triangles" or "quadrilaterals"')
        if algorithm is not None and algorithm not in ALGORITMO_2D:
            raise ModelError(f"algorithm must be {', '.join(repr(a) for a in ALGORITMO_2D)}")
        self._formas_caras.append((faces, shape, algorithm))
        self._malla = None

    def inflation(self, faces, thickness, n=3, growth=1.2, body=None):
        """Places `n` thin element layers next to faces, inward from the body.

        thickness: that of the first layer, the one at the surface. growth: ratio between a layer
        and the next one inward. body: which one has them, if two share the face.
        """
        self._ids(faces, 2)
        if body is not None:
            self._lista([body])
        n = self._cuenta(n)
        espesores = _positivo("thickness", thickness) * _positivo("growth", growth) ** np.arange(n)
        self._capas.append((faces, body, espesores))
        self._malla = None

    @staticmethod
    def _cuenta(n):
        if int(n) != n or n < 1:
            raise ModelError("the number of divisions must be a positive integer")
        return int(n)

    def _campos(self, general):
        field, usados = gmsh.model.mesh.field, []

        def nuevo(kind, listas=None, **numeros):
            t = field.add(kind)
            for k, v in numeros.items():
                field.setNumber(t, k, v)
            for k, v in (listas or {}).items():
                field.setNumbers(t, k, sorted(v))
            return t

        def transicion(listas, tam, transition):
            ((clave, ids),) = listas.items()
            dim = {"SurfacesList": 2, "CurvesList": 1, "PointsList": 0}[clave]
            largo = max((np.linalg.norm(np.subtract(*self._caja(dim, i))) for i in ids), default=0)
            muestras = math.ceil(math.pi * largo / min(tam, max(transition, tam / 2)))
            d = nuevo("Distance", listas, Sampling=min(max(muestras, 20), 600 if dim == 2 else 20_000))
            usados.append(
                nuevo("Threshold", InField=d, SizeMin=tam, SizeMax=general, DistMin=0, DistMax=max(transition, 1e-12))
            )

        cordones = [(c, talla, 0.0) for c, _, talla, _ in self._cordones if c.ids]
        for region, tam, transition in (*self._locales, *cordones):
            if isinstance(region, Body):
                self._vivo(region)
                # Constant solo vale en las entidades indicadas; hay que incluir su frontera.
                faces = {t for _, t in gmsh.model.getBoundary(self._dt([region]), False, False)}
                lados = {t for _, t in gmsh.model.getBoundary([(2, f) for f in faces], False, False)}
                usados.append(
                    nuevo(
                        "Constant",
                        {"VolumesList": region.ids, "SurfacesList": faces, "CurvesList": lados},
                        VIn=tam, VOut=general,
                    )
                )  # fmt: skip
                transicion({"SurfacesList": faces}, tam, transition)
            elif isinstance(region, Selection):
                lista = {2: "SurfacesList", 1: "CurvesList", 0: "PointsList"}[region.dim]
                transicion({lista: self._ids(region, region.dim)}, tam, transition)
            elif np.isscalar(region[1]):
                c = _vector(region[0])
                usados.append(
                    nuevo(
                        "Ball", XCenter=c[0], YCenter=c[1], ZCenter=c[2], Radius=region[1],
                        VIn=tam, VOut=general, Thickness=transition,
                    )
                )  # fmt: skip
            else:
                p, q = _vector(region[0]), _vector(region[1])
                lim = {f"{e}{s}": f(p[k], q[k]) for k, e in enumerate("XYZ") for s, f in (("Min", min), ("Max", max))}
                usados.append(nuevo("Box", **lim, VIn=tam, VOut=general, Thickness=transition))
        if usados:
            field.setAsBackgroundMesh(nuevo("Min", {"FieldsList": usados}))

    def generate_mesh(self, *bodies):
        """Generates the mesh with the current settings and returns it.

        With one or more bodies it meshes only those, without changing the others. Where they share
        a face with one already meshed, they use its nodes. Without bodies it completes the missing
        ones: those meshed separately keep their mesh.
        """
        self._activar()
        inicio = time.perf_counter()
        vivos = set().union(*(c.ids for c in self.bodies), set())
        if not vivos:
            raise ModelError("the model has no bodies")
        pedidos = set().union(*(c.ids for c in self._lista(bodies)))
        ajustes = self._ajustes_del_mallador(vivos)
        mallador = Mallador(ajustes)
        hechos = self._piezas.volumenes if pedidos else self._separados
        previas = self._piezas.recortar(hechos & vivos - pedidos, mallador.topo)
        faltan = (pedidos or vivos) - previas.volumenes
        de = {"thermal": "Thermal mesh", "structural": "Structural mesh"}.get(self._analisis, "Mesh")
        listas = [(len(self._locales), "refined regions"), (len(self._divisiones), "edge divisions"),
                  (len(self._metodos), "bodies with their own method"), (len(self._capas), "inflation layers")]  # fmt: skip
        solo = f" of {', '.join(c.name for c in self._lista(bodies))}" if pedidos else ""
        informar(
            f"{de}{solo}: element size up to {ajustes.general:.4g}, order {ajustes.order}"
            + "".join(f", {n} {name}" for n, name in listas if n)
        )
        if not pedidos and previas.volumenes:
            informar(f"The mesh of {len(previas.volumenes)} separately meshed solids is kept")
        clave = self._clave_malla(ajustes, mallador.topo, faltan, previas) if self._guardadas else None
        guardada = self._guardadas.leer(clave) if clave else None
        if guardada:
            piezas, advertencias = guardada
            mesh = piezas.mesh
            informar("Nothing that defines the mesh has changed: using the one already generated")
            for texto in advertencias:
                informar(texto)
        else:
            self._en_gmsh = None
            piezas, advertencias = con_advertencias(
                lambda: mallador.generar(faltan, previas) if faltan else previas
            )
            mesh = piezas.mesh = ensamblar(piezas, mallador.topo, ajustes.order)
            piezas.order, self._en_gmsh = ajustes.order, piezas
            if clave:
                self._guardadas.guardar(clave, (piezas, advertencias))
        self._piezas = piezas
        # Completa y al día: si un ajuste cambió, los que no se pidieron aparte se hacen otra vez.
        vigente = self._malla is not None or not pedidos
        self._separados = (self._separados | pedidos) & vivos
        self._malla = mesh if piezas.volumenes == vivos and (vigente or self._separados == vivos) else None
        q = mesh.quality
        informar(
            f"{de} ready: {q['elements']} elements, {len(mesh.nodes)} nodes, element quality minimum "
            f"{q['minimum']:.2f}, mean {q['mean']:.2f} ({time.perf_counter() - inicio:.1f} s)"
        )
        if self._malla is None:
            informar(f"{len(vivos - self._separados)} solids are still unmeshed; they are completed before solving")
        return mesh

    def _clave_malla(self, ajustes, topo, faltan, previas):
        """Identifica la malla por todo lo que la define; None si algo no se puede comparar."""
        locales = []
        cordones = [(c, talla, 0.0) for c, _, talla, _ in self._cordones if c.ids]
        for region, tam, transition in (*self._locales, *cordones):
            if isinstance(region, Body):
                region = "body", self._vivo(region).ids
            elif isinstance(region, Selection):
                region = region.dim, self._ids(region, region.dim)
            locales.append((region, tam, transition))
        a = ajustes
        try:
            return huella(
                huella_geometria(topo), a.general, a.min_size, a.curvature, a.order, a.metodos, a.divisiones, a.faces,
                a.layers, locales, faltan, dict(previas.nodes), previas.elements, previas.layers, previas.siguiente,
            )  # fmt: skip
        except Exception:  # sin huella, por lo que sea, se malla como siempre
            return None

    def clear_mesh(self, *bodies):
        """Removes the mesh of some bodies without changing the others. It is made again when meshing or solving."""
        pedidos = set().union(*(c.ids for c in self._lista(bodies)))
        if not pedidos:
            raise ModelError("specify which bodies; to delete all meshes use reset_mesh()")
        if not pedidos & self._piezas.volumenes:
            return
        self._activar()
        topo = Topologia()
        self._piezas = self._piezas.recortar(self._piezas.volumenes - pedidos, topo)
        self._separados -= pedidos
        self._malla = None
        if self._piezas.volumenes:
            p = self._piezas
            p.order = self._general["order"]
            p.mesh, self._en_gmsh = ensamblar(p, topo, p.order), p

    def _ajustes_del_mallador(self, vivos):
        """Traduce los ajustes a los números de volumen, cara y arista de Gmsh."""
        if self._diagonal is None:  # se mide una vez: al mallar, Gmsh cambia un poco las cajas de lo curvo
            a, b = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in vivos]).reshape(-1, 2, 3).transpose(1, 0, 2)
            self._diagonal = float(np.linalg.norm(b.max(0) - a.min(0)))
        g = self._general
        general = g["size"] or self._diagonal / 10
        r = Ajustes(general, g["min_size"] or general / 200, g["curvature"], g["order"], con_campos=bool(self._locales))
        r.campos = lambda: self._campos(general)
        for body, method, opciones in self._metodos:
            o = dict(opciones)
            if o.get("source") is not None:
                o["source"] = self._ids(o["source"], 2)
            for i in vivos if body is None else self._vivo(body).ids:
                r.metodos[i] = method, o
        topo = Topologia() if self._divisiones else None
        for sel, n, ratio, toward in self._divisiones:
            for i in self._ids(sel, 1):
                r.divisiones[i] = self._division(topo, i, n, ratio, toward)
        for sel, shape, algorithm in self._formas_caras:
            r.faces.update({i: (shape, algorithm) for i in self._ids(sel, 2)})
        for sel, body, espesores in self._capas:
            faces = self._ids(sel, 2)
            suyos = vivos if body is None else self._vivo(body).ids
            volumenes = set()
            for f in faces:
                v = {i for i in gmsh.model.getAdjacencies(2, f)[0].tolist() if i in suyos}
                if len(v) != 1:
                    raise ModelError(
                        "a face of the inflation layers is shared by two bodies; specify which one with `body`" if v
                        else "a face of the inflation layers does not belong to the specified body"
                    )  # fmt: skip
                volumenes |= v
            r.layers.append((set(faces), volumenes, espesores))
        return r

    def _division(self, topo, arista, n, ratio, toward):
        """Avance de los nodos de una arista, con los elementos más pequeños hacia donde se pidió."""
        if ratio == 1 or toward in ("ends", "center"):
            return avances(n, ratio, toward if isinstance(toward, str) else "ends")
        (a,), (b,) = gmsh.model.getParametrizationBounds(1, arista)
        puntas = np.array(gmsh.model.getValue(1, arista, [a, b])).reshape(-1, 3)
        region = self._ids(toward, 0, 1, 2)
        t, s, _ = topo.largo(arista)
        medio = gmsh.model.getValue(1, arista, [np.interp(0.5, s, t)])
        lejos = []
        for x in puntas:
            if toward.dim == 0:
                d = [np.linalg.norm(x - gmsh.model.getValue(0, i, [])) for i in region]
            else:
                d = [gmsh.model.occ.getDistance(0, p, toward.dim, i)[0] for i in region for p in [self._punta(arista, x)]]
            lejos.append(min(d))
        if toward.dim == 0:
            al_medio = min(np.linalg.norm(medio - gmsh.model.getValue(0, i, [])) for i in region)
        else:
            occ = gmsh.model.occ
            point = occ.addPoint(*medio)
            al_medio = min(occ.getDistance(0, point, toward.dim, i)[0] for i in region)
            occ.remove([(0, point)])
        if al_medio < min(lejos) * (1 - 1e-6):
            return avances(n, ratio, "center")
        if math.isclose(*lejos, rel_tol=1e-6, abs_tol=1e-12):
            return avances(n, ratio, "ends")
        return avances(n, ratio, "inicio" if lejos[0] < lejos[1] else "fin")

    @staticmethod
    def _punta(arista, x):
        ends = [abs(t) for _, t in gmsh.model.getBoundary([(1, arista)], False, False)]
        return min(ends, key=lambda p: np.linalg.norm(x - gmsh.model.getValue(0, p, [])))

    @staticmethod
    def _vivo(body):
        if not body.ids:
            raise ModelError(
                f"{body.name} no longer exists and had mesh settings or heat generation; use reset_mesh() or "
                "clear_thermal_loads() and define them again"
            )
        return body

    @property
    def mesh(self):
        """The current mesh. It is generated if needed."""
        return self._malla if self._malla is not None else self.generate_mesh()

    def quality(self):
        """Element quality: 1 is the ideal shape and 0 or less is an invalid element."""
        return dict(self.mesh.quality)

    # ---- materiales, apoyos y cargas ------------------------------------------------
    def material(
        self, name, E=None, nu=0.3, density=None, conductivity=None, specific_heat=None,
        expansion=None, T_expansion=None,
    ):  # fmt: skip
        """Defines a material. Each property is a number, a table [(temperature, value), ...] or a file.

        Values are interpolated between the points of a table; outside them the value at the end is
        used. A file is a text file with the header "# MYONX_PROPERTY: YOUNGS_MODULUS" (or the name
        of the property) and rows "temperature, value". `expansion` is the secant coefficient measured
        from `T_expansion`; without it, from the stress-free temperature of `apply_temperature`.
        """
        self.materials[name] = MaterialSolido(
            E, nu, density, conductivity, specific_heat, expansion, T_expansion
        )
        return name

    def assign(self, material, *bodies):
        """Assigns a material to the bodies. With a single material this is not needed.

        Pieces and copies made later keep it.
        """
        if material not in self.materials:
            raise ModelError(f"material {material!r} does not exist")
        for c in self._lista(bodies):
            self._material_de.update(dict.fromkeys(c.ids, material))

    def _material_por_volumen(self, vivos):
        r = {i: self.materials[name] for i, name in self._material_de.items()}
        for cordon, de, *_ in self._cordones:
            r.update({i: r[j] for i in cordon.ids - r.keys() for j in sorted(de.ids & r.keys())[:1]})
        faltan = vivos - r.keys()
        if faltan and len(self.materials) != 1:
            raise ModelError(
                "define a material" if not self.materials else "some bodies have no material; use assign(material, body)"
            )
        r.update(dict.fromkeys(faltan, next(iter(self.materials.values()))))
        return r

    def support(self, region, kind=None, **values):
        """Restrains faces, edges or points.

        kind: "fixed", "normal" (frictionless: it only prevents motion perpendicular to the face;
        use it as a symmetry plane) or a list such as "ux uz". The `values` impose a displacement,
        for example uz=-0.001. Without kind, it restrains only the axes with a value, or all of
        them if there is none.
        """
        self._ids(region, *((2,) if kind == "normal" else (0, 1, 2)))
        if kind is None:
            kind = " ".join(values) or "fixed"
        if kind == "normal":
            if values:
                raise ModelError('a "normal" support takes no values')
            nombres = ("normal",)
        else:
            nombres = GDL if kind == "fixed" else tuple(dict.fromkeys((*kind.replace(",", " ").split(), *values)))
            for g in (*nombres, *values):
                if g not in GDL:
                    raise ModelError(f"unknown degree of freedom: {g!r}")
            for g, v in values.items():
                if not math.isfinite(v):
                    raise ModelError(f"{g} must be a finite number")
        self._apoyos.append((region, nombres, values))

    def _carga(self, region, dims, kind, valor):
        self._ids(region, *dims)
        self._cargas.append((region, kind, valor))

    def pressure(self, faces, p):
        """Pressure normal to the faces; positive pushes inward.

        `p` is a number or a function p(x, y, z), for example that of a liquid.
        """
        if not callable(p) and not math.isfinite(p):
            raise ModelError("the pressure must be a finite number")
        self._carga(faces, (2,), "pressure", p)

    def traction(self, faces, t):
        """Force per unit area in global axes: three numbers or a function t(x, y, z)."""
        self._carga(faces, (2,), "traction", t if callable(t) else _vector(t))

    def force(self, region, f):
        """Total force (fx, fy, fz), distributed by area on faces or equally among points."""
        self._carga(region, (0, 2), "force", _vector(f))

    def moment(self, faces, m):
        """Total moment (mx, my, mz) about the centroid of the faces, without net force."""
        self._carga(faces, (2,), "moment", _vector(m))

    def gravity(self, g):
        """Acceleration, for example (0, 0, -9.81). It needs the density of the material."""
        self._gravedad = _vector(g)

    # ---- cargas térmicas ----------------------------------------------------------------
    def temperature(self, region, T):
        """Prescribes the temperature of faces, edges or points.

        In thermal loads, each value is a number, a table [(time, value), ...] or a function of
        time (not of temperature). A face without thermal loads is insulated. On an edge shared by
        two faces with different temperatures, the last one defined applies.
        """
        self._ids(region, 0, 1, 2)
        self._termicas.append(("temperature", region, Serie("temperature", T)))

    def convection(self, faces, h, T_ambient, varies_with="time"):
        """Convection with film coefficient `h` and a fluid at `T_ambient`.

        `h` is a number, a table or a function. `varies_with` says what it depends on: "time", or
        the temperature of the "surface", of the "film" (mean of surface and fluid) or the
        "difference" between both, as in natural convection.
        """
        self._ids(faces, 2)
        h = Serie("h", h, min_size=0.0) if varies_with == "time" else Pelicula(h, varies_with)
        self._termicas.append(("convection", faces, h, Serie("ambient temperature", T_ambient)))

    def heat_flux(self, faces, q):
        """Heat per unit area; positive enters the solid."""
        self._ids(faces, 2)
        self._termicas.append(("heat_flux", faces, Serie("heat flux", q)))

    def heat_flow(self, faces, Q):
        """Total heat per unit time distributed over the faces; positive enters."""
        self._ids(faces, 2)
        self._termicas.append(("heat_flow", faces, Serie("heat flow", Q)))

    def heat_generation(self, body, q):
        """Heat generated per unit volume inside a body."""
        (c,) = self._lista([body])
        self._termicas.append(("heat_generation", c, Serie("heat generation", q)))

    def clear_thermal_loads(self):
        """Deletes the thermal loads and the applied temperature, to define another case."""
        self._termicas, self._temperatura = [], None

    def _problema_termico(self):
        self._activar()
        mesh = self.mesh
        pr = termico.Problema(mesh, self._material_por_volumen({b.body for b in mesh.bloques}))
        pr.uniones = self._uniones_de_malla()
        usadas = set()
        for kind, region, *v in self._termicas:
            if kind in ("temperature", "convection"):
                nuevas = {(kind, region.dim, i) for i in self._ids(region, 0, 1, 2)}
                if nuevas & usadas:
                    name = "a prescribed temperature" if kind == "temperature" else "convection"
                    raise ModelError(
                        f"the same region has {name} defined twice; use clear_thermal_loads() before defining another "
                        "load case"
                    )
                usadas |= nuevas
            if kind == "temperature":
                pr.fijas.append((self._nodos(region), *v))
            elif kind == "heat_generation":
                pr.flujos.append((termico.heat_generation(mesh, dict.fromkeys(self._vivo(region).ids, 1.0)), *v))
            elif kind == "convection" and isinstance(v[0], Pelicula):
                pr.peliculas.append(termico._Superficie(mesh, self._facetas(self._ids(region, 2)), *v))
            else:
                M, f, area = termico.superficie(mesh, self._facetas(self._ids(region, 2)))
                if kind == "convection":
                    pr.convecciones.append((M, f, *v))
                else:
                    pr.flujos.append((f if kind == "heat_flux" else f / area, *v))
        return pr

    def solve_thermal(self):
        """Steady-state temperatures."""
        return self._con_modelo(termico.permanente(self._problema_termico()))

    def _con_modelo(self, r):
        r.model = self
        return r

    def solve_transient(self, duration, steps, initial=20.0, method="euler", save_every=1):
        """Temperatures over time, in equal `steps`.

        initial: starting temperature, a number or a previous thermal result.
        method: "euler" or "crank-nicolson" (more accurate, but it oscillates if the temperature
        changes suddenly). After a sudden change, a step too short for the element size gives
        temperatures outside the possible range; the result warns about it.
        save_every: keeps one of every so many steps.
        """
        _positivo("duration", duration)
        steps, save_every = self._cuenta(steps), self._cuenta(save_every)
        pr = self._problema_termico()
        if isinstance(initial, termico.ThermalResults):
            T0 = self._llevar(initial, initial.temperature())
        elif isinstance(initial, (int, float, np.number)) and not isinstance(initial, bool) and math.isfinite(initial):
            T0 = np.full(len(pr.mesh.nodes), float(initial))
        else:
            raise ModelError("initial must be a number or a thermal result")
        return self._con_modelo(termico.transitorio(pr, T0, duration, steps, method, save_every))

    def _llevar(self, r, T):
        """Interpola un resultado térmico a la malla de este modelo."""
        m = self._malla
        return T.copy() if r.mesh is m else termico.llevar(r.mesh, T, m)

    def apply_temperature(self, source, stress_free=20.0, time=None):
        """Uses temperatures in the structural analysis: thermal expansion and properties.

        source: a thermal result, of this model or another with the same geometry and any mesh
        (it is taken by position: if you move the body, compute it again); a Myon-X results file
        (.myx); a number; or a function T(x, y, z). `stress_free` is the temperature at which the
        solid has no thermal strain. `time` chooses the time point of a transient result; without
        it, the last one. It replaces the previous temperature.
        """
        if not math.isfinite(stress_free):
            raise ModelError("stress_free must be a finite number")
        if isinstance(source, (str, Path)):
            source = leer_termico(localizar(source))
        es_resultado = isinstance(source, termico.ThermalResults)
        if es_resultado:
            source = (source, source.temperature(time))
        elif time is not None:
            raise ModelError("time is only used with a thermal result")
        elif not callable(source) and not (np.isscalar(source) and math.isfinite(source)):
            raise ModelError("the temperature must be a thermal result, a number or a function")
        self._temperatura = (source, float(stress_free))

    def _temperaturas(self):
        """(temperatura de cada nodo o None, temperatura sin esfuerzos)."""
        if self._temperatura is None:
            return None, 0.0
        source, T0 = self._temperatura
        x = self._malla.nodes
        if isinstance(source, tuple):
            r, origen = source
            T = self._llevar(r, origen)
            T[np.abs(T) < 1e-12 * np.abs(origen).max()] = 0.0  # redondeo de la interpolación
            informar(
                f"Temperatures mapped from the thermal mesh ({len(origen)} nodes, {origen.min():.5g} to "
                f"{origen.max():.5g}) to the structural mesh ({len(T)} nodes, {T.min():.5g} to {T.max():.5g})"
            )
            return T, T0
        if callable(source):
            return np.broadcast_to(self._evaluar(source, x), len(x)).copy(), T0
        return np.full(len(x), float(source)), T0

    # ---- solución ----------------------------------------------------------------------
    def _facetas(self, ids):
        return [f for i in sorted(ids) for f in self._malla.faces[i]]

    def _nodos(self, region):
        m = self._malla
        ids = self._ids(region, 0, 1, 2)
        if region.dim == 2:
            return np.unique(np.concatenate([c.ravel() for _, c in self._facetas(ids)]))
        if region.dim == 1:
            return np.unique(np.concatenate([m.edges[i] for i in ids]))
        return np.array(sorted(m.vertices[i] for i in ids))

    def _restricciones(self):
        r = solidos.Restricciones(len(self._malla.nodes))
        for region, nombres, values in self._apoyos:
            if nombres == ("normal",):
                for i in sorted(self._ids(region, 2)):
                    r.agregar(*self._normales(i))
                continue
            nodes = self._nodos(region)
            for g in nombres:
                r.agregar(nodes, EJES[g[1]], values.get(g, 0.0))
        return r

    def _normales(self, cara):
        """Normal exacta de la geometría en cada nodo de la malla de una cara."""
        nodes = np.unique(np.concatenate([c.ravel() for _, c in self._malla.faces[cara]]))
        x = self._malla.nodes[nodes]
        uv = gmsh.model.getParametrization(2, cara, x.ravel())
        return nodes, np.array(gmsh.model.getNormal(cara, uv)).reshape(-1, 3)

    def _fuerzas(self):
        m = self._malla
        f = np.zeros_like(m.nodes)
        for region, kind, v in self._cargas:
            if region.dim == 0:
                nodes = self._nodos(region)
                f[nodes] += v / len(nodes)
                continue
            faces = self._facetas(self._ids(region, 2))
            if kind == "pressure":
                faces = solidos.orientar_hacia_afuera(m, faces)
                funcion = v if callable(v) else (lambda x, y, z, p=v: p)
                f += solidos.integrar_caras(
                    m, faces, lambda x, n: -np.broadcast_to(self._evaluar(funcion, x), len(x))[:, None] * n
                )[0]
            elif kind == "traction":
                funcion = v if callable(v) else (lambda x, y, z, t=v: t)
                f += solidos.integrar_caras(m, faces, lambda x, n: self._evaluar(funcion, x))[0]
            elif kind == "force":
                _, area, _ = solidos.integrar_caras(m, faces)
                f += solidos.integrar_caras(m, faces, lambda x, n, t=v / area: t)[0]
            else:
                f += self._par(faces, v)
        return f

    @staticmethod
    def _evaluar(funcion, x):
        """Evalúa punto por punto, para admitir funciones con if o math."""
        r = np.array([funcion(*map(float, p)) for p in x], float)
        if not np.isfinite(r).all():
            raise ModelError("the load function returned a value that is not a finite number")
        return r

    def _par(self, faces, M):
        """Tracción t = w x (x - c) cuyo momento total es M."""
        m = self._malla
        _, _, c = solidos.integrar_caras(m, faces)
        J = []
        for e in np.eye(3):
            f, _, _ = solidos.integrar_caras(m, faces, lambda x, n, e=e: np.cross(e, x - c))
            J.append(np.cross(m.nodes - c, f).sum(0))
        w = np.linalg.solve(np.array(J).T, M)
        return solidos.integrar_caras(m, faces, lambda x, n: np.cross(w, x - c))[0]

    def solve(self, formulation="enhanced", method="auto"):
        """Meshes if needed, solves and returns the `GeometryResults`.

        formulation: for linear hexahedra, "enhanced" (no shear locking), "bbar" (nearly
        incompressible materials) or "full".
        """
        self._activar()
        mesh = self.mesh
        if not self._apoyos:
            raise ModelError("the model has no supports")
        materials = self._material_por_volumen({b.body for b in mesh.bloques})
        if self._gravedad.any() and any(x.density is None for x in materials.values()):
            raise ModelError("gravity needs the density of every material")
        r = solidos.solve(
            mesh, materials, self._restricciones(), self._fuerzas(), self._gravedad, formulation, method,
            *self._temperaturas(), self._uniones_de_malla(),
        )  # fmt: skip
        return GeometryResults(self, r)


class GeometryResults(solidos.SolidResults):
    """Results that can also be requested by face, edge, point or body."""

    def __init__(self, model, r):
        self.__dict__.update(r.__dict__)
        self._modelo = model

    def nodes(self, region):
        """Indices of the nodes of a selection or a body."""
        if self._modelo._malla is not self.mesh:
            raise ModelError("the model changed after solving; call solve() again")
        if isinstance(region, Body):
            return np.unique(np.concatenate([b.con.ravel() for b in self.mesh.bloques if b.body in region.ids]))
        return self._modelo._nodos(region)

    def reaction(self, region):
        """Total force [fx fy fz] that the supports exert on the region.

        Two regions that share an edge both count the nodes of that edge. To add them without
        repetition, ask for the reaction of `region1 + region2`.
        """
        return self.reactions[self.nodes(region)].sum(0)

    def values(self, region, name):
        """(points, values) of a result at the nodes of the region."""
        n = self.nodes(region)
        c = self.field(name, region.ids if isinstance(region, Body) else None)
        return self.mesh.nodes[n], c[n]

    def summary(self):
        a = np.abs(self.u).max(0)
        vm, donde = self.maximum("vm")
        r = self.reactions.sum(0)
        return "\n".join(
            [
                f"Mesh: {self.mesh.elements} elements, {len(self.mesh.nodes)} nodes",
                "Maximum displacement by axis: " + ", ".join(f"{g} {v:.5g}" for g, v in zip(GDL, a)),
                f"Maximum total displacement: {self.maximum('u')[0]:.5g}",
                f"Maximum von Mises stress: {vm:.5g} at ({', '.join(f'{x:.4g}' for x in donde)})",
                "Total reaction: " + ", ".join(f"{e} {v:.5g}" for e, v in zip(("fx", "fy", "fz"), r)),
            ]
        )
