"""Geometría paramétrica, malla y análisis de sólidos 3D con Gmsh y OpenCASCADE."""

from __future__ import annotations

import copy
import itertools
import math
import time
from pathlib import Path

import gmsh
import numpy as np

from . import externas, solidos, termico
from .errores import ModelError
from .informe import informar
from .mallador import ALGORITMO_2D, ALGORITMO_3D, Ajustes, Mallador, avances, ensamblar
from .piezas import Piezas, Topologia
from .propiedades import MaterialSolido, Pelicula, Serie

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
    """Referencia a un cuerpo. Sigue siendo válida después de partirlo, unirlo o moverlo."""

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
        """(mínimo, máximo) de la caja que lo contiene."""
        self.model._activar()
        c = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in self.ids])
        return c[:, :3].min(0), c[:, 3:].max(0)

    def faces(self, **filtros):
        return self.model.faces(self, **filtros)

    def edges(self, **filtros):
        return self.model.edges(self, **filtros)


class Selection:
    """Caras, aristas o puntos que cumplen una condición.

    La condición se evalúa al usarse, así que sigue valiendo si la geometría cambia.
    Se combinan con +, - y &.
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
        """Área de las caras o longitud de las aristas."""
        return sum(gmsh.model.occ.getMass(self.dim, i) for i in self.ids)


class SolidModel:
    """Sólidos 3D: geometría, malla, cargas y solución estática lineal.

    Usa cualquier sistema de unidades coherente. Dos cuerpos que se tocan no están
    pegados hasta que los juntas con `unir_caras` (conservan su material) o `unir`.
    """

    def __init__(self, name="model"):
        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            gmsh.option.setNumber("General.Terminal", 0)
        self._nombre = f"{name}-{next(_contador)}"
        gmsh.model.add(self._nombre)
        self.bodies: list[Body] = []
        self.materials: dict[str, MaterialSolido] = {}
        self._material_de: dict[int, str] = {}  # por volumen
        self._descendientes: dict[int, list[int]] = {}
        self._apoyos, self._cargas = [], []
        self._termicas = []
        self._temperatura = None
        self._gravedad = np.zeros(3)
        self._limpiar_malla_opciones()
        self._malla = None  # la de todos los sólidos; None si falta alguno o cambió un ajuste
        self._piezas, self._separados = Piezas(), frozenset()  # lo mallado, y qué volúmenes se pidieron aparte
        self._analisis = None  # análisis en curso; None antes de llamar a `analisis`
        self._otros = {}  # {análisis: (ajustes, mallas)} de los que no están en curso

    def close(self):
        """Libera la memoria de Gmsh. Los resultados ya calculados siguen siendo válidos."""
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
        """Bloque de `medidas` (dx, dy, dz) desde `esquina`."""
        p, d = _vector(corner), _vector(dimensions)
        for v in d:
            _positivo("each dimension", v)
        return self._nuevo(lambda: gmsh.model.occ.addBox(*p, *d), "box")

    def cylinder(self, base, axis, radius, height=None, angle=360):
        """Cilindro desde el centro de la `base`. Sin `altura` mide lo que mide `eje`."""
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
        """Cilindro de base elíptica en el plano X-Y, extruido en Z."""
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
        """Extruye un polígono, dado por puntos (x, y) o (x, y, z), a lo largo de `vector`."""
        v = _vector(vector)
        return self._nuevo(lambda: self._extruir(self._poligono(profile, holes), v), "extrusion")

    def revolve(self, profile, point, axis, angle=360, holes=()):
        """Gira un polígono alrededor del eje que pasa por `punto`."""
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
        """Importa los sólidos de un archivo STEP, IGES o BREP y devuelve una lista de cuerpos.

        `unidad` ("M", "MM", "INCH") convierte las medidas del archivo; sin ella se
        conservan sus números.
        """
        ruta = Path(file)
        if not ruta.is_file():
            raise ModelError(f"file not found: {file}")
        self._activar()
        gmsh.option.setString("Geometry.OCCTargetUnit", unit or "")
        try:
            ids = [t for d, t in gmsh.model.occ.importShapes(str(ruta)) if d == 3]
        except Exception as e:
            raise ModelError(f"could not read {ruta.name}: {e}") from None
        finally:
            gmsh.option.setString("Geometry.OCCTargetUnit", "")
        if not ids:
            raise ModelError(f"{ruta.name} contains no solids")
        return [self._registrar([i], ruta.stem) for i in ids]

    def export_cad(self, file):
        """Guarda la geometría (.step, .brep) o la malla (.msh, .stl, .inp, ...)."""
        self._activar()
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
        """Funde varios cuerpos en uno solo, sin frontera entre ellos y con el material del primero."""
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
        """Quita de `cuerpo` el volumen de las herramientas, que desaparecen salvo `conservar`."""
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
        """Deja en `cuerpo` solo el volumen que comparte con los otros."""
        (c,), hs = self._lista([body]), self._lista(others)
        for h in hs:
            self._booleana(gmsh.model.occ.intersect, self._dt([c]), self._dt([h]))
            h.ids = set()
            if not c.ids:
                raise ModelError("the bodies do not intersect")
        return c

    def split(self, body, point, normal, bonded=True):
        """Corta un cuerpo con un plano y devuelve los pedazos, ordenados según `normal`.

        Con `unidos` los pedazos siguen pegados por el corte; sin él quedan sueltos.
        La referencia original abarca todos los pedazos.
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
        limpiar = self._cortar(c, plano)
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

    def _cortar(self, c, plano):
        """Corta y devuelve los pedazos del plano que quedaron fuera del cuerpo."""
        self._booleana(gmsh.model.occ.fragment, self._dt([c]), [(2, plano)])
        usadas = {int(f) for _, i in gmsh.model.getEntities(3) for f in gmsh.model.getAdjacencies(3, i)[1]}
        return [(2, f) for _, f in gmsh.model.getEntities(2) if f not in usadas]

    def _parte(self, body, i):
        parte = Body(self, [i], f"{body.name}.{len(self.bodies) + 1}")
        self.bodies.append(parte)
        return parte

    def bond(self, *bodies):
        """Pega los cuerpos por las caras que se tocan; cada uno conserva su material.

        La malla queda continua en la unión, como un contacto pegado. Devuelve la
        selección de caras unidas.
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

    def fillet(self, body, edges, radius):
        """Redondea las aristas seleccionadas."""
        return self._borde(body, edges, lambda v, a: gmsh.model.occ.fillet(v, a, [radius]))

    def chamfer(self, body, edges, distance):
        """Hace un chaflán en las aristas seleccionadas."""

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

    def _transformar(self, bodies, op):
        cs = self._lista(bodies)
        self._activar()
        ids = {i for _, i in self._dt(cs)}
        if any(len(p & ids) == 1 for p in self._pares()):
            raise ModelError("the body is bonded to another one; move them together")
        op(self._dt(cs))
        gmsh.model.occ.synchronize()
        self._olvidar_mallas()
        return cs[0] if len(cs) == 1 else cs

    def move(self, *bodies, vector):
        v = _vector(vector)
        return self._transformar(bodies, lambda dt: gmsh.model.occ.translate(dt, *v))

    def rotate(self, *bodies, point, axis, angle):
        """Gira en grados alrededor del eje que pasa por `punto`."""
        p, e = _vector(point), _unitario(axis)
        return self._transformar(
            bodies, lambda dt: gmsh.model.occ.rotate(dt, *p, *e, math.radians(angle))
        )

    def copy(self, body, vector=(0, 0, 0)):
        """Copia independiente del cuerpo, desplazada por `vector`, con su mismo material."""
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

    # ---- selecciones -----------------------------------------------------------
    def faces(self, body=None, internal=False, **filtros):
        """Selecciona caras. Los filtros se combinan (todos se deben cumplir):

        x, y, z: la cara está en ese plano; acepta un número, o "min" o "max" para la más
            lejana de las caras perpendiculares a ese eje.
        normal: cara plana perpendicular a esa dirección, por ejemplo "z".
        radio: cara cilíndrica o esférica de ese radio.
        cerca: (punto, distancia), con el centro de la cara a esa distancia o menos.
        dentro: ((xmin, ymin, zmin), (xmax, ymax, zmax)), la cara cabe en esa caja.
        "min" y "max" también cuentan las caras unidas a otro cuerpo.
        Las caras entre dos cuerpos unidos solo aparecen con `interiores=True`.
        """
        return self._seleccion(2, body, internal, filtros)

    def edges(self, body=None, **filtros):
        """Selecciona aristas con los filtros x, y, z, cerca, dentro, radio y

        direccion: arista recta paralela a esa dirección.
        """
        return self._seleccion(1, body, True, filtros)

    def points(self, body=None, **filtros):
        """Selecciona vértices de la geometría con los filtros x, y, z, cerca y dentro."""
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
        """Pasa al análisis "termico" o "estructural". Cada uno tiene su propia malla.

        Los ajustes de malla que siguen valen solo para ese análisis. Los que se dieron
        antes de la primera llamada son comunes a los dos. Se puede volver a uno anterior:
        conserva sus ajustes y su malla.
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
        self._malla, self._piezas, self._separados = nada
        self._otros = {a: (ajustes, nada) for a, (ajustes, _) in self._otros.items()}

    def mesh_settings(self, size=None, order=None, curvature=None, min_size=None):
        """Ajustes generales de la malla.

        tamano: medida de los elementos (por defecto, 1/10 de la caja del modelo).
        orden: 2 (cuadráticos, recomendado) o 1 (lineales).
        curvatura: elementos por vuelta completa en caras curvas; 0 lo desactiva.
        minimo: medida mínima de los elementos (por defecto, 1/200 del tamaño general).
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
        """Borra las mallas y todos sus ajustes, y vuelve a los generales por defecto."""
        self._limpiar_malla_opciones()
        self._malla, self._piezas, self._separados = None, Piezas(), frozenset()

    def refine(self, region, size, transition=None):
        """Usa elementos de `tamano` en una zona.

        zona: un cuerpo, una selección de caras, aristas o puntos, una caja
        ((x1, y1, z1), (x2, y2, z2)) o una esfera (centro, radio). Desde el borde de la
        zona, el tamaño crece hasta el general en la distancia `alcance` (por defecto,
        cinco elementos).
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
        """Pone exactamente `n` elementos en cada arista.

        progresion: razón entre un elemento y el siguiente; mayor que 1 los concentra.
        hacia: dónde se concentran: "extremos", "centro", o una selección de puntos, aristas o
        caras a la que se acercan.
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
        """Malla ordenada en un cuerpo de seis caras, rectas o curvas.

        nx, ny y nz son los elementos en la dirección más cercana a cada eje. La
        `progresion` es la razón entre un elemento y el siguiente en cada dirección. En las
        direcciones de `extremos`, por ejemplo "xz", el tamaño crece desde los dos lados.
        Con hexaedros=False cada hexaedro se parte en seis tetraedros. Un cuerpo más complejo se
        puede `partir` en bloques de seis caras. Llamarlo de nuevo reemplaza los ajustes del cuerpo.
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
        """Malla cada cuerpo con hexaedros ordenados si su forma lo permite.

        Prueba primero la malla ordenada, después el barrido (si `barrido` lo permite) y deja con
        tetraedros los que no admiten ninguno. Las divisiones salen del tamaño de los elementos.
        Sin cuerpos vale para todos.
        """
        self._metodo(bodies, "automatica", {"sweep": bool(sweep)})

    def sweep_mesh(self, body, layers=None, source=None, ratio=1, ends=False, elements="hexahedra"):
        """Malla una cara del cuerpo y la repite por capas hasta la cara opuesta.

        Sirve en placas con agujeros, perfiles, tubos y discos, y en tramos que giran alrededor de
        un eje. `desde` es la cara de origen; sin ella se elige sola. Sin `capas`, su número sale
        del tamaño de los elementos. Con elementos="prismas" la cara lleva triángulos.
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
        """Malla con tetraedros por el método "delaunay", "frontal" o "hxt". Sin cuerpos, en todos."""
        if algorithm not in ALGORITMO_3D:
            raise ModelError(f"algorithm must be {', '.join(repr(a) for a in ALGORITMO_3D)}")
        self._metodo(bodies, "tetrahedra", {"algorithm": algorithm})

    def split_into_hexahedra(self, *bodies):
        """Malla con tetraedros y parte cada uno en cuatro hexaedros. Sirve en cualquier forma.

        Los hexaedros quedan deformados: con el mismo número de nodos, los tetraedros cuadráticos
        suelen dar mejores esfuerzos. Sin cuerpos vale para todos.
        """
        self._metodo(bodies, "hexahedra", {})

    def face_mesh(self, faces, shape="quadrilaterals", algorithm=None):
        """Malla unas caras con "triangulos" o "cuadrilateros".

        algoritmo: "delaunay", "frontal", "adaptado" o "cuadros"; sin él se elige solo. Un cuerpo de
        tetraedros se une a los cuadriláteros con pirámides.
        """
        self._ids(faces, 2)
        if shape not in ("triangles", "quadrilaterals"):
            raise ModelError('shape must be "triangles" or "quadrilaterals"')
        if algorithm is not None and algorithm not in ALGORITMO_2D:
            raise ModelError(f"algorithm must be {', '.join(repr(a) for a in ALGORITMO_2D)}")
        self._formas_caras.append((faces, shape, algorithm))
        self._malla = None

    def inflation(self, faces, thickness, n=3, growth=1.2, body=None):
        """Pone `n` capas delgadas de elementos junto a unas caras, hacia adentro del cuerpo.

        espesor: el de la primera capa, la que toca la superficie. crecimiento: razón entre una
        capa y la que sigue hacia adentro. cuerpo: en cuál van, si dos comparten la cara.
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

        for region, tam, transition in self._locales:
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
        """Genera la malla con los ajustes actuales y la devuelve.

        Con uno o más cuerpos malla solo esos, sin tocar la malla de los demás. Donde comparten una
        cara con uno que ya tiene malla, usan sus mismos nodos. Sin cuerpos completa los que faltan:
        los que se mallaron por separado conservan su malla.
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
        piezas = mallador.generar(faltan, previas) if faltan else previas
        mesh = ensamblar(piezas, mallador.topo, ajustes.order)
        piezas.mesh = mesh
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

    def clear_mesh(self, *bodies):
        """Quita la malla de unos cuerpos sin tocar la de los demás. Se hace otra vez al mallar o resolver."""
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
            self._piezas.mesh = ensamblar(self._piezas, topo, self._general["order"])

    def _ajustes_del_mallador(self, vivos):
        """Traduce los ajustes a los números de volumen, cara y arista de Gmsh."""
        a, b = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in vivos]).reshape(-1, 2, 3).transpose(1, 0, 2)
        g = self._general
        general = g["size"] or float(np.linalg.norm(b.max(0) - a.min(0))) / 10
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
        """La malla actual. La genera si hace falta."""
        return self._malla if self._malla is not None else self.generate_mesh()

    def quality(self):
        """Calidad de los elementos: 1 es la forma ideal y 0 o menos es un elemento inválido."""
        return dict(self.mesh.quality)

    # ---- materiales, apoyos y cargas ------------------------------------------------
    def material(
        self, name, E=None, nu=0.3, density=None, conductivity=None, specific_heat=None,
        expansion=None, T_expansion=None,
    ):  # fmt: skip
        """Define un material. Cada propiedad es un número o una tabla [(temperatura, valor), ...].

        Entre los puntos de una tabla se interpola, y fuera de ellos se usa el valor del
        extremo. La dilatación es el coeficiente secante medido desde `T_dilatacion`; sin
        ella, desde la temperatura sin esfuerzos de `aplicar_temperatura`.
        """
        self.materials[name] = MaterialSolido(
            E, nu, density, conductivity, specific_heat, expansion, T_expansion
        )
        return name

    def assign(self, material, *bodies):
        """Asigna un material a los cuerpos. Con un solo material definido no hace falta.

        Los pedazos y las copias que salgan después lo conservan.
        """
        if material not in self.materials:
            raise ModelError(f"material {material!r} does not exist")
        for c in self._lista(bodies):
            self._material_de.update(dict.fromkeys(c.ids, material))

    def _material_por_volumen(self, vivos):
        r = {i: self.materials[name] for i, name in self._material_de.items()}
        faltan = vivos - r.keys()
        if faltan and len(self.materials) != 1:
            raise ModelError(
                "define a material" if not self.materials else "some bodies have no material; use assign(material, body)"
            )
        r.update(dict.fromkeys(faltan, next(iter(self.materials.values()))))
        return r

    def support(self, region, kind=None, **values):
        """Restringe caras, aristas o puntos.

        tipo: "fijo", "normal" (sin fricción: solo impide moverse perpendicular a la
        cara; sirve como plano de simetría) o una lista como "ux uz". Los `valores`
        imponen un desplazamiento, por ejemplo uz=-0.001. Sin tipo, restringe solo los
        ejes con valor, o todos si no hay ninguno.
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
        """Presión perpendicular a las caras; positiva empuja hacia adentro.

        `p` es un número o una función p(x, y, z), por ejemplo la de un líquido.
        """
        if not callable(p) and not math.isfinite(p):
            raise ModelError("the pressure must be a finite number")
        self._carga(faces, (2,), "pressure", p)

    def traction(self, faces, t):
        """Fuerza por unidad de área en ejes globales: tres números o una función t(x, y, z)."""
        self._carga(faces, (2,), "traction", t if callable(t) else _vector(t))

    def force(self, region, f):
        """Fuerza total (fx, fy, fz), repartida por área en caras o por igual entre puntos."""
        self._carga(region, (0, 2), "force", _vector(f))

    def moment(self, faces, m):
        """Momento total (mx, my, mz) respecto al centroide de las caras, sin fuerza neta."""
        self._carga(faces, (2,), "moment", _vector(m))

    def gravity(self, g):
        """Aceleración, por ejemplo (0, 0, -9.81). Necesita la densidad del material."""
        self._gravedad = _vector(g)

    # ---- cargas térmicas ----------------------------------------------------------------
    def temperature(self, region, T):
        """Fija la temperatura de caras, aristas o puntos.

        En las cargas térmicas, cada valor es un número, una tabla [(tiempo, valor), ...]
        o una función del tiempo (no de la temperatura). Una cara sin carga térmica está
        aislada. En una arista que comparten dos caras con temperaturas distintas vale la
        última que se definió.
        """
        self._ids(region, 0, 1, 2)
        self._termicas.append(("temperature", region, Serie("temperature", T)))

    def convection(self, faces, h, T_ambient, varies_with="time"):
        """Convección con coeficiente `h` y un fluido a `T_ambiente`.

        `h` es un número, una tabla o una función. `segun` dice de qué depende: "tiempo", o la
        temperatura de la "superficie", la de la "pelicula" (media entre superficie y fluido) o la
        "diferencia" entre ambas, como en la convección natural.
        """
        self._ids(faces, 2)
        h = Serie("h", h, min_size=0.0) if varies_with == "time" else Pelicula(h, varies_with)
        self._termicas.append(("convection", faces, h, Serie("ambient temperature", T_ambient)))

    def heat_flux(self, faces, q):
        """Calor por unidad de área; positivo entra al sólido."""
        self._ids(faces, 2)
        self._termicas.append(("heat_flux", faces, Serie("heat flux", q)))

    def heat_flow(self, faces, Q):
        """Calor total por unidad de tiempo repartido en las caras; positivo entra."""
        self._ids(faces, 2)
        self._termicas.append(("heat_flow", faces, Serie("heat flow", Q)))

    def heat_generation(self, body, q):
        """Calor generado por unidad de volumen dentro de un cuerpo."""
        (c,) = self._lista([body])
        self._termicas.append(("heat_generation", c, Serie("heat generation", q)))

    def clear_thermal_loads(self):
        """Borra las cargas térmicas y la temperatura aplicada, para definir otro caso."""
        self._termicas, self._temperatura = [], None

    def _problema_termico(self):
        self._activar()
        mesh = self.mesh
        pr = termico.Problema(mesh, self._material_por_volumen({b.body for b in mesh.bloques}))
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
        """Temperaturas en régimen permanente."""
        return self._con_modelo(termico.permanente(self._problema_termico()))

    def _con_modelo(self, r):
        r.model = self
        return r

    def solve_transient(self, duration, steps, initial=20.0, method="euler", save_every=1):
        """Temperaturas a lo largo del tiempo, en `pasos` iguales.

        inicial: temperatura de partida, un número o un resultado térmico anterior.
        metodo: "euler" o "crank-nicolson" (más preciso, pero oscila si la temperatura
        cambia de golpe). Tras un cambio brusco, un paso muy corto para el tamaño de los
        elementos da temperaturas fuera del rango posible; el resultado lo avisa.
        guardar: conserva uno de cada tantos pasos.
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

    def apply_temperature(self, source, stress_free=20.0, time=None, nodes=None, scale=1.0):
        """Usa temperaturas en el análisis estructural: dilatación y propiedades.

        fuente: un resultado térmico, de este modelo o de otro con la misma geometría y
        cualquier malla (se toma por posición: si mueves el cuerpo, calcúlalo de nuevo);
        un número; o una función T(x, y, z). `sin_esfuerzos` es la
        temperatura a la que el sólido no está dilatado. `tiempo` elige el instante de un
        resultado transitorio; sin él se usa el último. Reemplaza la temperatura anterior.
        """
        if not math.isfinite(stress_free):
            raise ModelError("stress_free must be a finite number")
        if externas.es_ruta(source):
            source = externas.leer(source, nodes, scale)
        elif nodes is not None or scale != 1:
            raise ModelError("nodes and scale are only used with a results file")
        es_resultado = isinstance(source, termico.ThermalResults)
        if es_resultado:
            source = (source, source.temperature(time))
        elif time is not None:
            raise ModelError("time is only used with a thermal result")
        elif not isinstance(source, externas.Nube) and not callable(source) and not (np.isscalar(source) and math.isfinite(source)):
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
        if isinstance(source, externas.Nube):
            T = source.interpolar(x)
            informar(
                f"Temperatures mapped from {source.origen} ({len(source.T)} points, {source.T.min():.5g} to "
                f"{source.T.max():.5g}) to the structural mesh ({len(T)} nodes, {T.min():.5g} to {T.max():.5g})"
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
        """Malla si hace falta, resuelve y devuelve los `ResultadosGeometria`.

        formulacion: para hexaedros lineales, "mejorada" (sin bloqueo por cortante),
        "bbar" (materiales casi incompresibles) o "completa".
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
            *self._temperaturas(),
        )  # fmt: skip
        return GeometryResults(self, r)


class GeometryResults(solidos.SolidResults):
    """Resultados que además se pueden pedir por cara, arista, punto o cuerpo."""

    def __init__(self, model, r):
        self.__dict__.update(r.__dict__)
        self._modelo = model

    def nodes(self, region):
        """Índices de los nodos de una selección o un cuerpo."""
        if self._modelo._malla is not self.mesh:
            raise ModelError("the model changed after solving; call solve() again")
        if isinstance(region, Body):
            return np.unique(np.concatenate([b.con.ravel() for b in self.mesh.bloques if b.body in region.ids]))
        return self._modelo._nodos(region)

    def reaction(self, region):
        """Fuerza total [fx fy fz] que los apoyos ejercen en la zona.

        Dos zonas que comparten una arista cuentan las dos los nodos de esa arista. Para
        sumarlas sin repetir, pide la reacción de `zona1 + zona2`.
        """
        return self.reactions[self.nodes(region)].sum(0)

    def values(self, region, name):
        """(puntos, valores) de un resultado en los nodos de la zona."""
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
