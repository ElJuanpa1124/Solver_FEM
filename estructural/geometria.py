"""Geometría paramétrica, malla y análisis de sólidos 3D con Gmsh y OpenCASCADE."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import gmsh
import numpy as np

from . import solidos
from .errores import ErrorModelo
from .formas import FORMAS
from .malla import Bloque, Malla

EJES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
GDL = ("ux", "uy", "uz")
# Número de tipo de Gmsh -> elemento propio
TIPOS = {2: "tri3", 9: "tri6", 3: "cua4", 16: "cua8", 4: "tet4", 11: "tet10", 5: "hex8", 17: "hex20", 6: "pri6", 18: "pri15"}
_contador = itertools.count(1)


def _vector(v, nombre="vector"):
    if isinstance(v, str):
        if v.lower() not in EJES:
            raise ErrorModelo(f'{nombre} debe ser "x", "y", "z" o tres números')
        return np.array(EJES[v.lower()])
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ErrorModelo(f"{nombre} debe tener tres números finitos")
    return a


def _unitario(v, nombre="direccion"):
    a = _vector(v, nombre)
    n = np.linalg.norm(a)
    if n == 0:
        raise ErrorModelo(f"{nombre} no puede ser cero")
    return a / n


def _positivo(nombre, v):
    if not (math.isfinite(v) and v > 0):
        raise ErrorModelo(f"{nombre} debe ser mayor que cero, y es {v!r}")
    return float(v)


class Cuerpo:
    """Referencia a un cuerpo. Sigue siendo válida después de partirlo, unirlo o moverlo."""

    def __init__(self, modelo, ids, nombre):
        self.modelo, self.ids, self.nombre = modelo, set(ids), nombre

    def __repr__(self):
        return f"<Cuerpo {self.nombre}>"

    @property
    def volumen(self):
        self.modelo._activar()
        return sum(gmsh.model.occ.getMass(3, i) for i in self.ids)

    @property
    def centro(self):
        self.modelo._activar()
        m = [(gmsh.model.occ.getMass(3, i), gmsh.model.occ.getCenterOfMass(3, i)) for i in self.ids]
        return sum(v * np.array(c) for v, c in m) / sum(v for v, _ in m)

    @property
    def caja(self):
        """(mínimo, máximo) de la caja que lo contiene."""
        self.modelo._activar()
        c = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in self.ids])
        return c[:, :3].min(0), c[:, 3:].max(0)

    def caras(self, **filtros):
        return self.modelo.caras(self, **filtros)

    def aristas(self, **filtros):
        return self.modelo.aristas(self, **filtros)


class Seleccion:
    """Caras, aristas o puntos que cumplen una condición.

    La condición se evalúa al usarse, así que sigue valiendo si la geometría cambia.
    Se combinan con +, - y &.
    """

    def __init__(self, modelo, dim, buscar, texto):
        self.modelo, self.dim, self._buscar, self.texto = modelo, dim, buscar, texto

    def __repr__(self):
        return f"<{self.texto}>"

    @property
    def ids(self):
        self.modelo._activar()
        return set(self._buscar())

    def __len__(self):
        return len(self.ids)

    def _con(self, otra, op, signo):
        if not isinstance(otra, Seleccion) or otra.dim != self.dim or otra.modelo is not self.modelo:
            raise ErrorModelo("solo se combinan selecciones del mismo tipo y modelo")
        return Seleccion(
            self.modelo, self.dim, lambda: op(self.ids, otra.ids), f"{self.texto} {signo} {otra.texto}"
        )

    def __add__(self, otra):
        return self._con(otra, set.union, "+")

    def __sub__(self, otra):
        return self._con(otra, set.difference, "-")

    def __and__(self, otra):
        return self._con(otra, set.intersection, "&")

    @property
    def medida(self):
        """Área de las caras o longitud de las aristas."""
        return sum(gmsh.model.occ.getMass(self.dim, i) for i in self.ids)


class ModeloSolido:
    """Sólidos 3D: geometría, malla, cargas y solución estática lineal.

    Usa cualquier sistema de unidades coherente. Dos cuerpos que se tocan no están
    pegados hasta que los juntas con `unir_caras` (conservan su material) o `unir`.
    """

    def __init__(self, nombre="modelo"):
        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            gmsh.option.setNumber("General.Terminal", 0)
        self._nombre = f"{nombre}-{next(_contador)}"
        gmsh.model.add(self._nombre)
        self.cuerpos: list[Cuerpo] = []
        self.materiales: dict[str, solidos.MaterialSolido] = {}
        self._asignados: list[tuple[Cuerpo, str]] = []
        self._apoyos, self._cargas = [], []
        self._gravedad = np.zeros(3)
        self._limpiar_malla_opciones()
        self._malla = None

    def cerrar(self):
        """Libera la memoria de Gmsh. Los resultados ya calculados siguen siendo válidos."""
        self._activar()
        gmsh.model.remove()

    def _activar(self):
        try:
            gmsh.model.setCurrent(self._nombre)
        except Exception:
            raise ErrorModelo("este modelo ya está cerrado") from None

    # ---- cuerpos básicos ---------------------------------------------------
    def _nuevo(self, crear, nombre):
        self._activar()
        try:
            ids = crear()
        except Exception as e:
            raise ErrorModelo(f"no se pudo crear {nombre}: {e}") from None
        return self._registrar([ids] if isinstance(ids, int) else ids, nombre)

    def _registrar(self, ids, nombre):
        self._malla = None
        gmsh.model.occ.synchronize()
        c = Cuerpo(self, ids, f"{nombre} {len(self.cuerpos) + 1}")
        self.cuerpos.append(c)
        return c

    def caja(self, esquina, medidas):
        """Bloque de `medidas` (dx, dy, dz) desde `esquina`."""
        p, d = _vector(esquina), _vector(medidas)
        for v in d:
            _positivo("cada medida", v)
        return self._nuevo(lambda: gmsh.model.occ.addBox(*p, *d), "caja")

    def cilindro(self, base, eje, radio, altura=None, angulo=360):
        """Cilindro desde el centro de la `base`. Sin `altura` mide lo que mide `eje`."""
        p, d = _vector(base), _vector(eje)
        if altura is not None:
            d = _unitario(d) * _positivo("altura", altura)
        _positivo("radio", radio)
        return self._nuevo(
            lambda: gmsh.model.occ.addCylinder(*p, *d, radio, angle=math.radians(angulo)), "cilindro"
        )

    def cono(self, base, eje, radio1, radio2):
        p, d = _vector(base), _vector(eje)
        return self._nuevo(lambda: gmsh.model.occ.addCone(*p, *d, radio1, radio2), "cono")

    def esfera(self, centro, radio):
        p = _vector(centro)
        _positivo("radio", radio)
        return self._nuevo(lambda: gmsh.model.occ.addSphere(*p, radio), "esfera")

    def toro(self, centro, radio, radio_tubo):
        p = _vector(centro)
        return self._nuevo(lambda: gmsh.model.occ.addTorus(*p, radio, radio_tubo), "toro")

    def cilindro_eliptico(self, centro, radio_x, radio_y, altura):
        """Cilindro de base elíptica en el plano X-Y, extruido en Z."""
        p = _vector(centro)
        _positivo("radio_x", radio_x), _positivo("radio_y", radio_y), _positivo("altura", altura)

        def crear():
            o = gmsh.model.occ
            giro = 0 if radio_x >= radio_y else math.pi / 2
            s = o.addDisk(*p, max(radio_x, radio_y), min(radio_x, radio_y))
            o.rotate([(2, s)], *p, 0, 0, 1, giro)
            return self._extruir(s, (0, 0, altura))

        return self._nuevo(crear, "cilindro elíptico")

    @staticmethod
    def _extruir(superficie, v):
        r = gmsh.model.occ.extrude([(2, superficie)], *v)
        gmsh.model.occ.remove([(2, superficie)])
        return [t for d, t in r if d == 3]

    @staticmethod
    def _poligono(contorno, agujeros=()):
        o = gmsh.model.occ
        lazos = []
        for c in (contorno, *agujeros):
            pts = [o.addPoint(*_vector((*p, 0) if len(p) == 2 else p)) for p in c]
            if len(pts) < 3:
                raise ErrorModelo("un contorno necesita al menos tres puntos")
            lineas = [o.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]
            lazos.append(o.addCurveLoop(lineas))
        return o.addPlaneSurface(lazos)

    def extruir(self, contorno, vector, agujeros=()):
        """Extruye un polígono, dado por puntos (x, y) o (x, y, z), a lo largo de `vector`."""
        v = _vector(vector)
        return self._nuevo(lambda: self._extruir(self._poligono(contorno, agujeros), v), "extrusión")

    def revolucionar(self, contorno, punto, eje, angulo=360, agujeros=()):
        """Gira un polígono alrededor del eje que pasa por `punto`."""
        p, e = _vector(punto), _unitario(eje)

        def crear():
            # En dos mitades: así ninguna cara se cierra sobre sí misma.
            partes, o = [], gmsh.model.occ
            pasos = 2 if angulo > 180 else 1
            a = math.radians(angulo) / pasos
            for k in range(pasos):
                s = self._poligono(contorno, agujeros)
                if k:
                    o.rotate([(2, s)], *p, *e, a * k)
                partes += [(3, t) for d, t in o.revolve([(2, s)], *p, *e, a) if d == 3]
                o.remove([(2, s)])
            if pasos == 1:
                return [t for _, t in partes]
            return [t for d, t in o.fuse(partes[:1], partes[1:])[0] if d == 3]

        return self._nuevo(crear, "revolución")

    def importar(self, archivo, unidad=None):
        """Importa los sólidos de un archivo STEP, IGES o BREP y devuelve una lista de cuerpos.

        `unidad` ("M", "MM", "INCH") convierte las medidas del archivo; sin ella se
        conservan sus números.
        """
        ruta = Path(archivo)
        if not ruta.is_file():
            raise ErrorModelo(f"no existe el archivo {archivo}")
        self._activar()
        gmsh.option.setString("Geometry.OCCTargetUnit", unidad or "")
        try:
            ids = [t for d, t in gmsh.model.occ.importShapes(str(ruta)) if d == 3]
        except Exception as e:
            raise ErrorModelo(f"no se pudo leer {ruta.name}: {e}") from None
        finally:
            gmsh.option.setString("Geometry.OCCTargetUnit", "")
        if not ids:
            raise ErrorModelo(f"{ruta.name} no contiene sólidos")
        return [self._registrar([i], ruta.stem) for i in ids]

    def exportar(self, archivo):
        """Guarda la geometría (.step, .brep) o la malla (.msh, .stl, .inp, ...)."""
        self._activar()
        gmsh.write(str(archivo))

    # ---- operaciones ---------------------------------------------------------
    def _lista(self, cuerpos):
        planos = []
        for c in cuerpos:
            planos += self._lista(c) if isinstance(c, (list, tuple)) else [c]
        for c in planos:
            if not isinstance(c, Cuerpo) or c.modelo is not self:
                raise ErrorModelo(f"{c!r} no es un cuerpo de este modelo")
            if not c.ids:
                raise ErrorModelo(f"{c.nombre} ya no existe: se usó en otra operación")
        return list(dict.fromkeys(planos))

    @staticmethod
    def _dt(cuerpos):
        return [(3, i) for i in sorted(set().union(*(c.ids for c in cuerpos)))]

    def _booleana(self, op, objetos, herramientas, **opciones):
        """Aplica la operación y actualiza las referencias de todos los cuerpos."""
        self._activar()
        entrada = objetos + herramientas
        try:
            salida, mapa = op(objetos, herramientas, **opciones)
        except Exception as e:
            raise ErrorModelo(f"falló la operación geométrica: {e}") from None
        gmsh.model.occ.synchronize()
        self._malla = None
        if op == gmsh.model.occ.fuse:  # Gmsh no siempre llena el mapa de esta operación
            mapa = [salida] * len(entrada)
        nuevo = {t: [x for d, x in m if d == 3] for (dim, t), m in zip(entrada, mapa) if dim == 3}
        for c in self.cuerpos:
            c.ids = set().union(*([i] if i not in nuevo else nuevo[i] for i in c.ids), set())
        if set().union(*(c.ids for c in self.cuerpos)) != {t for _, t in gmsh.model.getEntities(3)}:
            raise ErrorModelo("Gmsh devolvió un resultado incompleto en la operación geométrica")
        return mapa

    def unir(self, *cuerpos):
        """Funde varios cuerpos en uno solo, sin frontera entre ellos."""
        cs = self._lista(cuerpos)
        if len(cs) < 2:
            raise ErrorModelo("unir necesita al menos dos cuerpos")
        dt = self._dt(cs)
        self._booleana(gmsh.model.occ.fuse, dt[:1], dt[1:])
        for c in cs[1:]:
            c.ids = set()
        return cs[0]

    def restar(self, cuerpo, *herramientas, conservar=False):
        """Quita de `cuerpo` el volumen de las herramientas, que desaparecen salvo `conservar`."""
        (c,), hs = self._lista([cuerpo]), self._lista(herramientas)
        self._booleana(gmsh.model.occ.cut, self._dt([c]), self._dt(hs), removeTool=not conservar)
        if not conservar:
            for h in hs:
                h.ids = set()
        if not c.ids:
            raise ErrorModelo("la resta no dejó nada del cuerpo")
        return c

    def intersecar(self, cuerpo, *otros):
        """Deja en `cuerpo` solo el volumen que comparte con los otros."""
        (c,), hs = self._lista([cuerpo]), self._lista(otros)
        for h in hs:
            self._booleana(gmsh.model.occ.intersect, self._dt([c]), self._dt([h]))
            h.ids = set()
            if not c.ids:
                raise ErrorModelo("los cuerpos no se cruzan")
        return c

    def partir(self, cuerpo, punto, normal, unidos=True):
        """Corta un cuerpo con un plano y devuelve los pedazos, ordenados según `normal`.

        Con `unidos` los pedazos siguen pegados por el corte; sin él quedan sueltos.
        La referencia original abarca todos los pedazos.
        """
        (c,) = self._lista([cuerpo])
        p, n = _vector(punto, "punto"), _unitario(normal, "normal")
        a, b = c.caja
        lado = 4 * (np.linalg.norm(b - a) + np.linalg.norm((a + b) / 2 - p))
        o = gmsh.model.occ
        plano = o.addRectangle(p[0] - lado / 2, p[1] - lado / 2, p[2], lado, lado)
        eje = np.cross([0, 0, 1], n)
        if np.linalg.norm(eje) > 1e-12:
            o.rotate([(2, plano)], *p, *eje, math.atan2(np.linalg.norm(eje), n[2]))
        antes = len(c.ids)
        mapa = self._booleana(o.fragment, self._dt([c]), [(2, plano)])
        caras = {i for t in c.ids for i in gmsh.model.getAdjacencies(3, t)[1]}
        sobran = [(d, t) for d, t in mapa[-1] if d == 2 and t not in caras]
        o.remove(sobran, recursive=True)
        o.synchronize()
        if len(c.ids) == antes:
            raise ErrorModelo("el plano no corta al cuerpo")
        if not unidos:
            sueltos = [o.copy([x])[0][1] for x in self._dt([c])]  # juntos conservarían la cara común
            o.remove(self._dt([c]), recursive=True)
            o.synchronize()
            c.ids = set(sueltos)
        orden = sorted(c.ids, key=lambda i: float(np.array(o.getCenterOfMass(3, i)) @ n))
        return [self._parte(c, i) for i in orden]

    def _parte(self, cuerpo, i):
        parte = Cuerpo(self, [i], f"{cuerpo.nombre}.{len(self.cuerpos) + 1}")
        self.cuerpos.append(parte)
        return parte

    def unir_caras(self, *cuerpos):
        """Pega los cuerpos por las caras que se tocan; cada uno conserva su material.

        La malla queda continua en la unión, como un contacto pegado. Devuelve la
        selección de caras unidas.
        """
        cs = self._lista(cuerpos)
        dt = self._dt(cs)
        if len(dt) < 2:
            raise ErrorModelo("unir_caras necesita al menos dos cuerpos")
        antes = sum(gmsh.model.occ.getMass(*x) for x in dt)
        self._booleana(gmsh.model.occ.fragment, dt[:1], dt[1:])
        despues = sum(gmsh.model.occ.getMass(*x) for x in self._dt(cs))
        if despues < antes * (1 - 1e-6):
            raise ErrorModelo("los cuerpos se traslapan; réstalos o ajusta sus medidas antes de unir sus caras")
        unidas = self._interiores(set().union(*(c.ids for c in cs)))
        grupos = {i: {i} for _, i in self._dt(cs)}
        for a, b in unidas.values():
            g = grupos[a] | grupos[b]
            for i in g:
                grupos[i] = g
        sueltos = [c.nombre for c in cs if all(len(grupos[i]) == len(grupos[i] & c.ids) for i in c.ids)]
        if sueltos:
            raise ErrorModelo(f"no comparten ninguna cara con los demás: {', '.join(sueltos)}")
        return Seleccion(
            self, 2, lambda: self._interiores(set().union(*(c.ids for c in cs))), "caras unidas"
        )

    @staticmethod
    def _interiores(volumenes):
        """{cara: (volumen, volumen)} de las caras compartidas."""
        r = {}
        for v in volumenes:
            for f in gmsh.model.getAdjacencies(3, v)[1]:
                r.setdefault(int(f), []).append(v)
        return {f: tuple(v) for f, v in r.items() if len(v) == 2}

    def redondear(self, cuerpo, aristas, radio):
        """Redondea las aristas seleccionadas."""
        return self._borde(cuerpo, aristas, lambda v, a: gmsh.model.occ.fillet(v, a, [radio]))

    def achaflanar(self, cuerpo, aristas, distancia):
        """Hace un chaflán en las aristas seleccionadas."""

        def op(v, a):
            caras = [int(gmsh.model.getAdjacencies(1, i)[0][0]) for i in a]
            return gmsh.model.occ.chamfer(v, a, caras, [distancia])

        return self._borde(cuerpo, aristas, op)

    def _borde(self, cuerpo, aristas, op):
        (c,) = self._lista([cuerpo])
        if len(c.ids) != 1:
            raise ErrorModelo("redondea o achaflana antes de partir el cuerpo")
        if self._interiores(set().union(*(k.ids for k in self.cuerpos))).keys() & self.caras(c, interiores=True).ids:
            raise ErrorModelo("redondea o achaflana antes de unir caras con otro cuerpo")
        ids = sorted(self._ids(aristas, 1) & c.aristas().ids)
        if not ids:
            raise ErrorModelo("las aristas no pertenecen al cuerpo")
        viejo = set(c.ids)
        try:
            r = op(list(c.ids), ids)
        except Exception as e:
            raise ErrorModelo(f"no se pudo modificar la arista; prueba con una medida menor ({e})") from None
        gmsh.model.occ.synchronize()
        nuevos = {t for d, t in r if d == 3}
        for k in self.cuerpos:
            if k.ids & viejo:
                k.ids = (k.ids - viejo) | nuevos
        self._malla = None
        return c

    def _transformar(self, cuerpos, op):
        cs = self._lista(cuerpos)
        self._activar()
        op(self._dt(cs))
        gmsh.model.occ.synchronize()
        self._malla = None
        return cs[0] if len(cs) == 1 else cs

    def mover(self, *cuerpos, vector):
        v = _vector(vector)
        return self._transformar(cuerpos, lambda dt: gmsh.model.occ.translate(dt, *v))

    def girar(self, *cuerpos, punto, eje, angulo):
        """Gira en grados alrededor del eje que pasa por `punto`."""
        p, e = _vector(punto), _unitario(eje)
        return self._transformar(
            cuerpos, lambda dt: gmsh.model.occ.rotate(dt, *p, *e, math.radians(angulo))
        )

    def copiar(self, cuerpo, vector=(0, 0, 0)):
        """Copia independiente del cuerpo, desplazada por `vector`, con su mismo material."""
        (c,), v = self._lista([cuerpo]), _vector(vector)
        self._activar()
        dt = gmsh.model.occ.copy(self._dt([c]))
        gmsh.model.occ.translate(dt, *v)
        nueva = self._registrar([t for _, t in dt], "copia")
        self._asignados += [(nueva, m) for k, m in self._asignados if k is c]
        return nueva

    def eliminar(self, *cuerpos):
        cs = self._lista(cuerpos)
        self._activar()
        dt = self._dt(cs)
        gmsh.model.occ.remove(dt, recursive=True)
        gmsh.model.occ.synchronize()
        quitados = {i for _, i in dt}
        for c in self.cuerpos:
            c.ids -= quitados
        self._malla = None

    # ---- selecciones -----------------------------------------------------------
    def caras(self, cuerpo=None, interiores=False, **filtros):
        """Selecciona caras. Los filtros se combinan (todos se deben cumplir):

        x, y, z: la cara está en ese plano; acepta un número, o "min" o "max" para la más
            lejana de las caras perpendiculares a ese eje.
        normal: cara plana perpendicular a esa dirección, por ejemplo "z".
        radio: cara cilíndrica o esférica de ese radio.
        cerca: (punto, distancia), con el centro de la cara a esa distancia o menos.
        dentro: ((xmin, ymin, zmin), (xmax, ymax, zmax)), la cara cabe en esa caja.
        Las caras entre dos cuerpos unidos solo aparecen con `interiores=True`.
        """
        return self._seleccion(2, cuerpo, interiores, filtros)

    def aristas(self, cuerpo=None, **filtros):
        """Selecciona aristas con los filtros x, y, z, cerca, dentro, radio y

        direccion: arista recta paralela a esa dirección.
        """
        return self._seleccion(1, cuerpo, True, filtros)

    def puntos(self, cuerpo=None, **filtros):
        """Selecciona vértices de la geometría con los filtros x, y, z, cerca y dentro."""
        return self._seleccion(0, cuerpo, True, filtros)

    def _seleccion(self, dim, cuerpo, interiores, filtros):
        validos = {"x", "y", "z", "cerca", "dentro"} | {2: {"normal", "radio"}, 1: {"direccion", "radio"}, 0: set()}[dim]
        malos = set(filtros) - validos
        if malos:
            raise ErrorModelo(f"filtro desconocido: {', '.join(sorted(malos))}")
        for eje in "xyz":
            v = filtros.get(eje)
            if v is not None and v not in ("min", "max") and not isinstance(v, (int, float, np.number)):
                raise ErrorModelo(f'{eje} debe ser un número, "min" o "max"')
        cs = self._lista([cuerpo]) if cuerpo is not None else None
        nombre = {2: "caras", 1: "aristas", 0: "puntos"}[dim]
        texto = f"{nombre}({', '.join(f'{k}={v}' for k, v in filtros.items())})"
        return Seleccion(self, dim, lambda: self._filtrar(dim, cs, interiores, filtros), texto)

    def _filtrar(self, dim, cuerpos, interiores, filtros):
        cs = [c for c in (cuerpos or self.cuerpos) if c.ids]
        if not cs:
            return set()
        dt = self._dt(cs)
        ids = {t for d, t in gmsh.model.getBoundary(dt, combined=False, oriented=False) if d == 2}
        if not interiores:
            ids -= self._interiores(set().union(*(c.ids for c in self.cuerpos))).keys()
        for d in range(2, dim, -1):
            ids = {t for i in ids for _, t in gmsh.model.getBoundary([(d, i)], False, False)}
        cajas = np.array([gmsh.model.occ.getBoundingBox(*x) for x in dt])
        tol = 1e-5 * np.linalg.norm(cajas[:, 3:].max(0) - cajas[:, :3].min(0))
        cajas = {i: self._caja(dim, i) for i in ids}
        for k, eje in enumerate("xyz"):
            if isinstance(filtros.get(eje), str):
                # La caja de una cara curva puede quedar holgada, así que cuentan solo las planas.
                planas = [c[0][k] for c in cajas.values() if c[1][k] - c[0][k] <= tol]
                if not planas:
                    return set()
                filtros = {**filtros, eje: min(planas) if filtros[eje] == "min" else max(planas)}
        return {i for i in ids if self._cumple(dim, i, filtros, *cajas[i], tol)}

    @staticmethod
    def _caja(dim, i):
        if dim == 0:
            p = np.array(gmsh.model.getValue(0, i, []))
            return p, p
        c = np.array(gmsh.model.occ.getBoundingBox(dim, i))
        return c[:3], c[3:]

    @staticmethod
    def _cumple(dim, i, filtros, c1, c2, tol):
        o = gmsh.model.occ
        for k, eje in enumerate("xyz"):
            v = filtros.get(eje)
            if v is not None:
                if abs(c1[k] - v) > tol or abs(c2[k] - v) > tol:
                    return False
        if filtros.get("dentro") is not None:
            q1, q2 = map(_vector, filtros["dentro"])
            if (c1 < q1 - tol).any() or (c2 > q2 + tol).any():
                return False
        if filtros.get("cerca") is not None:
            punto, dist = filtros["cerca"]
            centro = c1 if dim == 0 else np.array(o.getCenterOfMass(dim, i))
            if np.linalg.norm(centro - _vector(punto)) > dist + tol:
                return False
        if filtros.get("normal") is not None:
            if gmsh.model.getType(2, i) != "Plane":
                return False
            n = np.array(gmsh.model.getNormal(i, ModeloSolido._medio(2, i)))
            if abs(n @ _unitario(filtros["normal"])) < 1 - 1e-6:
                return False
        if filtros.get("direccion") is not None:
            if gmsh.model.getType(1, i) != "Line":
                return False
            t = np.array(gmsh.model.getDerivative(1, i, ModeloSolido._medio(1, i)))
            if abs(t @ _unitario(filtros["direccion"])) < (1 - 1e-6) * np.linalg.norm(t):
                return False
        if filtros.get("radio") is not None:
            if gmsh.model.getType(dim, i) not in ("Cylinder", "Sphere", "Circle"):
                return False
            medio = ModeloSolido._medio(dim, i)
            if dim == 2:
                minima, maxima = gmsh.model.getPrincipalCurvatures(i, medio)[:2]
                curva = max(abs(minima[0]), abs(maxima[0]))
            else:
                curva = abs(gmsh.model.getCurvature(1, i, medio)[0])
            if abs(curva * filtros["radio"] - 1) > 1e-4:
                return False
        return True

    @staticmethod
    def _medio(dim, i):
        a, b = gmsh.model.getParametrizationBounds(dim, i)
        return [(x + y) / 2 for x, y in zip(a, b)]

    def _ids(self, sel, *dims):
        if not isinstance(sel, Seleccion) or sel.modelo is not self or sel.dim not in dims:
            nombres = " o ".join({2: "caras", 1: "aristas", 0: "puntos"}[d] for d in dims)
            raise ErrorModelo(f"se esperaba una selección de {nombres} de este modelo")
        ids = sel.ids
        if not ids:
            raise ErrorModelo(f"la selección {sel.texto} está vacía")
        return ids

    # ---- control de la malla ------------------------------------------------------
    def _limpiar_malla_opciones(self):
        self._general = {"tamano": None, "orden": 2, "curvatura": 12, "minimo": None}
        self._locales, self._divisiones, self._estructurados = [], [], []

    def mallado(self, tamano=None, orden=None, curvatura=None, minimo=None):
        """Ajustes generales de la malla.

        tamano: medida de los elementos (por defecto, 1/10 de la caja del modelo).
        orden: 2 (cuadráticos, recomendado) o 1 (lineales).
        curvatura: elementos por vuelta completa en caras curvas; 0 lo desactiva.
        minimo: medida mínima de los elementos.
        """
        if tamano is not None:
            self._general["tamano"] = _positivo("tamano", tamano)
        if orden is not None:
            if orden not in (1, 2):
                raise ErrorModelo("orden debe ser 1 o 2")
            self._general["orden"] = orden
        if curvatura is not None:
            if curvatura < 0:
                raise ErrorModelo("curvatura no puede ser negativa")
            self._general["curvatura"] = curvatura
        if minimo is not None:
            self._general["minimo"] = _positivo("minimo", minimo)
        self._malla = None

    def refinar(self, zona, tamano, alcance=None):
        """Usa elementos de `tamano` en una zona.

        zona: un cuerpo, una selección de caras, aristas o puntos, una caja
        ((x1, y1, z1), (x2, y2, z2)) o una esfera (centro, radio). Desde el borde de la
        zona, el tamaño crece hasta el general en la distancia `alcance` (por defecto,
        cinco elementos).
        """
        _positivo("tamano", tamano)
        if isinstance(zona, Cuerpo):
            self._lista([zona])
        elif isinstance(zona, Seleccion):
            self._ids(zona, 0, 1, 2)
        elif len(zona) == 2:
            _vector(zona[0]), _positivo("radio", zona[1]) if np.isscalar(zona[1]) else _vector(zona[1])
        else:
            raise ErrorModelo("la zona debe ser un cuerpo, una selección, una caja o una esfera")
        self._locales.append((zona, tamano, 5 * tamano if alcance is None else alcance))
        self._malla = None

    def dividir_aristas(self, aristas, n):
        """Pone exactamente `n` elementos en cada arista."""
        self._ids(aristas, 1)
        self._divisiones.append((aristas, self._cuenta(n)))
        self._malla = None

    def estructurar(self, cuerpo, nx, ny, nz, progresion=(1, 1, 1), hexaedros=True):
        """Malla ordenada en un cuerpo de seis caras, rectas o curvas.

        nx, ny y nz son los elementos en la dirección más cercana a cada eje. La
        `progresion` es la razón entre un elemento y el siguiente en cada dirección.
        Un cuerpo más complejo se puede `partir` en bloques de seis caras.
        """
        n = tuple(self._cuenta(v) for v in (nx, ny, nz))
        p = tuple(_positivo("progresion", v) for v in progresion)
        self._lista([cuerpo])
        self._estructurados.append((cuerpo, n, p, hexaedros))
        self._malla = None

    @staticmethod
    def _cuenta(n):
        if int(n) != n or n < 1:
            raise ErrorModelo("el número de divisiones debe ser un entero positivo")
        return int(n)

    def _aplicar_estructura(self, i, n, progresion, hexaedros, hechas):
        """Divide las aristas de un volumen de seis caras de cuatro lados."""
        m = gmsh.model
        caras = [t for _, t in m.getBoundary([(3, i)], False, False)]
        lados = [[abs(t) for _, t in m.getBoundary([(2, f)], False, True)] for f in caras]
        if len(caras) != 6 or any(len(set(x)) != 4 for x in lados):
            raise ErrorModelo("estructurar necesita un cuerpo de seis caras con cuatro lados cada una")
        # Las aristas opuestas en una cara llevan la misma división.
        grupo = {a: a for x in lados for a in x}

        def raiz(a):
            while grupo[a] != a:
                a = grupo[a]
            return a

        extremos = {a: [t for _, t in m.getBoundary([(1, a)], False, False)] for a in grupo}
        for x in lados:
            for a in x:
                b = next(b for b in x if b != a and not set(extremos[a]) & set(extremos[b]))
                grupo[raiz(a)] = raiz(b)
        familias = {}
        for a in grupo:
            familias.setdefault(raiz(a), []).append(a)
        if len(familias) != 3:
            raise ErrorModelo("no se reconocen tres direcciones en el cuerpo")
        cuerda = {}
        for a in grupo:
            p, q = (np.array(m.getValue(0, t, [])) for t in extremos[a])
            cuerda[a] = q - p
        # Asigna cada familia al eje que mejor coincide con sus aristas.
        fam = list(familias.values())
        peso = [np.mean([np.abs(cuerda[a]) / np.linalg.norm(cuerda[a]) for a in f], 0) for f in fam]
        orden = max(itertools.permutations(range(3)), key=lambda o: sum(peso[k][o[k]] for k in range(3)))
        for f, eje in zip(fam, orden):
            for a in f:
                r = progresion[eje] if cuerda[a][eje] >= 0 else 1 / progresion[eje]
                if a in hechas and (hechas[a][0] != n[eje] or not math.isclose(hechas[a][1], r)):
                    raise ErrorModelo("dos cuerpos unidos piden divisiones distintas en la misma arista")
                hechas[a] = (n[eje], r)
                m.mesh.setTransfiniteCurve(a, n[eje] + 1, "Progression", r)
        for f in caras:
            m.mesh.setTransfiniteSurface(f)
            if hexaedros:
                m.mesh.setRecombine(2, f)
        m.mesh.setTransfiniteVolume(i)

    def _campos(self, general):
        campo, usados = gmsh.model.mesh.field, []

        def nuevo(tipo, listas=None, **numeros):
            t = campo.add(tipo)
            for k, v in numeros.items():
                campo.setNumber(t, k, v)
            for k, v in (listas or {}).items():
                campo.setNumbers(t, k, sorted(v))
            return t

        def transicion(listas, tam, alcance):
            d = nuevo("Distance", listas, Sampling=100)
            usados.append(
                nuevo("Threshold", InField=d, SizeMin=tam, SizeMax=general, DistMin=0, DistMax=max(alcance, 1e-12))
            )

        for zona, tam, alcance in self._locales:
            if isinstance(zona, Cuerpo):
                if not zona.ids:
                    continue
                # Constant solo vale en las entidades indicadas; hay que incluir su frontera.
                caras = {t for _, t in gmsh.model.getBoundary(self._dt([zona]), False, False)}
                lados = {t for _, t in gmsh.model.getBoundary([(2, f) for f in caras], False, False)}
                usados.append(
                    nuevo(
                        "Constant",
                        {"VolumesList": zona.ids, "SurfacesList": caras, "CurvesList": lados},
                        VIn=tam, VOut=general,
                    )
                )  # fmt: skip
                transicion({"SurfacesList": caras}, tam, alcance)
            elif isinstance(zona, Seleccion):
                lista = {2: "SurfacesList", 1: "CurvesList", 0: "PointsList"}[zona.dim]
                transicion({lista: self._ids(zona, zona.dim)}, tam, alcance)
            elif np.isscalar(zona[1]):
                c = _vector(zona[0])
                usados.append(
                    nuevo(
                        "Ball", XCenter=c[0], YCenter=c[1], ZCenter=c[2], Radius=zona[1],
                        VIn=tam, VOut=general, Thickness=alcance,
                    )
                )  # fmt: skip
            else:
                p, q = _vector(zona[0]), _vector(zona[1])
                lim = {f"{e}{s}": f(p[k], q[k]) for k, e in enumerate("XYZ") for s, f in (("Min", min), ("Max", max))}
                usados.append(nuevo("Box", **lim, VIn=tam, VOut=general, Thickness=alcance))
        if usados:
            campo.setAsBackgroundMesh(nuevo("Min", {"FieldsList": usados}))

    def mallar(self):
        """Genera la malla con los ajustes actuales y la devuelve."""
        self._activar()
        vivos = set().union(*(c.ids for c in self.cuerpos), set())
        if not vivos:
            raise ErrorModelo("el modelo no tiene cuerpos")
        a, b = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in vivos]).reshape(-1, 2, 3).transpose(1, 0, 2)
        g = self._general
        general = g["tamano"] or float(np.linalg.norm(b.max(0) - a.min(0))) / 10
        gmsh.model.mesh.clear()
        gmsh.model.mesh.removeConstraints()
        for t in gmsh.model.mesh.field.list():
            gmsh.model.mesh.field.remove(t)
        opcion = gmsh.option.setNumber
        opcion("Mesh.MeshSizeMax", general)
        opcion("Mesh.MeshSizeMin", g["minimo"] or 0)
        opcion("Mesh.MeshSizeExtendFromBoundary", 0 if self._locales else 1)
        opcion("Mesh.MeshSizeFromPoints", 0)
        opcion("Mesh.MeshSizeFromCurvature", g["curvatura"])
        opcion("Mesh.SecondOrderIncomplete", 1)
        opcion("Mesh.HighOrderOptimize", 1 if g["orden"] == 2 else 0)
        self._campos(general)
        hechas = {}
        for cuerpo, n, p, hexa in self._estructurados:
            for i in cuerpo.ids:
                self._aplicar_estructura(i, n, p, hexa, hechas)
        for sel, n in self._divisiones:
            for i in self._ids(sel, 1):
                gmsh.model.mesh.setTransfiniteCurve(i, n + 1)
        try:
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(g["orden"])
        except Exception as e:
            raise ErrorModelo(f"no se pudo mallar: {e}. Prueba con otro tamaño de elemento") from None
        self._malla = self._leer_malla(vivos)
        return self._malla

    def _leer_malla(self, vivos):
        m = gmsh.model.mesh
        etiquetas, xyz, _ = m.getNodes()
        lugar = np.full(int(etiquetas.max()) + 1, -1)
        bloques = []

        def leer(dim, i):
            for tipo, _, nodos in zip(*m.getElements(dim, i)):
                if tipo not in TIPOS:
                    nombre = m.getElementProperties(tipo)[0]
                    raise ErrorModelo(
                        f"la malla tiene elementos no admitidos ({nombre}). Pasa al unir un cuerpo de "
                        "hexaedros con uno de tetraedros: estructura los dos o ninguno"
                    )
                yield TIPOS[tipo], nodos.astype(int).reshape(-1, len(FORMAS[TIPOS[tipo]].puntos))

        for i in sorted(vivos):
            nuevos = [Bloque(t, con, i) for t, con in leer(3, i)]
            if not nuevos:
                raise ErrorModelo("un cuerpo quedó sin malla. Prueba con otro tamaño de elemento")
            bloques += nuevos
        usados = np.unique(np.concatenate([b.con.ravel() for b in bloques]))
        lugar[usados] = np.arange(len(usados))
        orden = np.empty(int(etiquetas.max()) + 1, int)
        orden[etiquetas.astype(int)] = np.arange(len(etiquetas))
        for b in bloques:
            b.con = lugar[b.con]
        caras = {t: [(n, lugar[c]) for n, c in leer(2, t)] for _, t in gmsh.model.getEntities(2)}
        aristas = {
            t: lugar[np.unique(m.getNodes(1, t, True)[0]).astype(int)] for _, t in gmsh.model.getEntities(1)
        }
        vertices = {}
        for _, t in gmsh.model.getEntities(0):
            e = m.getNodes(0, t)[0]
            if len(e) and lugar[int(e[0])] >= 0:
                vertices[t] = int(lugar[int(e[0])])
        return Malla(xyz.reshape(-1, 3)[orden[usados]], bloques, caras, aristas, vertices)

    @property
    def malla(self):
        """La malla actual. La genera si hace falta."""
        return self._malla if self._malla is not None else self.mallar()

    def calidad(self):
        """Calidad de los elementos: 1 es la forma ideal y 0 o menos es un elemento inválido."""
        self.malla
        self._activar()
        etiquetas = np.concatenate([np.concatenate(gmsh.model.mesh.getElements(3)[1])])
        q = np.array(gmsh.model.mesh.getElementQualities(etiquetas, "minSICN"))
        return {"minima": float(q.min()), "media": float(q.mean()), "malos": int((q < 0.1).sum()), "elementos": len(q)}

    # ---- materiales, apoyos y cargas ------------------------------------------------
    def material(self, nombre, E, nu=0.3, densidad=0.0):
        _positivo("E", E)
        if not -1 < nu < 0.5:
            raise ErrorModelo("nu debe ser mayor que -1 y menor que 0.5")
        if not (math.isfinite(densidad) and densidad >= 0):
            raise ErrorModelo("la densidad no puede ser negativa")
        self.materiales[nombre] = solidos.MaterialSolido(float(E), float(nu), float(densidad))
        return nombre

    def asignar(self, material, *cuerpos):
        """Asigna un material a los cuerpos. Con un solo material definido no hace falta."""
        if material not in self.materiales:
            raise ErrorModelo(f"no existe el material {material!r}")
        self._asignados += [(c, material) for c in self._lista(cuerpos)]

    def _material_por_volumen(self, vivos):
        r = {}
        for c, nombre in self._asignados:  # la última asignación manda
            r.update(dict.fromkeys(c.ids, self.materiales[nombre]))
        faltan = vivos - r.keys()
        if faltan and len(self.materiales) != 1:
            raise ErrorModelo(
                "define un material" if not self.materiales else "hay cuerpos sin material; usa asignar(material, cuerpo)"
            )
        r.update(dict.fromkeys(faltan, next(iter(self.materiales.values()))))
        return r

    def apoyo(self, zona, tipo=None, **valores):
        """Restringe caras, aristas o puntos.

        tipo: "fijo", "normal" (sin fricción: solo impide moverse perpendicular a la
        cara; sirve como plano de simetría) o una lista como "ux uz". Los `valores`
        imponen un desplazamiento, por ejemplo uz=-0.001. Sin tipo, restringe solo los
        ejes con valor, o todos si no hay ninguno.
        """
        self._ids(zona, *((2,) if tipo == "normal" else (0, 1, 2)))
        if tipo is None:
            tipo = " ".join(valores) or "fijo"
        if tipo == "normal":
            if valores:
                raise ErrorModelo('un apoyo "normal" no lleva valores')
            nombres = ("normal",)
        else:
            nombres = GDL if tipo == "fijo" else tuple(dict.fromkeys((*tipo.replace(",", " ").split(), *valores)))
            for g in (*nombres, *valores):
                if g not in GDL:
                    raise ErrorModelo(f"grado de libertad desconocido: {g!r}")
            for g, v in valores.items():
                if not math.isfinite(v):
                    raise ErrorModelo(f"{g} debe ser un número finito")
        self._apoyos.append((zona, nombres, valores))

    def _carga(self, zona, dims, tipo, valor):
        self._ids(zona, *dims)
        self._cargas.append((zona, tipo, valor))

    def presion(self, caras, p):
        """Presión perpendicular a las caras; positiva empuja hacia adentro.

        `p` es un número o una función p(x, y, z), por ejemplo la de un líquido.
        """
        if not callable(p) and not math.isfinite(p):
            raise ErrorModelo("la presión debe ser un número finito")
        self._carga(caras, (2,), "presion", p)

    def traccion(self, caras, t):
        """Fuerza por unidad de área en ejes globales: tres números o una función t(x, y, z)."""
        self._carga(caras, (2,), "traccion", t if callable(t) else _vector(t))

    def fuerza(self, zona, f):
        """Fuerza total (fx, fy, fz), repartida por área en caras o por igual entre puntos."""
        self._carga(zona, (0, 2), "fuerza", _vector(f))

    def momento(self, caras, m):
        """Momento total (mx, my, mz) respecto al centroide de las caras, sin fuerza neta."""
        self._carga(caras, (2,), "momento", _vector(m))

    def gravedad(self, g):
        """Aceleración, por ejemplo (0, 0, -9.81). Necesita la densidad del material."""
        self._gravedad = _vector(g)

    # ---- solución ----------------------------------------------------------------------
    def _facetas(self, ids):
        return [f for i in sorted(ids) for f in self._malla.caras[i]]

    def _nodos(self, zona):
        m = self._malla
        ids = self._ids(zona, 0, 1, 2)
        if zona.dim == 2:
            return np.unique(np.concatenate([c.ravel() for _, c in self._facetas(ids)]))
        if zona.dim == 1:
            return np.unique(np.concatenate([m.aristas[i] for i in ids]))
        return np.array(sorted(m.vertices[i] for i in ids))

    def _restricciones(self):
        r = solidos.Restricciones(len(self._malla.nodos))
        for zona, nombres, valores in self._apoyos:
            if nombres == ("normal",):
                for i in sorted(self._ids(zona, 2)):
                    r.agregar(*self._normales(i))
                continue
            nodos = self._nodos(zona)
            for g in nombres:
                r.agregar(nodos, EJES[g[1]], valores.get(g, 0.0))
        return r

    def _normales(self, cara):
        """Normal exacta de la geometría en cada nodo de la malla de una cara."""
        nodos = np.unique(np.concatenate([c.ravel() for _, c in self._malla.caras[cara]]))
        x = self._malla.nodos[nodos]
        uv = gmsh.model.getParametrization(2, cara, x.ravel())
        return nodos, np.array(gmsh.model.getNormal(cara, uv)).reshape(-1, 3)

    def _fuerzas(self):
        m = self._malla
        f = np.zeros_like(m.nodos)
        for zona, tipo, v in self._cargas:
            if zona.dim == 0:
                nodos = self._nodos(zona)
                f[nodos] += v / len(nodos)
                continue
            caras = self._facetas(self._ids(zona, 2))
            if tipo == "presion":
                caras = solidos.orientar_hacia_afuera(m, caras)
                funcion = v if callable(v) else (lambda x, y, z, p=v: p)
                f += solidos.integrar_caras(
                    m, caras, lambda x, n: -np.broadcast_to(self._evaluar(funcion, x), len(x))[:, None] * n
                )[0]
            elif tipo == "traccion":
                funcion = v if callable(v) else (lambda x, y, z, t=v: t)
                f += solidos.integrar_caras(m, caras, lambda x, n: self._evaluar(funcion, x))[0]
            elif tipo == "fuerza":
                _, area, _ = solidos.integrar_caras(m, caras)
                f += solidos.integrar_caras(m, caras, lambda x, n, t=v / area: t)[0]
            else:
                f += self._par(caras, v)
        return f

    @staticmethod
    def _evaluar(funcion, x):
        """Evalúa punto por punto, para admitir funciones con if o math."""
        r = np.array([funcion(*map(float, p)) for p in x], float)
        if not np.isfinite(r).all():
            raise ErrorModelo("la función de carga dio un valor que no es un número finito")
        return r

    def _par(self, caras, M):
        """Tracción t = w x (x - c) cuyo momento total es M."""
        m = self._malla
        _, _, c = solidos.integrar_caras(m, caras)
        J = []
        for e in np.eye(3):
            f, _, _ = solidos.integrar_caras(m, caras, lambda x, n, e=e: np.cross(e, x - c))
            J.append(np.cross(m.nodos - c, f).sum(0))
        w = np.linalg.solve(np.array(J).T, M)
        return solidos.integrar_caras(m, caras, lambda x, n: np.cross(w, x - c))[0]

    def resolver(self, formulacion="mejorada", metodo="auto"):
        """Malla si hace falta, resuelve y devuelve los `ResultadosGeometria`.

        formulacion: para hexaedros lineales, "mejorada" (sin bloqueo por cortante),
        "bbar" (materiales casi incompresibles) o "completa".
        """
        self._activar()
        malla = self.malla
        if not self._apoyos:
            raise ErrorModelo("el modelo no tiene apoyos")
        materiales = self._material_por_volumen({b.cuerpo for b in malla.bloques})
        if self._gravedad.any() and not any(x.densidad for x in materiales.values()):
            raise ErrorModelo("la gravedad necesita un material con densidad")
        r = solidos.resolver(
            malla, materiales, self._restricciones(), self._fuerzas(), self._gravedad, formulacion, metodo
        )
        return ResultadosGeometria(self, r)


class ResultadosGeometria(solidos.ResultadosSolido):
    """Resultados que además se pueden pedir por cara, arista, punto o cuerpo."""

    def __init__(self, modelo, r):
        self.__dict__.update(r.__dict__)
        self._modelo = modelo

    def nodos(self, zona):
        """Índices de los nodos de una selección o un cuerpo."""
        if isinstance(zona, Cuerpo):
            return np.unique(np.concatenate([b.con.ravel() for b in self.malla.bloques if b.cuerpo in zona.ids]))
        if self._modelo._malla is not self.malla:
            raise ErrorModelo("el modelo cambió después de resolver; vuelve a llamar a resolver()")
        return self._modelo._nodos(zona)

    def reaccion(self, zona):
        """Fuerza total [fx fy fz] que los apoyos ejercen en la zona."""
        return self.reacciones[self.nodos(zona)].sum(0)

    def valores(self, zona, nombre):
        """(puntos, valores) de un resultado en los nodos de la zona."""
        n = self.nodos(zona)
        c = self.campo(nombre, zona.ids if isinstance(zona, Cuerpo) else None)
        return self.malla.nodos[n], c[n]

    def resumen(self):
        a = np.abs(self.u).max(0)
        vm, donde = self.maximo("vm")
        r = self.reacciones.sum(0)
        return "\n".join(
            [
                f"Malla: {self.malla.elementos} elementos, {len(self.malla.nodos)} nodos",
                "Desplazamiento máximo por eje: " + ", ".join(f"{g} {v:.5g}" for g, v in zip(GDL, a)),
                f"Desplazamiento máximo total: {self.maximo('u')[0]:.5g}",
                f"Von Mises máximo: {vm:.5g} en ({', '.join(f'{x:.4g}' for x in donde)})",
                "Reacción total: " + ", ".join(f"{e} {v:.5g}" for e, v in zip(("fx", "fy", "fz"), r)),
            ]
        )
