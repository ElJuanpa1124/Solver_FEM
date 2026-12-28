"""Geometría paramétrica, malla y análisis de sólidos 3D con Gmsh y OpenCASCADE."""

from __future__ import annotations

import copy
import itertools
import math
import time
from pathlib import Path

import gmsh
import numpy as np

from . import solidos, termico
from .errores import ErrorModelo
from .informe import informar
from .mallador import ALGORITMO_2D, ALGORITMO_3D, Ajustes, Mallador, avances, ensamblar
from .piezas import Piezas, Topologia
from .propiedades import MaterialSolido, Pelicula, Serie

EJES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
GDL = ("ux", "uy", "uz")
ANALISIS = ("termico", "estructural")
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
        self.materiales: dict[str, MaterialSolido] = {}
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
        self._olvidar_mallas()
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
        """Aplica la operación, conserva las caras pegadas y actualiza las referencias."""
        self._activar()
        entrada = objetos + herramientas
        pares = self._pares()
        try:
            _, mapa = op(objetos, herramientas, **opciones)
        except Exception as e:
            raise ErrorModelo(f"falló la operación geométrica: {e}") from None
        self._reemplazar({t: [x for d, x in m if d == 3] for (d3, t), m in zip(entrada, mapa) if d3 == 3})
        self._volver_a_pegar(pares)
        return mapa

    def _reemplazar(self, nuevos):
        """Cambia volúmenes por los que resultaron de ellos, en cuerpos y materiales."""
        gmsh.model.occ.synchronize()
        self._olvidar_mallas()
        for c in self.cuerpos:
            c.ids = set().union(*(nuevos.get(i, [i]) for i in c.ids), set())
        self._material_de = {i: m for v, m in self._material_de.items() for i in nuevos.get(v, [v])}
        self._descendientes = nuevos
        if set().union(*(c.ids for c in self.cuerpos), set()) != {t for _, t in gmsh.model.getEntities(3)}:
            raise ErrorModelo("Gmsh devolvió un resultado incompleto en la operación geométrica")

    def _pares(self):
        """Parejas de volúmenes que comparten alguna cara."""
        return {frozenset(p) for p in self._interiores(set().union(*(c.ids for c in self.cuerpos), set())).values()}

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
                raise ErrorModelo("dos cuerpos se traslapan; réstalos o ajusta sus medidas antes de unir sus caras")
            permitidos = {
                frozenset((i, j)) for a, b in map(tuple, permitidos) for i in cambio.get(a, [a]) for j in cambio.get(b, [b])
            }  # fmt: skip
        if self._pares() - permitidos:
            raise ErrorModelo(
                "la operación pegaría dos cuerpos que se tocan y estaban sueltos. Pégalos todos en una "
                "sola llamada a unir_caras, o haz la operación antes de unir caras"
            )

    def unir(self, *cuerpos):
        """Funde varios cuerpos en uno solo, sin frontera entre ellos y con el material del primero."""
        cs = self._lista(cuerpos)
        if len(cs) < 2:
            raise ErrorModelo("unir necesita al menos dos cuerpos")
        dt = [(3, i) for c in cs for i in sorted(c.ids)]
        dt = list(dict.fromkeys(dt))
        usados, primero = {i for _, i in dt}, set(cs[0].ids)
        # El resultado queda en el primer cuerpo y en los que lo contenían completo.
        contienen = [c for c in self.cuerpos if c.ids >= primero]
        self._activar()
        pares = self._pares()
        try:
            salida, _ = gmsh.model.occ.fuse(dt[:1], dt[1:])
        except Exception as e:
            raise ErrorModelo(f"falló la operación geométrica: {e}") from None
        for c in self.cuerpos:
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

    def restar(self, cuerpo, *herramientas, conservar=False):
        """Quita de `cuerpo` el volumen de las herramientas, que desaparecen salvo `conservar`."""
        (c,), hs = self._lista([cuerpo]), self._lista(herramientas)
        self._activar()
        # Se resta una copia: la herramienta conservada quedaría pegada al hueco sin pedirlo.
        dt = [self._copia(i) for _, i in self._dt(hs)] if conservar else self._dt(hs)
        self._booleana(gmsh.model.occ.cut, self._dt([c]), dt)
        if not c.ids:
            raise ErrorModelo("la resta no dejó nada del cuerpo")
        return c

    @staticmethod
    def _copia(i):
        return gmsh.model.occ.copy([(3, i)])[0]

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
        antes, volumen = len(c.ids), c.volumen
        if not unidos and any(p & c.ids for p in self._pares()):
            o.remove([(2, plano)], recursive=True)
            raise ErrorModelo("para partir con unidos=False, hazlo antes de unir sus caras con otro cuerpo")
        limpiar = self._cortar(c, plano)
        o.remove(limpiar, recursive=True)
        o.synchronize()
        if len(c.ids) == antes:
            raise ErrorModelo("el plano no corta al cuerpo")
        if not math.isclose(c.volumen, volumen, rel_tol=1e-6):
            raise ErrorModelo("el corte cambió el volumen del cuerpo")
        if not unidos:
            # De uno en uno: copiados juntos conservarían la cara común.
            sueltos = {i: [self._copia(i)[1]] for i in c.ids}
            o.remove(self._dt([c]), recursive=True)
            self._reemplazar(sueltos)
        orden = sorted(c.ids, key=lambda i: float(np.array(o.getCenterOfMass(3, i)) @ n))
        return [self._parte(c, i) for i in orden]

    def _cortar(self, c, plano):
        """Corta y devuelve los pedazos del plano que quedaron fuera del cuerpo."""
        self._booleana(gmsh.model.occ.fragment, self._dt([c]), [(2, plano)])
        usadas = {int(f) for _, i in gmsh.model.getEntities(3) for f in gmsh.model.getAdjacencies(3, i)[1]}
        return [(2, f) for _, f in gmsh.model.getEntities(2) if f not in usadas]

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
        self._activar()
        self._descendientes = {}
        self._volver_a_pegar(self._pares(), {i for _, i in dt})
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
        self._reemplazar({i: sorted(nuevos) for i in viejo})
        return c

    def _transformar(self, cuerpos, op):
        cs = self._lista(cuerpos)
        self._activar()
        ids = {i for _, i in self._dt(cs)}
        if any(len(p & ids) == 1 for p in self._pares()):
            raise ErrorModelo("el cuerpo está pegado a otro; muévelos juntos")
        op(self._dt(cs))
        gmsh.model.occ.synchronize()
        self._olvidar_mallas()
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
        original = self._dt([c])
        dt = gmsh.model.occ.copy(original)
        gmsh.model.occ.translate(dt, *v)
        nueva = self._registrar([t for _, t in dt], "copia")
        for (_, i), (_, j) in zip(original, dt):
            if i in self._material_de:
                self._material_de[j] = self._material_de[i]
        return nueva

    def eliminar(self, *cuerpos):
        cs = self._lista(cuerpos)
        self._activar()
        dt = self._dt(cs)
        gmsh.model.occ.remove(dt, recursive=True)
        gmsh.model.occ.synchronize()
        for _, i in dt:
            self._material_de.pop(i, None)
        self._reemplazar({i: [] for _, i in dt})

    # ---- selecciones -----------------------------------------------------------
    def caras(self, cuerpo=None, interiores=False, **filtros):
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
        for d in range(2, dim, -1):
            ids = {t for i in ids for _, t in gmsh.model.getBoundary([(d, i)], False, False)}
        cajas = np.array([gmsh.model.occ.getBoundingBox(*x) for x in dt])
        tol = 1e-6 * np.linalg.norm(cajas[:, 3:].max(0) - cajas[:, :3].min(0))
        puntos = {i: self._muestra(dim, i) for i in ids}
        for k, eje in enumerate("xyz"):
            if filtros.get(eje) is None:
                continue
            planas = {i: p[:, k].mean() for i, p in puntos.items() if np.ptp(p[:, k]) <= tol}
            v = filtros[eje]
            if isinstance(v, str) and planas:
                v = min(planas.values()) if v == "min" else max(planas.values())
            puntos = {i: puntos[i] for i, x in planas.items() if abs(x - v) <= tol}
        ids = set(puntos)
        if dim == 2 and not interiores:
            ids -= self._interiores(set().union(*(c.ids for c in self.cuerpos))).keys()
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
        return np.vstack([ModeloSolido._muestra(1, t) for _, t in lados])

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
        c1, c2 = ModeloSolido._caja(dim, i)
        if filtros.get("dentro") is not None:
            q1, q2 = map(_vector, filtros["dentro"])
            tol = 10 * tol + 3e-7  # OpenCASCADE agranda cada caja unos 1e-7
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
        self._locales, self._divisiones, self._metodos, self._formas_caras, self._capas = [], [], [], [], []

    def analisis(self, nombre):
        """Pasa al análisis "termico" o "estructural". Cada uno tiene su propia malla.

        Los ajustes de malla que siguen valen solo para ese análisis. Los que se dieron
        antes de la primera llamada son comunes a los dos. Se puede volver a uno anterior:
        conserva sus ajustes y su malla.
        """
        if nombre not in ANALISIS:
            raise ErrorModelo(f"analisis debe ser {' o '.join(repr(a) for a in ANALISIS)}")
        if nombre == self._analisis:
            return
        actual = self._ajustes_malla(), (self._malla, self._piezas, self._separados)
        if self._analisis is None:
            # Los dos parten de los ajustes comunes, y de la malla si ya estaba hecha.
            self._otros = {a: actual for a in ANALISIS}
        else:
            self._otros[self._analisis] = actual
        self._analisis = nombre
        ajustes, (self._malla, self._piezas, self._separados) = self._otros.pop(nombre)
        self._general, self._locales, self._divisiones, self._metodos, self._formas_caras, self._capas = (
            copy.copy(x) for x in ajustes
        )

    def _ajustes_malla(self):
        return self._general, self._locales, self._divisiones, self._metodos, self._formas_caras, self._capas

    def _mallas(self, parciales=False):
        """{análisis: malla} de las que están hechas; con `parciales`, también si les faltan sólidos."""
        hechas = {a: (m, p) for a, (_, (m, p, _)) in self._otros.items()}
        hechas[self._analisis] = self._malla, self._piezas
        r = {a: p.malla if parciales and m is None else m for a, (m, p) in hechas.items()}
        return {a: m for a, m in r.items() if m is not None}

    def _olvidar_mallas(self):
        """La geometría cambió: ninguna malla sirve."""
        nada = None, Piezas(), frozenset()
        self._malla, self._piezas, self._separados = nada
        self._otros = {a: (ajustes, nada) for a, (ajustes, _) in self._otros.items()}

    def mallado(self, tamano=None, orden=None, curvatura=None, minimo=None):
        """Ajustes generales de la malla.

        tamano: medida de los elementos (por defecto, 1/10 de la caja del modelo).
        orden: 2 (cuadráticos, recomendado) o 1 (lineales).
        curvatura: elementos por vuelta completa en caras curvas; 0 lo desactiva.
        minimo: medida mínima de los elementos (por defecto, 1/200 del tamaño general).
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

    def reiniciar_malla(self):
        """Borra las mallas y todos sus ajustes, y vuelve a los generales por defecto."""
        self._limpiar_malla_opciones()
        self._malla, self._piezas, self._separados = None, Piezas(), frozenset()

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

    def dividir_aristas(self, aristas, n, progresion=1, hacia="extremos"):
        """Pone exactamente `n` elementos en cada arista.

        progresion: razón entre un elemento y el siguiente; mayor que 1 los concentra.
        hacia: dónde se concentran: "extremos", "centro", o una selección de puntos, aristas o
        caras a la que se acercan.
        """
        self._ids(aristas, 1)
        if isinstance(hacia, str):
            if hacia not in ("extremos", "centro"):
                raise ErrorModelo('hacia debe ser "extremos", "centro" o una selección')
        else:
            self._ids(hacia, 0, 1, 2)
        self._divisiones.append((aristas, self._cuenta(n), _positivo("progresion", progresion), hacia))
        self._malla = None

    def estructurar(self, cuerpo, nx, ny, nz, progresion=(1, 1, 1), hexaedros=True, extremos=""):
        """Malla ordenada en un cuerpo de seis caras, rectas o curvas.

        nx, ny y nz son los elementos en la dirección más cercana a cada eje. La
        `progresion` es la razón entre un elemento y el siguiente en cada dirección. En las
        direcciones de `extremos`, por ejemplo "xz", el tamaño crece desde los dos lados.
        Con hexaedros=False cada hexaedro se parte en seis tetraedros. Un cuerpo más complejo se
        puede `partir` en bloques de seis caras. Llamarlo de nuevo reemplaza los ajustes del cuerpo.
        """
        n = tuple(self._cuenta(v) for v in (nx, ny, nz))
        p = tuple(_positivo("progresion", v) for v in progresion)
        if len(p) != 3 or not set(extremos) <= set("xyz"):
            raise ErrorModelo('progresion lleva tres números y extremos solo admite "x", "y" y "z"')
        opciones = {"n": n, "progresion": p, "extremos": [e in extremos for e in "xyz"], "hexaedros": bool(hexaedros)}
        self._metodo([cuerpo], "ordenada", opciones)

    def _metodo(self, cuerpos, metodo, opciones):
        """Cada cuerpo lleva un solo método: el último que se le dio."""
        for c in self._lista(cuerpos) if cuerpos else [None]:
            self._metodos = [m for m in self._metodos if c is not None and m[0] is not c]
            self._metodos.append((c, metodo, opciones))
        self._malla = None

    def malla_automatica(self, *cuerpos, barrido=True):
        """Malla cada cuerpo con hexaedros ordenados si su forma lo permite.

        Prueba primero la malla ordenada, después el barrido (si `barrido` lo permite) y deja con
        tetraedros los que no admiten ninguno. Las divisiones salen del tamaño de los elementos.
        Sin cuerpos vale para todos.
        """
        self._metodo(cuerpos, "automatica", {"barrido": bool(barrido)})

    def barrer(self, cuerpo, capas=None, desde=None, progresion=1, extremos=False, elementos="hexaedros"):
        """Malla una cara del cuerpo y la repite por capas hasta la cara opuesta.

        Sirve en placas con agujeros, perfiles, tubos y discos, y en tramos que giran alrededor de
        un eje. `desde` es la cara de origen; sin ella se elige sola. Sin `capas`, su número sale
        del tamaño de los elementos. Con elementos="prismas" la cara lleva triángulos.
        """
        if elementos not in ("hexaedros", "prismas"):
            raise ErrorModelo('elementos debe ser "hexaedros" o "prismas"')
        if desde is not None:
            self._ids(desde, 2)
        opciones = {
            "capas": None if capas is None else self._cuenta(capas), "desde": desde,
            "progresion": _positivo("progresion", progresion), "extremos": bool(extremos), "elementos": elementos,
        }  # fmt: skip
        self._metodo([cuerpo], "barrida", opciones)

    def tetraedros(self, *cuerpos, algoritmo="delaunay"):
        """Malla con tetraedros por el método "delaunay", "frontal" o "hxt". Sin cuerpos, en todos."""
        if algoritmo not in ALGORITMO_3D:
            raise ErrorModelo(f"algoritmo debe ser {', '.join(repr(a) for a in ALGORITMO_3D)}")
        self._metodo(cuerpos, "tetraedros", {"algoritmo": algoritmo})

    def dividir_en_hexaedros(self, *cuerpos):
        """Malla con tetraedros y parte cada uno en cuatro hexaedros. Sirve en cualquier forma.

        Los hexaedros quedan deformados: con el mismo número de nodos, los tetraedros cuadráticos
        suelen dar mejores esfuerzos. Sin cuerpos vale para todos.
        """
        self._metodo(cuerpos, "hexaedros", {})

    def forma_caras(self, caras, forma="cuadrilateros", algoritmo=None):
        """Malla unas caras con "triangulos" o "cuadrilateros".

        algoritmo: "delaunay", "frontal", "adaptado" o "cuadros"; sin él se elige solo. Un cuerpo de
        tetraedros se une a los cuadriláteros con pirámides.
        """
        self._ids(caras, 2)
        if forma not in ("triangulos", "cuadrilateros"):
            raise ErrorModelo('forma debe ser "triangulos" o "cuadrilateros"')
        if algoritmo is not None and algoritmo not in ALGORITMO_2D:
            raise ErrorModelo(f"algoritmo debe ser {', '.join(repr(a) for a in ALGORITMO_2D)}")
        self._formas_caras.append((caras, forma, algoritmo))
        self._malla = None

    def capas(self, caras, espesor, n=3, crecimiento=1.2, cuerpo=None):
        """Pone `n` capas delgadas de elementos junto a unas caras, hacia adentro del cuerpo.

        espesor: el de la primera capa, la que toca la superficie. crecimiento: razón entre una
        capa y la que sigue hacia adentro. cuerpo: en cuál van, si dos comparten la cara.
        """
        self._ids(caras, 2)
        if cuerpo is not None:
            self._lista([cuerpo])
        n = self._cuenta(n)
        espesores = _positivo("espesor", espesor) * _positivo("crecimiento", crecimiento) ** np.arange(n)
        self._capas.append((caras, cuerpo, espesores))
        self._malla = None

    @staticmethod
    def _cuenta(n):
        if int(n) != n or n < 1:
            raise ErrorModelo("el número de divisiones debe ser un entero positivo")
        return int(n)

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
            ((clave, ids),) = listas.items()
            dim = {"SurfacesList": 2, "CurvesList": 1, "PointsList": 0}[clave]
            largo = max((np.linalg.norm(np.subtract(*self._caja(dim, i))) for i in ids), default=0)
            muestras = math.ceil(math.pi * largo / min(tam, max(alcance, tam / 2)))
            d = nuevo("Distance", listas, Sampling=min(max(muestras, 20), 600 if dim == 2 else 20_000))
            usados.append(
                nuevo("Threshold", InField=d, SizeMin=tam, SizeMax=general, DistMin=0, DistMax=max(alcance, 1e-12))
            )

        for zona, tam, alcance in self._locales:
            if isinstance(zona, Cuerpo):
                self._vivo(zona)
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

    def mallar(self, *cuerpos):
        """Genera la malla con los ajustes actuales y la devuelve.

        Con uno o más cuerpos malla solo esos, sin tocar la malla de los demás. Donde comparten una
        cara con uno que ya tiene malla, usan sus mismos nodos. Sin cuerpos completa los que faltan:
        los que se mallaron por separado conservan su malla.
        """
        self._activar()
        inicio = time.perf_counter()
        vivos = set().union(*(c.ids for c in self.cuerpos), set())
        if not vivos:
            raise ErrorModelo("el modelo no tiene cuerpos")
        pedidos = set().union(*(c.ids for c in self._lista(cuerpos)))
        ajustes = self._ajustes_del_mallador(vivos)
        mallador = Mallador(ajustes)
        hechos = self._piezas.volumenes if pedidos else self._separados
        previas = self._piezas.recortar(hechos & vivos - pedidos, mallador.topo)
        faltan = (pedidos or vivos) - previas.volumenes
        de = {"termico": " térmica", "estructural": " estructural"}.get(self._analisis, "")
        listas = [(len(self._locales), "zonas refinadas"), (len(self._divisiones), "divisiones de aristas"),
                  (len(self._metodos), "cuerpos con método propio"), (len(self._capas), "capas delgadas")]  # fmt: skip
        solo = f" de {', '.join(c.nombre for c in self._lista(cuerpos))}" if pedidos else ""
        informar(
            f"Malla{de}{solo}: elementos de hasta {ajustes.general:.4g}, orden {ajustes.orden}"
            + "".join(f", {n} {nombre}" for n, nombre in listas if n)
        )
        if not pedidos and previas.volumenes:
            informar(f"Se conserva la malla de {len(previas.volumenes)} sólidos mallados por separado")
        piezas = mallador.generar(faltan, previas) if faltan else previas
        malla = ensamblar(piezas, mallador.topo, ajustes.orden)
        piezas.malla = malla
        self._piezas = piezas
        # Completa y al día: si un ajuste cambió, los que no se pidieron aparte se hacen otra vez.
        vigente = self._malla is not None or not pedidos
        self._separados = (self._separados | pedidos) & vivos
        self._malla = malla if piezas.volumenes == vivos and (vigente or self._separados == vivos) else None
        q = malla.calidad
        informar(
            f"Malla{de} lista: {q['elementos']} elementos, {len(malla.nodos)} nodos, calidad mínima "
            f"{q['minima']:.2f} y media {q['media']:.2f} ({time.perf_counter() - inicio:.1f} s)"
        )
        if self._malla is None:
            informar(f"Faltan {len(vivos - self._separados)} sólidos por mallar; se completan antes de resolver")
        return malla

    def quitar_malla(self, *cuerpos):
        """Quita la malla de unos cuerpos sin tocar la de los demás. Se hace otra vez al mallar o resolver."""
        pedidos = set().union(*(c.ids for c in self._lista(cuerpos)))
        if not pedidos:
            raise ErrorModelo("indica qué cuerpos; para borrar todas las mallas usa reiniciar_malla()")
        if not pedidos & self._piezas.volumenes:
            return
        self._activar()
        topo = Topologia()
        self._piezas = self._piezas.recortar(self._piezas.volumenes - pedidos, topo)
        self._separados -= pedidos
        self._malla = None
        if self._piezas.volumenes:
            self._piezas.malla = ensamblar(self._piezas, topo, self._general["orden"])

    def _ajustes_del_mallador(self, vivos):
        """Traduce los ajustes a los números de volumen, cara y arista de Gmsh."""
        a, b = np.array([gmsh.model.occ.getBoundingBox(3, i) for i in vivos]).reshape(-1, 2, 3).transpose(1, 0, 2)
        g = self._general
        general = g["tamano"] or float(np.linalg.norm(b.max(0) - a.min(0))) / 10
        r = Ajustes(general, g["minimo"] or general / 200, g["curvatura"], g["orden"], con_campos=bool(self._locales))
        r.campos = lambda: self._campos(general)
        for cuerpo, metodo, opciones in self._metodos:
            o = dict(opciones)
            if o.get("desde") is not None:
                o["desde"] = self._ids(o["desde"], 2)
            for i in vivos if cuerpo is None else self._vivo(cuerpo).ids:
                r.metodos[i] = metodo, o
        topo = Topologia() if self._divisiones else None
        for sel, n, progresion, hacia in self._divisiones:
            for i in self._ids(sel, 1):
                r.divisiones[i] = self._division(topo, i, n, progresion, hacia)
        for sel, forma, algoritmo in self._formas_caras:
            r.caras.update({i: (forma, algoritmo) for i in self._ids(sel, 2)})
        for sel, cuerpo, espesores in self._capas:
            caras = self._ids(sel, 2)
            suyos = vivos if cuerpo is None else self._vivo(cuerpo).ids
            volumenes = set()
            for f in caras:
                v = {i for i in gmsh.model.getAdjacencies(2, f)[0].tolist() if i in suyos}
                if len(v) != 1:
                    raise ErrorModelo(
                        "una cara de las capas la comparten dos cuerpos; indica en cuál van con `cuerpo`" if v
                        else "una cara de las capas no es del cuerpo indicado"
                    )  # fmt: skip
                volumenes |= v
            r.capas.append((set(caras), volumenes, espesores))
        return r

    def _division(self, topo, arista, n, progresion, hacia):
        """Avance de los nodos de una arista, con los elementos más pequeños hacia donde se pidió."""
        if progresion == 1 or hacia in ("extremos", "centro"):
            return avances(n, progresion, hacia if isinstance(hacia, str) else "extremos")
        (a,), (b,) = gmsh.model.getParametrizationBounds(1, arista)
        puntas = np.array(gmsh.model.getValue(1, arista, [a, b])).reshape(-1, 3)
        zona = self._ids(hacia, 0, 1, 2)
        t, s, _ = topo.largo(arista)
        medio = gmsh.model.getValue(1, arista, [np.interp(0.5, s, t)])
        lejos = []
        for x in puntas:
            if hacia.dim == 0:
                d = [np.linalg.norm(x - gmsh.model.getValue(0, i, [])) for i in zona]
            else:
                d = [gmsh.model.occ.getDistance(0, p, hacia.dim, i)[0] for i in zona for p in [self._punta(arista, x)]]
            lejos.append(min(d))
        if hacia.dim == 0:
            al_medio = min(np.linalg.norm(medio - gmsh.model.getValue(0, i, [])) for i in zona)
        else:
            occ = gmsh.model.occ
            punto = occ.addPoint(*medio)
            al_medio = min(occ.getDistance(0, punto, hacia.dim, i)[0] for i in zona)
            occ.remove([(0, punto)])
        if al_medio < min(lejos) * (1 - 1e-6):
            return avances(n, progresion, "centro")
        if math.isclose(*lejos, rel_tol=1e-6, abs_tol=1e-12):
            return avances(n, progresion, "extremos")
        return avances(n, progresion, "inicio" if lejos[0] < lejos[1] else "fin")

    @staticmethod
    def _punta(arista, x):
        extremos = [abs(t) for _, t in gmsh.model.getBoundary([(1, arista)], False, False)]
        return min(extremos, key=lambda p: np.linalg.norm(x - gmsh.model.getValue(0, p, [])))

    @staticmethod
    def _vivo(cuerpo):
        if not cuerpo.ids:
            raise ErrorModelo(
                f"{cuerpo.nombre} ya no existe y tenía ajustes de malla o calor generado; usa reiniciar_malla() o "
                "quitar_cargas_termicas() y defínelos otra vez"
            )
        return cuerpo

    @property
    def malla(self):
        """La malla actual. La genera si hace falta."""
        return self._malla if self._malla is not None else self.mallar()

    def calidad(self):
        """Calidad de los elementos: 1 es la forma ideal y 0 o menos es un elemento inválido."""
        return dict(self.malla.calidad)

    # ---- materiales, apoyos y cargas ------------------------------------------------
    def material(
        self, nombre, E=None, nu=0.3, densidad=None, conductividad=None, calor_especifico=None,
        dilatacion=None, T_dilatacion=None,
    ):  # fmt: skip
        """Define un material. Cada propiedad es un número o una tabla [(temperatura, valor), ...].

        Entre los puntos de una tabla se interpola, y fuera de ellos se usa el valor del
        extremo. La dilatación es el coeficiente secante medido desde `T_dilatacion`; sin
        ella, desde la temperatura sin esfuerzos de `aplicar_temperatura`.
        """
        self.materiales[nombre] = MaterialSolido(
            E, nu, densidad, conductividad, calor_especifico, dilatacion, T_dilatacion
        )
        return nombre

    def asignar(self, material, *cuerpos):
        """Asigna un material a los cuerpos. Con un solo material definido no hace falta.

        Los pedazos y las copias que salgan después lo conservan.
        """
        if material not in self.materiales:
            raise ErrorModelo(f"no existe el material {material!r}")
        for c in self._lista(cuerpos):
            self._material_de.update(dict.fromkeys(c.ids, material))

    def _material_por_volumen(self, vivos):
        r = {i: self.materiales[nombre] for i, nombre in self._material_de.items()}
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

    # ---- cargas térmicas ----------------------------------------------------------------
    def temperatura(self, zona, T):
        """Fija la temperatura de caras, aristas o puntos.

        En las cargas térmicas, cada valor es un número, una tabla [(tiempo, valor), ...]
        o una función del tiempo (no de la temperatura). Una cara sin carga térmica está
        aislada. En una arista que comparten dos caras con temperaturas distintas vale la
        última que se definió.
        """
        self._ids(zona, 0, 1, 2)
        self._termicas.append(("temperatura", zona, Serie("la temperatura", T)))

    def conveccion(self, caras, h, T_ambiente, segun="tiempo"):
        """Convección con coeficiente `h` y un fluido a `T_ambiente`.

        `h` es un número, una tabla o una función. `segun` dice de qué depende: "tiempo", o la
        temperatura de la "superficie", la de la "pelicula" (media entre superficie y fluido) o la
        "diferencia" entre ambas, como en la convección natural.
        """
        self._ids(caras, 2)
        h = Serie("h", h, minimo=0.0) if segun == "tiempo" else Pelicula(h, segun)
        self._termicas.append(("conveccion", caras, h, Serie("la temperatura ambiente", T_ambiente)))

    def flujo_calor(self, caras, q):
        """Calor por unidad de área; positivo entra al sólido."""
        self._ids(caras, 2)
        self._termicas.append(("flujo", caras, Serie("el flujo", q)))

    def calor(self, caras, Q):
        """Calor total por unidad de tiempo repartido en las caras; positivo entra."""
        self._ids(caras, 2)
        self._termicas.append(("calor", caras, Serie("el calor", Q)))

    def generacion(self, cuerpo, q):
        """Calor generado por unidad de volumen dentro de un cuerpo."""
        (c,) = self._lista([cuerpo])
        self._termicas.append(("generacion", c, Serie("la generación", q)))

    def quitar_cargas_termicas(self):
        """Borra las cargas térmicas y la temperatura aplicada, para definir otro caso."""
        self._termicas, self._temperatura = [], None

    def _problema_termico(self):
        self._activar()
        malla = self.malla
        pr = termico.Problema(malla, self._material_por_volumen({b.cuerpo for b in malla.bloques}))
        usadas = set()
        for tipo, zona, *v in self._termicas:
            if tipo in ("temperatura", "conveccion"):
                nuevas = {(tipo, zona.dim, i) for i in self._ids(zona, 0, 1, 2)}
                if nuevas & usadas:
                    nombre = "una temperatura fija" if tipo == "temperatura" else "convección"
                    raise ErrorModelo(
                        f"una misma zona tiene {nombre} definida dos veces; usa quitar_cargas_termicas() antes de "
                        "definir otro caso"
                    )
                usadas |= nuevas
            if tipo == "temperatura":
                pr.fijas.append((self._nodos(zona), *v))
            elif tipo == "generacion":
                pr.flujos.append((termico.generacion(malla, dict.fromkeys(self._vivo(zona).ids, 1.0)), *v))
            elif tipo == "conveccion" and isinstance(v[0], Pelicula):
                pr.peliculas.append(termico._Superficie(malla, self._facetas(self._ids(zona, 2)), *v))
            else:
                M, f, area = termico.superficie(malla, self._facetas(self._ids(zona, 2)))
                if tipo == "conveccion":
                    pr.convecciones.append((M, f, *v))
                else:
                    pr.flujos.append((f if tipo == "flujo" else f / area, *v))
        return pr

    def resolver_termico(self):
        """Temperaturas en régimen permanente."""
        return self._con_modelo(termico.permanente(self._problema_termico()))

    def _con_modelo(self, r):
        r.modelo = self
        return r

    def resolver_transitorio(self, duracion, pasos, inicial=20.0, metodo="euler", guardar=1):
        """Temperaturas a lo largo del tiempo, en `pasos` iguales.

        inicial: temperatura de partida, un número o un resultado térmico anterior.
        metodo: "euler" o "crank-nicolson" (más preciso, pero oscila si la temperatura
        cambia de golpe). Tras un cambio brusco, un paso muy corto para el tamaño de los
        elementos da temperaturas fuera del rango posible; el resultado lo avisa.
        guardar: conserva uno de cada tantos pasos.
        """
        _positivo("duracion", duracion)
        pasos, guardar = self._cuenta(pasos), self._cuenta(guardar)
        pr = self._problema_termico()
        if isinstance(inicial, termico.ResultadosTermicos):
            T0 = self._llevar(inicial, inicial.temperatura())
        elif isinstance(inicial, (int, float, np.number)) and not isinstance(inicial, bool) and math.isfinite(inicial):
            T0 = np.full(len(pr.malla.nodos), float(inicial))
        else:
            raise ErrorModelo("inicial debe ser un número o un resultado térmico")
        return self._con_modelo(termico.transitorio(pr, T0, duracion, pasos, metodo, guardar))

    def _llevar(self, r, T):
        """Interpola un resultado térmico a la malla de este modelo."""
        m = self._malla
        return T.copy() if r.malla is m else termico.llevar(r.malla, T, m)

    def aplicar_temperatura(self, fuente, sin_esfuerzos=20.0, tiempo=None):
        """Usa temperaturas en el análisis estructural: dilatación y propiedades.

        fuente: un resultado térmico, de este modelo o de otro con la misma geometría y
        cualquier malla (se toma por posición: si mueves el cuerpo, calcúlalo de nuevo);
        un número; o una función T(x, y, z). `sin_esfuerzos` es la
        temperatura a la que el sólido no está dilatado. `tiempo` elige el instante de un
        resultado transitorio; sin él se usa el último. Reemplaza la temperatura anterior.
        """
        if not math.isfinite(sin_esfuerzos):
            raise ErrorModelo("sin_esfuerzos debe ser un número finito")
        es_resultado = isinstance(fuente, termico.ResultadosTermicos)
        if es_resultado:
            fuente = (fuente, fuente.temperatura(tiempo))
        elif tiempo is not None:
            raise ErrorModelo("tiempo solo se usa con un resultado térmico")
        elif not callable(fuente) and not (np.isscalar(fuente) and math.isfinite(fuente)):
            raise ErrorModelo("la temperatura debe ser un resultado térmico, un número o una función")
        self._temperatura = (fuente, float(sin_esfuerzos))

    def _temperaturas(self):
        """(temperatura de cada nodo o None, temperatura sin esfuerzos)."""
        if self._temperatura is None:
            return None, 0.0
        fuente, T0 = self._temperatura
        x = self._malla.nodos
        if isinstance(fuente, tuple):
            r, origen = fuente
            T = self._llevar(r, origen)
            T[np.abs(T) < 1e-12 * np.abs(origen).max()] = 0.0  # redondeo de la interpolación
            informar(
                f"Temperaturas llevadas de la malla térmica ({len(origen)} nodos, de {origen.min():.5g} a "
                f"{origen.max():.5g}) a la estructural ({len(T)} nodos, de {T.min():.5g} a {T.max():.5g})"
            )
            return T, T0
        if callable(fuente):
            return np.broadcast_to(self._evaluar(fuente, x), len(x)).copy(), T0
        return np.full(len(x), float(fuente)), T0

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
        if self._gravedad.any() and any(x.densidad is None for x in materiales.values()):
            raise ErrorModelo("la gravedad necesita la densidad de todos los materiales")
        r = solidos.resolver(
            malla, materiales, self._restricciones(), self._fuerzas(), self._gravedad, formulacion, metodo,
            *self._temperaturas(),
        )  # fmt: skip
        return ResultadosGeometria(self, r)


class ResultadosGeometria(solidos.ResultadosSolido):
    """Resultados que además se pueden pedir por cara, arista, punto o cuerpo."""

    def __init__(self, modelo, r):
        self.__dict__.update(r.__dict__)
        self._modelo = modelo

    def nodos(self, zona):
        """Índices de los nodos de una selección o un cuerpo."""
        if self._modelo._malla is not self.malla:
            raise ErrorModelo("el modelo cambió después de resolver; vuelve a llamar a resolver()")
        if isinstance(zona, Cuerpo):
            return np.unique(np.concatenate([b.con.ravel() for b in self.malla.bloques if b.cuerpo in zona.ids]))
        return self._modelo._nodos(zona)

    def reaccion(self, zona):
        """Fuerza total [fx fy fz] que los apoyos ejercen en la zona.

        Dos zonas que comparten una arista cuentan las dos los nodos de esa arista. Para
        sumarlas sin repetir, pide la reacción de `zona1 + zona2`.
        """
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
