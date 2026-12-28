"""Mallado por etapas: cada sólido con su método, y todos con los mismos nodos en sus caras comunes.

El orden importa, porque lo que ya tiene malla manda sobre lo que sigue: primero los cuerpos de
hexaedros por división, luego los ordenados, después los barridos y al final los tetraedros, que
se adaptan a cualquier cosa. Gmsh hace las aristas, las caras y los tetraedros.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import gmsh
import numpy as np

from . import barrido
from .capas import curvar, poner_capas
from .errores import ErrorModelo
from .formas import FORMAS
from .informe import informar
from .malla import Bloque, Malla
from .piramides import abrir, partir_cuadros
from .piezas import (
    NoSePuede, Piezas, Topologia, comprobar, gmsh_sin_errores, orientar_volumen, proyectar,
)  # fmt: skip

# Número de tipo de Gmsh -> elemento propio
TIPOS = {
    2: "tri3", 9: "tri6", 3: "cua4", 16: "cua8", 4: "tet4", 11: "tet10",
    5: "hex8", 17: "hex20", 6: "pri6", 18: "pri15", 7: "pir5", 19: "pir13",
}  # fmt: skip
ALGORITMO_3D = {"delaunay": 1, "frontal": 4, "hxt": 10}
ALGORITMO_2D = {"delaunay": 5, "frontal": 6, "adaptado": 1, "cuadros": 8}


@dataclass
class Ajustes:
    """Lo que pide el modelo, ya traducido a números de aristas, caras y volúmenes."""

    general: float
    minimo: float
    curvatura: float
    orden: int
    metodos: dict = field(default_factory=dict)  # {volumen: (método, opciones)}
    divisiones: dict = field(default_factory=dict)  # {arista: avance de 0 a 1 de sus nodos}
    caras: dict = field(default_factory=dict)  # {cara: (forma, algoritmo)}
    capas: list = field(default_factory=list)  # [(caras, volúmenes, espesores)]
    campos: object = None  # función que define los tamaños locales
    con_campos: bool = False


def avances(n, progresion=1.0, hacia="inicio"):
    """Avance de 0 a 1 de los nodos de una arista dividida en `n`.

    `progresion` es la razón entre un elemento y el que sigue al alejarse de donde se concentran:
    "inicio", "fin", "extremos" o "centro".
    """
    k = np.arange(n)
    if hacia == "fin":
        k = k[::-1]
    elif hacia in ("extremos", "centro"):
        k = np.minimum(k, k[::-1])
        k = k if hacia == "extremos" else -k
    s = np.cumsum(float(progresion) ** (k - k.max()) if progresion > 1 else float(progresion) ** (k - k.min()))
    return np.concatenate([[0], s / s[-1]])


def _al_reves(ley, signo):
    return ley if signo > 0 else 1 - ley[::-1]


def reticula(fila, cuadros):
    """Ordena los cuadriláteros de una cara en filas, a partir de los nodos de un borde.

    Devuelve los nodos (filas, columnas), o None si la cara no es una cuadrícula completa.
    """
    vecinos = {}
    for k, q in enumerate(cuadros.tolist()):
        for i in range(4):
            vecinos.setdefault(frozenset((q[i - 1], q[i])), []).append((k, q[i - 1], q[i], q[i - 2], q[(i + 1) % 4]))
    filas, usados = [list(fila)], set()
    while len(usados) < len(cuadros):
        actual, sigue = filas[-1], []
        for a, b in zip(actual, actual[1:]):
            libres = [q for q in vecinos.get(frozenset((a, b)), ()) if q[0] not in usados]
            if len(libres) != 1:
                return None
            k, i, _, de_i, de_j = libres[0]
            usados.add(k)
            c, d = (de_i, de_j) if i == a else (de_j, de_i)
            if sigue and sigue[-1] != c:
                return None
            sigue += [d] if sigue else [c, d]
        filas.append(sigue)
    return np.array(filas)


class Mallador:
    def __init__(self, ajustes):
        self.ajustes = ajustes
        self.topo = Topologia()

    # ---- pasos generales --------------------------------------------------------
    def generar(self, volumenes, previas=None):
        """Malla lineal de `volumenes`, que se suma a las piezas que ya había."""
        a = self.ajustes
        plan = {}
        for v in volumenes:
            metodo, opciones = a.metodos.get(v, ("tetraedros", {}))
            if metodo == "automatica":
                plan[v] = ["ordenada", *(["barrida"] if opciones["barrido"] else []), "tetraedros"]
            else:
                plan[v] = [metodo]
        automaticos = {v for v in plan if len(plan[v]) > 1}
        self.descartados, self.motivos = {}, {}  # direcciones de barrido que no sirvieron, y por qué
        opcion = gmsh.option.setNumber
        opcion("Mesh.MeshSizeMax", a.general)
        opcion("Mesh.MeshSizeMin", a.minimo)
        opcion("Mesh.MeshSizeExtendFromBoundary", 0 if a.con_campos else 1)
        opcion("Mesh.MeshSizeFromPoints", 0)
        opcion("Mesh.MeshSizeFromCurvature", a.curvatura)
        opcion("Mesh.SecondOrderIncomplete", 1)
        opcion("Mesh.MeshOnlyVisible", 1)
        opcion("Mesh.MeshOnlyEmpty", 1)
        opcion("Mesh.Renumber", 0)  # sin esto cambia las etiquetas de los nodos que recibe
        # Con excepciones, un error deja a Gmsh bloqueado para siempre; se leen del registro.
        opcion("General.AbortOnError", 0)
        try:
            while True:
                gmsh.model.mesh.clear()
                gmsh.model.mesh.removeConstraints()
                for t in gmsh.model.mesh.field.list():
                    gmsh.model.mesh.field.remove(t)
                if a.campos:
                    a.campos()
                self.p = (previas or Piezas()).copiar()
                self.previas = set(self.p.elementos)  # lo que ya tenía malla
                self.firmes = set(self.previas)  # lo que ya no puede cambiar
                self._elegidos = {}
                try:
                    self._intento({v: x[0] for v, x in plan.items()}, automaticos)
                    break
                except NoSePuede as e:
                    if e.volumen in self._elegidos:
                        # Un barrido puede ir en otra dirección.
                        self.descartados.setdefault(e.volumen, []).append(self._elegidos[e.volumen])
                        self.motivos[e.volumen] = e.motivo
                        continue
                    if e.volumen not in automaticos or len(plan[e.volumen]) == 1:
                        raise ErrorModelo(e.motivo) from None
                    plan[e.volumen].pop(0)
        finally:
            opcion("Mesh.MeshSizeFactor", 1)
            opcion("Mesh.MeshOnlyVisible", 0)
            opcion("Mesh.MeshOnlyEmpty", 0)
            opcion("Mesh.Algorithm3D", 1)
            opcion("General.AbortOnError", 2)
            gmsh.model.setVisibility(gmsh.model.getEntities(), 1)
        self.metodos = {v: x[0] for v, x in plan.items()}
        if automaticos:
            cuenta = [sum(self.metodos[v] == m for v in automaticos) for m in ("ordenada", "barrida", "tetraedros")]
            informar(
                f"Malla automática: {cuenta[0]} sólidos con malla ordenada, {cuenta[1]} por barrido y "
                f"{cuenta[2]} con tetraedros"
            )
        return self.p

    def _intento(self, plan, automaticos):
        p, topo = self.p, self.topo
        for d, i in topo.entidades(plan, (0,)):
            if (d, i) not in p.nodos:
                p.agregar_nodos((d, i), topo.puntos[i], np.empty(0))
        por_metodo = {m: sorted(v for v in plan if plan[v] == m) for m in set(plan.values())}
        divididos = por_metodo.get("hexaedros", [])
        ordenados = {v: self._ordenado(v) for v in por_metodo.get("ordenada", [])}
        barridos = [self._barrido(v) for v in por_metodo.get("barrida", [])]

        pendientes = [i for _, i in topo.entidades(plan, (1,)) if (1, i) not in p.elementos]
        self._correr(1, pendientes)
        # Un vecino ordenado que sigue sin malla ya manda en lo que comparte; si no, luego no cabría.
        vecinos = {w for v in plan for f in topo.caras[v] for w in topo.volumenes[f]} - set(plan) - p.volumenes
        vecinos = {
            v: self._ordenado(v) for v in sorted(vecinos)
            if self.ajustes.metodos.get(v, "-")[0] == "ordenada" and self._opciones(v)["hexaedros"]
        }  # fmt: skip
        self._repartir(ordenados, vecinos, barridos, set(topo.entidades(divididos, (1,))), automaticos)
        if divididos:
            self._dividir(divididos)
        del_plan = {f for v in plan for f in topo.caras[v]}
        caras = {f for v in (*ordenados, *vecinos) for f in topo.caras[v] if (2, f) not in self.firmes and f in del_plan}
        if any(self.ajustes.caras.get(f, ("cuadrilateros",))[0] == "triangulos" for f in caras):
            informar("Aviso: forma_caras no cambia las caras de un cuerpo de hexaedros ordenados")
        for f in caras:
            gmsh.model.mesh.setTransfiniteSurface(f)
            gmsh.model.mesh.setRecombine(2, f)
        self._correr(2, caras)
        for v in ordenados:
            self._llenar(v, ordenados[v])
        self._en_tetraedros([v for v in ordenados if not self._opciones(v).get("hexaedros", True)])
        self.firmes.update([*topo.entidades(ordenados), *((2, f) for f in caras)])
        for b in barridos:
            b = self._mejor(b)
            barrido.barrer(p, b, topo, self.firmes, lambda f, v=b.volumen: self._caras(f, v), self.ajustes.general)
        # Los cuerpos con capas van antes que sus vecinos de tetraedros, que se adaptan a lo que encuentren.
        libres = por_metodo.get("tetraedros", [])
        con_capas = {v for _, volumenes, _ in self.ajustes.capas for v in volumenes if v in plan}
        self._tetraedros([v for v in libres if v in con_capas])
        for caras, volumenes, espesores in self.ajustes.capas:
            if suyos := volumenes & set(plan):
                suyas = {f for f in caras if set(topo.volumenes[f]) & suyos}
                poner_capas(p, topo, suyas, suyos, espesores)
        self._tetraedros([v for v in libres if v not in con_capas])

    def _opciones(self, v):
        return self.ajustes.metodos.get(v, ("tetraedros", {}))[1]

    def _correr(self, dim, ids, factor=1.0, algoritmo=1):
        """Pide a Gmsh la malla de unas entidades de la misma dimensión."""
        ids = sorted(ids)
        if not ids:
            return
        m, topo = gmsh.model.mesh, self.topo
        m.clear()
        if dim == 1:
            borde = []
        elif dim == 2:
            aristas = {e for f in ids for e in topo.lados[f]}
            borde = [*((0, q) for q in {q for e in aristas for q in topo.extremos[e]}), *((1, e) for e in aristas)]
        else:
            borde = topo.entidades(ids, (0, 1, 2))
        dados, cuadros = self.p, {}
        if dim == 3 and any("cua4" in self.p.elementos.get(k, ()) for k in borde):
            # Los cuadriláteros van partidos en triángulos, y luego se les pone una pirámide.
            dados, x = self.p.copiar(), self.p.posiciones()
            for k in borde:
                e = self.p.elementos.get(k, {})
                if "cua4" in e:
                    triangulos, cuadros[k[1]] = partir_cuadros(e["cua4"], x)
                    dados.elementos[k] = {"tri3": np.vstack([triangulos, e.get("tri3", triangulos[:0])])}
        dados.poner(sorted(borde))
        gmsh.model.setVisibility(gmsh.model.getEntities(), 0)
        gmsh.model.setVisibility([(dim, i) for i in ids], 1)
        gmsh.option.setNumber("Mesh.MeshSizeFactor", factor)
        gmsh.option.setNumber("Mesh.Algorithm3D", algoritmo)
        gmsh_sin_errores(lambda: m.generate(dim))
        if dim == 1:  # Gmsh numera de nuevo los puntos
            puntos = {q for e in ids for q in topo.extremos[e]}
            pares = [(int(m.getNodes(0, q)[0][0]), self.p.vertice(q)) for q in puntos]
        else:
            etiquetas = np.concatenate([self.p.nodos[k][0] for k in borde])
            pares = np.stack([etiquetas, etiquetas], 1)
        self.p.tomar(dim, ids, np.array(pares, int).reshape(-1, 2).T)
        if any(not self.p.elementos[dim, i] for i in ids):
            raise ErrorModelo("un cuerpo quedó sin malla. Prueba con otro tamaño de elemento")
        if cuadros:
            self._piramides(ids, cuadros)

    def _piramides(self, volumenes, cuadros):
        """Pone pirámides en los cuadriláteros de las caras de unos volúmenes de tetraedros.

        Donde no caben, el cuadrilátero queda en dos triángulos si ningún vecino lo necesita.
        """
        p, topo = self.p, self.topo
        hechos = {v: (p.nodos[3, v], p.elementos[3, v]) for v in volumenes}
        otros = p.volumenes - set(volumenes)
        while True:
            for v in volumenes:
                p.nodos[3, v], p.elementos[3, v] = hechos[v]
            for v in volumenes:
                suyas = [f for f in topo.caras[v] if len(cuadros.get(f, ()))]
                if not suyas:
                    continue
                malos = abrir(p, v, np.vstack([cuadros[f] for f in suyas]))
                if not malos.any():
                    continue
                malos = np.split(malos, np.cumsum([len(cuadros[f]) for f in suyas])[:-1])
                libres = [(f, k) for f, k in zip(suyas, malos) if k.any() and not otros & set(topo.volumenes[f])]
                if not libres:
                    raise NoSePuede(
                        v,
                        "no caben pirámides entre los cuadriláteros y los tetraedros de un cuerpo. Prueba con otro tamaño "
                        "de elemento, o con triángulos en esas caras",
                    )
                for f, k in libres:
                    self._en_triangulos(f, cuadros[f], k)
                    cuadros[f] = cuadros[f][~k]
                break
            else:
                return

    def _caras(self, ids, volumen=None):
        """Malla caras con triángulos o cuadriláteros. En un barrido manda su propia opción."""
        cuadros = volumen is not None and self._opciones(volumen).get("elementos", "hexaedros") == "hexaedros"
        for f in ids:
            forma, algoritmo = self.ajustes.caras.get(f, ("cuadrilateros" if cuadros else "triangulos", None))
            if forma == "cuadrilateros":
                gmsh.model.mesh.setRecombine(2, f)
                # En una cara cerrada o con punta, los demás algoritmos hacen que Gmsh se cierre.
                algoritmo = "delaunay" if f in self.topo.cerradas else algoritmo or "cuadros"
            if algoritmo:
                gmsh.model.mesh.setAlgorithm(2, f, ALGORITMO_2D[algoritmo])
        self._correr(2, ids)
        for f in ids:
            tri = self.p.elementos[2, f].get("tri3", np.empty((0, 3), int))
            if len(np.unique(np.sort(tri, 1), axis=0)) < len(tri):
                # Junto a una punta, Gmsh puede cerrar los cuadriláteros sobre sí mismos.
                informar("Aviso: una cara que termina en punta lleva triángulos en lugar de cuadriláteros")
                gmsh.model.mesh.removeConstraints([(2, f)])
                self._correr(2, [f])
        self._partir_aplanados(ids)
        self.firmes.update((2, f) for f in ids)

    def _partir_aplanados(self, caras):
        """Parte en dos los cuadriláteros con dos lados seguidos casi en línea.

        Aparecen donde el borde es curvo. Con lados curvos, esa esquina se cierra por completo y el
        elemento deja de servir.
        """
        x = self.p.posiciones()
        for f in caras:
            con = self.p.elementos[2, f].get("cua4")
            if con is None:
                continue
            q = x[con]
            a, b = np.roll(q, -1, 1) - q, np.roll(q, 1, 1) - q
            coseno = (a * b).sum(2) / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2))
            peor = coseno.argmin(1)
            malos = coseno.min(1) < -0.75  # más de 139 grados
            # Y los que tienen una esquina hacia adentro.
            hacia = (np.cross(a, b) * np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])[:, None]).sum(2)
            hundido = hacia.min(1) < 0
            peor = np.where(hundido, hacia.argmin(1), peor)
            malos |= hundido
            # Los de la punta de un cono pueden quedar uno encima del otro.
            en_punta = np.isin(con, [self.p.vertice(i) for i in self.topo.puntas[f]])
            peor = np.where(en_punta.any(1), en_punta.argmax(1), peor)
            malos |= en_punta.any(1)
            if malos.any():
                g = np.take_along_axis(con, (peor[:, None] + np.arange(4)) % 4, 1)
                self._en_triangulos(f, g, malos)

    def _en_triangulos(self, f, cuadros, cuales):
        """Parte por su diagonal 0-2 algunos de los cuadriláteros de una cara, dados en su orden."""
        tipos, g = dict(self.p.elementos[2, f]), cuadros[cuales]
        tipos["cua4"] = tipos["cua4"][~cuales]
        tipos["tri3"] = np.vstack([tipos.get("tri3", np.empty((0, 3), int)), g[:, [0, 1, 2]], g[:, [0, 2, 3]]])
        self.p.elementos[2, f] = {t: c for t, c in tipos.items() if len(c)}

    def _tetraedros(self, volumenes):
        self._caras([i for _, i in self.topo.entidades(volumenes, (2,)) if (2, i) not in self.firmes])
        grupos = {}
        for v in volumenes:
            grupos.setdefault(self._opciones(v).get("algoritmo", "delaunay"), []).append(v)
        for algoritmo, vs in grupos.items():
            self._correr(3, vs, algoritmo=ALGORITMO_3D[algoritmo])

    # ---- divisiones de las aristas ------------------------------------------------
    def _repartir(self, ordenados, vecinos, barridos, de_divididos, automaticos):
        """Decide la división de cada arista y la aplica.

        Las aristas opuestas de un cuerpo ordenado, y las laterales de uno barrido, van juntas.
        Una división decidida en una pasa a todas las que están ligadas a ella.
        """
        p, leyes = self.p, {}
        for v, familias in (*ordenados.items(), *vecinos.items()):
            o = self._opciones(v)
            if "n" not in o:
                continue
            for eje, sentidos in familias.items():
                concentra = "extremos" if o["extremos"][eje] else "inicio"
                ley = avances(o["n"][eje], o["progresion"][eje], concentra)
                for e, s in sentidos.items():
                    suya = _al_reves(ley, s)
                    if e in leyes and not (len(leyes[e]) == len(suya) and np.allclose(leyes[e], suya)):
                        raise ErrorModelo("dos cuerpos unidos piden divisiones distintas en la misma arista")
                    leyes[e] = suya
        elegidos = [self._mejor(b) for b in barridos]
        for b in elegidos:
            o = self._opciones(b.volumen)
            if o.get("capas"):
                ley = avances(o["capas"], o["progresion"], "extremos" if o["extremos"] else "inicio")
                for e, s in b.subida.items():
                    suya = _al_reves(ley, s)
                    if e in leyes and len(leyes[e]) != len(suya):
                        raise ErrorModelo("dos cuerpos unidos piden divisiones distintas en la misma arista")
                    leyes.setdefault(e, suya)
        suben = {e for b in elegidos for e in b.subida}
        for e, ley in self.ajustes.divisiones.items():
            if e in leyes and (len(leyes[e]) != len(ley) or (e in suben and not np.allclose(leyes[e], ley))):
                raise ErrorModelo("dividir_aristas contradice a estructurar o a barrer en una arista")
            leyes[e] = ley
        presentes = {i for d, i in p.elementos if d == 1}
        for e in presentes:
            if (1, e) in self.firmes:
                hecha = self._ley_hecha(e)
                if e in leyes and len(leyes[e]) != len(hecha):
                    informar("Aviso: una arista ya tenía malla de un sólido vecino y conserva esa división")
                leyes[e] = hecha
        leyes = {e: x for e, x in leyes.items() if e in presentes}

        # Parejas de aristas que deben llevar la misma división, y con qué sentido.
        ligas, obligadas = {}, set()

        def ligar(a, b, signo, v):
            ligas.setdefault(a, []).append((b, signo, v))
            ligas.setdefault(b, []).append((a, signo, v))

        for v, familias in ordenados.items():
            for sentidos in familias.values():
                (a, s), *otras = sentidos.items()
                obligadas.add(a)
                for b, r in otras:
                    ligar(a, b, s * r, v)
        for b in elegidos:
            (a, s), *otras = b.subida.items()
            obligadas.add(a)
            ligas.setdefault(a, [])
            for e, r in otras:
                ligar(a, e, s * r, b.volumen)
            for baja, alta in b.parejas:
                ligar(baja, alta, self._mismo_sentido(b, baja, alta), b.volumen)
        vistas = set()
        for inicio in ligas:
            if inicio in vistas:
                continue
            grupo, pila = {inicio}, [inicio]
            while pila:
                for b, _, _ in ligas[pila.pop()]:
                    if b not in grupo:
                        grupo.add(b)
                        pila.append(b)
            vistas |= grupo
            dadas = [e for e in grupo if e in leyes]
            if len({len(leyes[e]) for e in dadas}) > 1:
                motivo = "dos cuerpos unidos piden divisiones distintas en la misma arista"
                if any((1, e) in self.previas for e in dadas):
                    motivo += ", y uno ya tiene malla. Usa las mismas divisiones, o malla los dos juntos"
                suyos = {v for e in grupo for _, _, v in ligas[e]} & (automaticos | self._elegidos.keys())
                if suyos:
                    raise NoSePuede(min(suyos, key=lambda v: (v not in automaticos, v)), motivo)
                raise ErrorModelo(motivo)
            if not dadas:
                if not grupo & obligadas:
                    continue
                n = max(len(p.elementos[1, e]["lin2"]) for e in grupo)
                if any((1, e) in de_divididos for e in grupo):
                    n += n % 2
                leyes[inicio] = avances(n)
                dadas = [inicio]
            while dadas:
                a = dadas.pop(0)
                for b, s, _ in ligas[a]:
                    if b not in leyes:
                        leyes[b] = _al_reves(leyes[a], s)
                        dadas.append(b)
        self.leyes = leyes
        for e, ley in leyes.items():
            if (1, e) not in self.firmes:
                self._sembrar(e, ley)
                self.firmes.add((1, e))

    def _sembrar(self, e, ley):
        p, topo = self.p, self.topo
        t, s, _ = topo.largo(e)
        q = np.interp(ley[1:-1], s, t)
        x = np.array(gmsh.model.getValue(1, e, q)).reshape(-1, 3)
        p.nodos.pop((1, e), None)
        nuevas = p.agregar_nodos((1, e), x, q)
        a, b = (p.vertice(i) for i in topo.extremos[e])
        fila = np.concatenate([[a], nuevas, [b]])
        p.elementos[1, e] = {"lin2": np.stack([fila[:-1], fila[1:]], 1)}

    def _ley_hecha(self, e):
        t, s, _ = self.topo.largo(e)
        etiquetas, _, q = self.p.nodos[1, e]
        return np.concatenate([[0], np.sort(np.interp(q, t, s)), [1]])

    def _mismo_sentido(self, b, baja, alta):
        a, c = (barrido._puntos(e, 0, 0.3, 1) for e in (baja, alta))
        d = b.mover(a, 1.0)
        return 1 if np.linalg.norm(d[1] - c[1]) < np.linalg.norm(d[1] - barrido._puntos(alta, 0.7)[0]) else -1

    # ---- cuerpos ordenados ----------------------------------------------------------
    def _ordenado(self, v):
        """{eje: {arista: sentido}} de un volumen de seis caras de cuatro lados."""
        topo = self.topo
        lados = [topo.lados_repetidos[f] for f in topo.caras[v]]
        if len(lados) != 6 or any(len(x) != 4 or len(set(x)) != 4 for x in lados):
            raise NoSePuede(v, "estructurar necesita un cuerpo de seis caras con cuatro lados cada una")
        vecina = {a: [] for x in lados for a in x}
        extremos = topo.extremos
        for x in lados:
            for a in x:
                b = next((b for b in x if b != a and not set(extremos[a]) & set(extremos[b])), None)
                if b is None:
                    raise NoSePuede(v, "no se reconocen tres direcciones en el cuerpo")
                # Van en el mismo sentido si un lado de la cara une sus inicios.
                igual = any(set(extremos[c]) == {extremos[a][0], extremos[b][0]} for c in x)
                vecina[a].append((b, 1 if igual else -1))
        familias, vistas = [], set()
        for a in vecina:
            if a in vistas:
                continue
            sentido, pila = {a: 1}, [a]
            while pila:
                c = pila.pop()
                for b, s in vecina[c]:
                    if b not in sentido:
                        sentido[b] = s * sentido[c]
                        pila.append(b)
            vistas |= set(sentido)
            familias.append(sentido)
        if len(familias) != 3 or any(len(f) != 4 for f in familias):
            raise NoSePuede(v, "no se reconocen tres direcciones en el cuerpo")
        cuerda = {a: topo.puntos[extremos[a][1]] - topo.puntos[extremos[a][0]] for a in vecina}
        # Asigna cada familia al eje que mejor coincide con sus aristas.
        peso = [np.mean([np.abs(cuerda[a]) / np.linalg.norm(cuerda[a]) for a in f], 0) for f in familias]
        orden = max(itertools.permutations(range(3)), key=lambda o: sum(peso[k][o[k]] for k in range(3)))
        r = {}
        for f, eje in zip(familias, orden):
            hacia = sum(s * cuerda[a][eje] for a, s in f.items())
            r[eje] = {a: s if hacia >= 0 else -s for a, s in f.items()}
        return dict(sorted(r.items()))

    def _llenar(self, v, familias):
        """Hexaedros de un cuerpo ordenado: los nodos de adentro salen de los de sus seis caras."""
        p, topo = self.p, self.topo
        origen = topo.extremos[next(iter(familias[0]))][0]
        ejes = [next(e for e in f if origen in topo.extremos[e]) for f in familias.values()]

        def fila(e):
            s = p.secuencia(e)
            return s if topo.extremos[e][0] == origen else s[::-1]

        def cara(*aristas):
            return next(f for f in topo.caras[v] if set(aristas) <= set(topo.lados[f]))

        def opuesta(f):
            return next(g for g in topo.caras[v] if not set(topo.lados[f]) & set(topo.lados[g]))

        def leer(f, borde):
            tipos = p.elementos[2, f]
            r = reticula(borde.tolist(), tipos["cua4"]) if set(tipos) == {"cua4"} else None
            if r is None:
                raise NoSePuede(
                    v,
                    "una cara de un cuerpo ordenado ya tiene la malla de su vecino, y no es una cuadrícula que coincida. "
                    "Malla los dos juntos",
                )
            return r

        a, b, c = ejes
        piso, frente, lado = cara(a, b), cara(a, c), cara(b, c)
        nudos = {}
        nudos["k0"] = leer(piso, fila(a)).T  # [i, j]
        nudos["j0"] = leer(frente, fila(a)).T  # [i, k]
        nudos["i0"] = leer(lado, fila(b)).T  # [j, k]

        nudos["j1"] = leer(opuesta(frente), nudos["k0"][:, -1]).T  # [i, k]
        nudos["i1"] = leer(opuesta(lado), nudos["k0"][-1]).T  # [j, k]
        nudos["k1"] = leer(opuesta(piso), nudos["j0"][:, -1]).T  # [i, j]
        ni, nj, nk = nudos["k0"].shape[0], nudos["k0"].shape[1], nudos["j0"].shape[1]
        G = np.full((ni, nj, nk), -1)
        for k, t in (("k0", np.s_[:, :, 0]), ("k1", np.s_[:, :, -1]), ("j0", np.s_[:, 0]), ("j1", np.s_[:, -1]),
                     ("i0", np.s_[0]), ("i1", np.s_[-1])):  # fmt: skip
            if G[t].shape != nudos[k].shape or ((G[t] >= 0) & (G[t] != nudos[k])).any():
                raise NoSePuede(v, "las divisiones de las caras de un cuerpo ordenado no coinciden")
            G[t] = nudos[k]
        x = p.posiciones()
        X = x[np.maximum(G, 0)]

        def fraccion(eje):
            """Avance medio de las cuatro aristas de una dirección."""
            Y = np.moveaxis(X, eje, 0)[:, [0, 0, -1, -1], [0, -1, 0, -1]]
            s = np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=2), 0)
            return np.concatenate([[0], (s / s[-1]).mean(1)])[1:-1]

        u, w, z = (fraccion(e) for e in range(3))
        U = np.stack([1 - u, u]), np.stack([1 - w, w]), np.stack([1 - z, z])
        o, m = [0, -1], np.s_[1:-1]
        A = np.einsum("ai,ajkd->ijkd", U[0], X[o][:, m, m])
        B = np.einsum("bj,ibkd->ijkd", U[1], X[m][:, o][:, :, m])
        C = np.einsum("ck,ijcd->ijkd", U[2], X[m, m][:, :, o])
        AB = np.einsum("ai,bj,abkd->ijkd", U[0], U[1], X[o][:, o][:, :, m])
        BC = np.einsum("bj,ck,ibcd->ijkd", U[1], U[2], X[m][:, o][:, :, o])
        CA = np.einsum("ai,ck,ajcd->ijkd", U[0], U[2], X[o][:, m][:, :, o])
        ABC = np.einsum("ai,bj,ck,abcd->ijkd", *U, X[o][:, o][:, :, o])
        dentro = A + B + C - AB - BC - CA + ABC
        G[1:-1, 1:-1, 1:-1] = p.agregar_nodos((3, v), dentro).reshape(dentro.shape[:3])
        s0, s1 = np.s_[:-1], np.s_[1:]
        con = np.stack(
            [G[t].ravel() for t in ((s0, s0, s0), (s1, s0, s0), (s1, s1, s0), (s0, s1, s0),
                                    (s0, s0, s1), (s1, s0, s1), (s1, s1, s1), (s0, s1, s1))], 1
        )  # fmt: skip
        p.elementos[3, v] = {"hex8": orientar_volumen("hex8", con, p.posiciones())}
        comprobar(p, v, "la malla ordenada de un cuerpo deja elementos aplastados; pártelo en bloques más regulares")

    def _en_tetraedros(self, volumenes):
        """Parte en seis cada hexaedro. Cada diagonal sale del nodo de número menor de su cara."""
        p, topo = self.p, self.topo
        if not volumenes:
            return
        caras = {f for v in volumenes for f in topo.caras[v]}
        if any((2, f) in self.firmes or set(topo.volumenes[f]) & p.volumenes - set(volumenes) for f in caras):
            raise ErrorModelo(
                "un cuerpo ordenado de tetraedros está unido a otro de hexaedros o que ya tiene malla. Usa los mismos en los "
                "dos y mállalos juntos"
            )

        def partir(q):
            i = np.argmin(q, 1)[:, None]
            g = np.take_along_axis(q, (i + np.arange(4)) % 4, 1)
            return np.stack([g[:, [0, 1, 2]], g[:, [0, 2, 3]]], 1)

        x = p.posiciones()
        for f in caras:
            p.elementos[2, f] = {"tri3": partir(p.elementos[2, f]["cua4"]).reshape(-1, 3)}
        for v in volumenes:
            con = p.elementos[3, v]["hex8"]
            menor = con.min(1)
            tets = []
            for c in FORMAS["hex8"].caras:
                q = con[:, c]
                s = (q != menor[:, None]).all(1)
                t = partir(q[s])
                tets.append(np.concatenate([t, np.repeat(menor[s], 2).reshape(-1, 2, 1)], 2).reshape(-1, 4))
            p.elementos[3, v] = {"tet4": orientar_volumen("tet4", np.vstack(tets), x)}

    # ---- barridos ---------------------------------------------------------------------
    def _barrido(self, v):
        r = barrido.buscar(self.topo, v, self._opciones(v).get("desde") or ())
        r = [b for b in r if b.subida.keys() not in self.descartados.get(v, [])]
        if not r:
            raise NoSePuede(
                v,
                self.motivos.get(v)
                or "no se encontró cómo barrer el cuerpo: necesita dos caras planas iguales, unidas por caras rectas o que "
                "giren alrededor de un eje. Pártelo en tramos así; una vuelta completa se parte en dos",
            )
        return r

    def _mejor(self, opciones):
        """El barrido que sale de lo que ya tiene malla, de la cara con más detalle y por el tramo más corto."""

        def orden(b):
            x = self.topo.puntos[next(iter(self.topo.extremos[next(iter(b.subida))]))]
            return (
                -sum((2, f) in self.firmes for f in b.bajo), sum((2, f) in self.firmes for f in b.alto),
                -sum(len(self.topo.lados[f]) for f in b.bajo), round(b.mover.largo(x) / self.ajustes.general, 6),
            )  # fmt: skip

        v = opciones[0].volumen
        b = min((b for b in opciones if self._elegidos.get(v, b.subida.keys()) == b.subida.keys()), key=orden)
        self._elegidos[v] = b.subida.keys()  # las divisiones ya se decidieron en esa dirección
        return b

    # ---- hexaedros por división ----------------------------------------------------------
    def _dividir(self, volumenes):
        """Malla con tetraedros del doble de tamaño y parte cada uno en cuatro hexaedros."""
        p, topo = self.p, self.topo
        entidades = topo.entidades(volumenes)
        if any(k in self.previas for k in entidades):
            raise ErrorModelo(
                "un cuerpo dividido en hexaedros toca a otro que ya tiene malla. Malla los dos juntos, o primero el dividido"
            )
        libres = []
        for d, e in entidades:
            if d != 1:
                continue
            if e in self.leyes:
                if len(self.leyes[e]) % 2 == 0:
                    raise ErrorModelo(
                        "en un cuerpo dividido en hexaedros, cada arista necesita un número par de divisiones"
                    )
                self._sembrar(e, self.leyes[e][::2])
            else:
                libres.append(e)
        self._correr(1, libres, factor=2)
        self._correr(2, [f for d, f in entidades if d == 2], factor=2)
        self._correr(3, volumenes, factor=2)

        x = p.posiciones()
        medio, centro = {}, {}  # nodos nuevos de cada arista y de cada triángulo

        def pares(con):
            r = [con[:, [i, j]] for i, j in itertools.combinations(range(con.shape[1]), 2)]
            return np.unique(np.sort(np.vstack(r), 1), axis=0)

        for k in sorted(entidades):
            if k[0] == 0:
                continue
            ((tipo, con),) = p.elementos[k].items()
            nuevos = [q for q in map(tuple, pares(con).tolist()) if q not in medio]
            if k[0] == 1:
                nuevos = [tuple(sorted(q)) for q in con.tolist()]
            if nuevos:
                y = x[np.array(nuevos)].mean(1)
                medio.update(zip(nuevos, p.agregar_nodos(k, proyectar(*k, y)).tolist()))
            if k[0] == 1:
                continue
            caras = [con] if tipo == "tri3" else [con[:, c] for c in FORMAS["tet4"].caras]
            caras = np.unique(np.sort(np.vstack(caras), 1), axis=0)
            caras = [c for c in map(tuple, caras.tolist()) if c not in centro]
            if caras:
                y = x[np.array(caras)].mean(1)
                centro.update(zip(caras, p.agregar_nodos(k, proyectar(*k, y)).tolist()))

        def busca(tabla, con):
            return np.array([tabla[q] for q in map(tuple, np.sort(con, 1).tolist())])

        for k in sorted(entidades):
            if k[0] == 0:
                continue
            ((tipo, con),) = p.elementos[k].items()
            if tipo == "lin2":
                m = busca(medio, con)
                p.elementos[k] = {"lin2": np.stack([con[:, 0], m, m, con[:, 1]], 1).reshape(-1, 2)}
            elif tipo == "tri3":
                c, m = busca(centro, con), [busca(medio, con[:, [i, (i + 1) % 3]]) for i in range(3)]
                q = np.vstack([np.stack([con[:, i], m[i], c, m[i - 1]], 1) for i in range(3)])
                p.elementos[k] = {"cua4": q}
            else:
                dentro = p.agregar_nodos(k, x[con].mean(1))
                m = {(i, j): busca(medio, con[:, [i, j]]) for i, j in itertools.permutations(range(4), 2)}
                q = []
                for a, b, c, d in ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)):
                    cara = {o: busca(centro, np.delete(con, o, 1)) for o in (b, c, d)}
                    q.append(np.stack([con[:, a], m[a, b], cara[d], m[a, c], m[a, d], cara[c], dentro, cara[b]], 1))
                p.elementos[k] = {"hex8": np.vstack(q)}
        for v in volumenes:
            comprobar(p, v, "la división en hexaedros deja elementos aplastados. Prueba con otro tamaño de elemento")
        self.firmes.update(entidades)


# ---- de las piezas a la malla del cálculo ------------------------------------------------
def ensamblar(piezas, topo, orden):
    """Junta las piezas en una malla, de elementos lineales o cuadráticos."""
    m = gmsh.model.mesh
    opcion = gmsh.option.setNumber
    vivos = sorted(piezas.volumenes)
    entidades = topo.entidades(vivos)
    opcion("General.AbortOnError", 0)
    opcion("Mesh.SecondOrderIncomplete", 1)
    opcion("Mesh.HighOrderOptimize", 1 if orden == 2 else 0)
    try:
        m.clear()
        piezas.poner(entidades)
        gmsh_sin_errores(lambda: m.setOrder(orden))
    finally:
        opcion("General.AbortOnError", 2)
    malla, lugar = _leer(piezas, entidades)
    antes = malla.nodos.copy()
    if orden == 2 and piezas.capas:
        curvas = [
            np.concatenate([c.ravel() for _, c in malla.caras[f]])
            for f in malla.caras if malla.caras[f] and gmsh.model.getType(2, f) != "Plane"
        ]  # fmt: skip
        fila = np.concatenate([lugar, np.full(max(0, piezas.siguiente - len(lugar)), -1)])
        curvar(malla, [(fila[a], fila[b], c) for a, b, c in piezas.capas], np.unique(np.concatenate([[], *curvas])))
    malla.enderezar()
    etiqueta = np.flatnonzero(lugar >= 0)
    etiqueta = etiqueta[np.argsort(lugar[etiqueta])]
    for i in np.flatnonzero((malla.nodos != antes).any(1)):
        m.setNode(int(etiqueta[i]), malla.nodos[i], [])
    malla.calidad = _calidad()
    return malla


def _leer(piezas, entidades):
    m = gmsh.model.mesh
    etiquetas, xyz, _ = m.getNodes()
    lugar = np.full(int(etiquetas.max()) + 1, -1)

    def leer(dim, i):
        for tipo, _, nodos in zip(*m.getElements(dim, i)):
            yield TIPOS[tipo], nodos.astype(int).reshape(-1, len(FORMAS[TIPOS[tipo]].puntos))

    bloques = [Bloque(t, con, i) for d, i in entidades if d == 3 for t, con in leer(3, i)]
    usados = np.unique(np.concatenate([b.con.ravel() for b in bloques]))
    lugar[usados] = np.arange(len(usados))
    orden = np.empty(int(etiquetas.max()) + 1, int)
    orden[etiquetas.astype(int)] = np.arange(len(etiquetas))
    for b in bloques:
        b.con = lugar[b.con]
    caras = {i: [(n, lugar[c]) for n, c in leer(2, i)] for d, i in entidades if d == 2}
    aristas = {i: lugar[np.unique(m.getNodes(1, i, True)[0]).astype(int)] for d, i in entidades if d == 1}
    vertices = {i: int(lugar[piezas.vertice(i)]) for d, i in entidades if d == 0}
    return Malla(xyz.reshape(-1, 3)[orden[usados]], bloques, caras, aristas, vertices), lugar


def _calidad():
    etiquetas = np.concatenate([np.concatenate(gmsh.model.mesh.getElements(3)[1])])
    q = np.array(gmsh.model.mesh.getElementQualities(etiquetas, "minSICN"))
    return {"minima": float(q.min()), "media": float(q.mean()), "malos": int((q < 0.1).sum()), "elementos": len(q)}
