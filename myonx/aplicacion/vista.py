"""Vista 3D: geometría con selección, malla y resultados."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk
from pyvistaqt import QtInteractor
from PySide6.QtCore import QEvent, Qt, Signal

FONDO = "#f4f5f7"
SOLIDO = "#b8c4d2"
SUELTA = "#d9c79e"  # caras importadas que no forman un sólido
ELEGIDO = "#f5a623"
HALLADO, CONFIRMADO = "#e6007e", "#00a651"  # lo que encontró una búsqueda y lo que se elige de ello
BORDE = "#38424e"
MARCAS = {"support": "#2e7dd1", "load": "#d64545", "termica": "#e07b1f"}
# Los doce colores de "turbo" sin el primero ni el último, que son los más oscuros.
MAPA = [
    "#4454c3", "#448ffe", "#20c7df", "#2aefa1", "#7dff56", "#c1f334", "#f1cb3a", "#fe9029", "#ea4e0d", "#be2102",
]  # fmt: skip
DIMENSION = {"bodies": 3, "faces": 2, "edges": 1, "points": 0}
NOMBRES = {
    "vm": "von Mises stress", "u": "Total displacement", "ux": "Displacement x", "uy": "Displacement y",
    "uz": "Displacement z", "sx": "Normal stress x", "sy": "Normal stress y", "sz": "Normal stress z", "sxy": "Shear stress xy",
    "syz": "Shear stress yz", "szx": "Shear stress zx", "s1": "Principal stress 1", "s2": "Principal stress 2", "s3": "Principal stress 3",
    "T": "Temperature", "q": "Heat flux", "qx": "Heat flux x", "qy": "Heat flux y", "qz": "Heat flux z",
}  # fmt: skip
NOMBRES_BARRAS = {
    "u": "Total displacement", "N": "Axial force N", "Vy": "Shear force Vy", "Vz": "Shear force Vz",
    "T": "Torsional moment T", "My": "Bending moment My", "Mz": "Bending moment Mz",
}  # fmt: skip


def _rejilla(malla):
    celdas = {}
    for tipo, con, _ in malla["bloques"]:
        celdas.setdefault(tipo, []).append(con)
    r = pv.UnstructuredGrid({t: np.vstack(c) for t, c in celdas.items()}, np.asarray(malla["points"], float))
    return r


def _por_celda(malla):
    """El volumen de cada celda de `_rejilla`, que las junta por tipo."""
    celdas = {}
    for tipo, con, volumen in malla["bloques"]:
        celdas.setdefault(tipo, []).append(np.full(len(con), volumen))
    return np.concatenate([x for v in celdas.values() for x in v])


def sin_malla(malla):
    """Posición en su modelo de los cuerpos que no están en una malla."""
    con = {volumen for _, _, volumen in malla["bloques"]}
    cuerpos = malla["model"]["bodies"] if malla.get("model") else ()
    return [k for k, c in enumerate(cuerpos) if not con & set(c["ids"])]


def _lineas(puntos, pares):
    return pv.PolyData(np.asarray(puntos, float), lines=np.column_stack([np.full(len(pares), 2), pares]).ravel())


def _tapa_de(lazos):
    """Triángulos que cubren el contorno de una sección, con sus huecos. Los índices son de los lazos seguidos."""
    n = np.cumsum([0, *(len(x) for x in lazos)])
    p = np.vstack(lazos)
    d = pv.PolyData(np.column_stack([p, np.zeros(len(p))]))
    d.lines = np.concatenate([np.column_stack([
        np.full(b - a, 2), np.arange(a, b), np.r_[np.arange(a + 1, b), a]
    ]).ravel() for a, b in zip(n, n[1:])])  # fmt: skip
    t = vtk.vtkContourTriangulator()
    t.SetInputData(d)
    t.Update()
    s = pv.wrap(t.GetOutput())
    return s.faces.reshape(-1, 4)[:, 1:] if s.n_points == len(p) and s.n_cells else np.zeros((0, 3), int)


def _vigas_reales(m, puntos, por_elemento):
    """Sólidos de las vigas a partir de los puntos de sus ejes, con `por_elemento` cada una.

    Devuelve (superficie con el punto del eje de cada vértice en "eje", los elementos sin contorno).
    """
    p, t, eje, sin, base, tapas = [], [], [], [], 0, {}
    for k, s in enumerate(m["seccion_de"]):
        lazos = m["contornos"].get(s)
        if not lazos:
            sin.append(k)
            continue
        if s not in tapas:
            tapas[s] = _tapa_de(lazos)
        x, en = puntos[k * por_elemento : (k + 1) * por_elemento], np.arange(k * por_elemento, (k + 1) * por_elemento)
        forma = np.vstack(lazos) @ m["axes"][k][1:]
        n = len(forma)
        p.append((x[:, None] + forma[None]).reshape(-1, 3))
        eje.append(np.repeat(en, n))
        a = np.arange(n)
        b = np.concatenate([np.roll(i, -1) for i in np.split(a, np.cumsum([len(z) for z in lazos])[:-1])])
        for j in range(por_elemento - 1):
            u, v = base + j * n, base + (j + 1) * n
            t += [np.column_stack([a + u, b + u, b + v]), np.column_stack([a + u, b + v, a + v])]
        t += [tapas[s] + base, tapas[s] + base + (por_elemento - 1) * n]
        base += por_elemento * n
    if not p:
        return None, sin
    r = pv.PolyData.from_regular_faces(np.vstack(p), np.vstack(t))
    r.point_data["eje"] = np.concatenate(eje)
    return r, sin


def _adelantar(actor):
    """Lo dibuja apenas por delante, para que no se mezcle con la cara que cubre."""
    m = actor.mapper
    m.SetResolveCoincidentTopologyToPolygonOffset()
    m.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)
    m.SetRelativeCoincidentTopologyLineOffsetParameters(-4, -4)
    m.SetRelativeCoincidentTopologyPointOffsetParameter(-6)


class Vista(QtInteractor):
    """Muestra una escena del trabajador. Avisa con `elegido` cuando cambia la selección."""

    elegido = Signal()
    sonda = Signal(str)
    toco_hallazgo = Signal(int)  # posición del hallazgo bajo el clic, durante una revisión
    pide_menu = Signal(object, object)  # cuerpo bajo el clic derecho (None si no hay) y punto de la pantalla

    def __init__(self, padre=None, **opciones):
        super().__init__(padre, auto_update=False, **opciones)
        self.set_background(FONDO)
        self.enable_parallel_projection()
        self.add_axes(line_width=3)
        self.modo_seleccion = "faces"
        self.seleccion = []  # [(dim, id)]; un cuerpo es (3, su posición en la lista)
        self._dibujo = None  # geometría que se puede elegir
        self._revision = None  # (qué se dibuja de cada hallazgo, los elegidos)
        self._resultado = None
        self._presion = None
        self._malla = None
        self._actores = {}
        self.talla = 1.0

    # ---- ratón ------------------------------------------------------------------
    def event(self, e):
        # Un clic sin arrastrar elige, y con el botón derecho abre el menú; arrastrar gira o acerca, como siempre.
        if e.type() == QEvent.MouseButtonPress:
            self._presion = e.button(), e.position()
        elif e.type() == QEvent.MouseButtonRelease and self._presion is not None:
            (boton, punto), self._presion = self._presion, None
            d = e.position() - punto
            if boton == e.button() and abs(d.x()) + abs(d.y()) < 4:
                r = super().event(e)
                escala = self.devicePixelRatioF()
                p = e.position().x() * escala, self.render_window.GetSize()[1] - 1 - e.position().y() * escala
                if boton == Qt.LeftButton:
                    self.clic(*p)
                elif boton == Qt.RightButton:
                    self.pide_menu.emit(self.cuerpo_en(*p), e.globalPosition().toPoint())
                return r
        return super().event(e)

    def keyPressEvent(self, e):
        # VTK trae atajos de una letra (salir, estéreo, puntos) que aquí solo confunden.
        e.ignore()

    def keyReleaseEvent(self, e):
        e.ignore()

    def clic(self, x, y):
        """Elige lo que hay en un punto de la ventana, en píxeles desde abajo a la izquierda."""
        if self._revision is not None:
            k = self._hallazgo_en(x, y)
            if k is not None:
                self.toco_hallazgo.emit(k)
        elif self._resultado is not None:
            self._leer(x, y)
        elif self._dibujo is not None:
            cual = self._que_hay(x, y)
            if cual is None:
                return
            if cual in self.seleccion:
                self.seleccion.remove(cual)
            else:
                self.seleccion.append(cual)
            self._pintar_seleccion()
            self.elegido.emit()

    def _tocar(self, x, y, actor, tolerancia=0.0005):
        p = vtk.vtkCellPicker()
        p.SetTolerance(tolerancia)
        p.PickFromListOn()
        p.AddPickList(actor)
        p.Pick(x, y, 0, self.renderer)
        return (p.GetCellId(), np.array(p.GetPickPosition())) if p.GetCellId() >= 0 else (None, None)

    def _que_hay(self, x, y):
        g, dim = self._dibujo, DIMENSION[self.modo_seleccion]
        if dim >= 2:
            celda, _ = self._tocar(x, y, self._actores["faces"])
            if celda is None:
                return None
            cara = int(g["cara"][celda])
            if cara < 0:
                return None  # una superficie suelta: solo se usa desde las búsquedas
            return (2, cara) if dim == 2 else next(((3, k) for k in self.cuerpos_de(cara)), None)
        # De lo que cae cerca del clic, lo más próximo que no esté tapado.
        if dim == 1:
            nombres, puntos = g["arista"][:, None].repeat(2, 1).ravel(), g["points"][g["segmentos"]]
            medios = puntos[:, :1] + (puntos[:, 1:] - puntos[:, :1]) * np.linspace(0, 1, 9)[None, :, None]
            nombres, puntos = np.repeat(g["arista"], 9), medios.reshape(-1, 3)
            nombres, puntos = nombres[nombres > 0], puntos[nombres > 0]
        else:
            nombres = np.array(list(g["vertices"]), int)
            puntos = np.array(list(g["vertices"].values())).reshape(-1, 3)
        if not len(puntos):
            return None
        px, fondo = self._proyectar(puntos)
        d = np.hypot(px[:, 0] - x, px[:, 1] - y)
        cerca = np.flatnonzero(d < 14 * self.devicePixelRatioF())
        vistos = set()
        for i in cerca[np.argsort(d[cerca])]:
            if nombres[i] in vistos and len(vistos) > 1:
                continue
            vistos.add(nombres[i])
            # Lo tapa una cara si en su propio píxel hay algo claramente más cerca.
            _, delante = self._tocar(*px[i], self._actores["faces"])
            if delante is None or fondo[i] <= self._proyectar(delante[None])[1][0] + 0.004 * self.talla:
                return dim, int(nombres[i])
        return None

    def cuerpos_de(self, cara):
        return [k for k, c in enumerate(self._dibujo["bodies"]) if cara in c["faces"]]

    def cuerpo_en(self, x, y):
        """Posición en la lista del cuerpo que hay en un punto de la ventana, en la geometría o en la malla."""
        g = self._dibujo or (self._malla or {}).get("model")
        if not g:
            return None
        cercano = None  # (distancia al ojo, cuerpo)
        if self._malla:
            de = {i: k for k, c in enumerate(g["bodies"]) for i in c["ids"]}
            celda, punto = self._tocar(x, y, self._actores["solido"])
            if celda is not None:
                volumen = self._actores["solido"].mapper.dataset.cell_data["volume"][celda]
                cercano = self._proyectar(punto[None])[1][0], de.get(int(volumen))
        elif (elegido := self.renderer.actors.get("elegido3")) is not None:
            # Los demás cuerpos se ven a través del elegido: si está bajo el clic, es el que cuenta.
            elegido.SetPickable(True)
            celda, _ = self._tocar(x, y, elegido)
            elegido.SetPickable(False)
            if celda is not None:
                caras = elegido.mapper.dataset.cell_data["cara"]
                return next(k for d, k in self.seleccion if d == 3 and caras[celda] in g["bodies"][k]["faces"])
        caras = self._actores.get("faces")
        celda, punto = self._tocar(x, y, caras) if caras is not None else (None, None)
        if celda is not None:
            fondo = self._proyectar(punto[None])[1][0]
            if cercano is None or fondo < cercano[0]:
                cara = int(caras.mapper.dataset.cell_data["cara"][celda])
                faltan = sin_malla(self._malla) if self._malla else range(len(g["bodies"]))
                return next((k for k in faltan if cara in g["bodies"][k]["faces"]), None)
        return cercano[1] if cercano else None

    def senalar(self, cuerpos):
        """Resalta unos cuerpos mientras está abierto su menú, sin cambiar la selección."""
        self.remove_actor("senalado", render=False)
        if cuerpos and self._dibujo is not None:
            self._resaltar(3, cuerpos, ELEGIDO, "senalado")
        self.render()

    def _proyectar(self, puntos):
        """(píxeles, profundidad en unidades del modelo) de unos puntos."""
        c = self.renderer.GetActiveCamera()
        w, h = self.render_window.GetSize()
        m = c.GetCompositeProjectionTransformMatrix(w / h, -1, 1)
        M = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
        q = np.column_stack([puntos, np.ones(len(puntos))]) @ M.T
        q = q[:, :2] / q[:, 3:]
        eje = np.array(c.GetDirectionOfProjection())
        return (q + 1) / 2 * (w, h), (puntos - np.array(c.GetPosition())) @ eje

    # ---- geometría -------------------------------------------------------------
    def limpiar(self):
        self.clear_actors()
        self.scalar_bars.clear()
        for w in list(self.renderer.actors):
            self.remove_actor(w, render=False)
        self._actores, self._dibujo, self._malla, self._resultado = {}, None, None, None
        self._revision = None

    def mostrar_geometria(self, modelo, encuadrar=False):
        self.limpiar()
        self.seleccion = []
        if modelo["kind"] == "barras":
            self._mostrar_barras(modelo)
        elif len(modelo["triangles"]):
            self._dibujo = modelo
            p = modelo["points"]
            self.talla = float(np.linalg.norm(np.ptp(p, axis=0)))
            caras = pv.PolyData.from_regular_faces(p, modelo["triangles"])
            colores = np.tile(np.array(pv.Color(SOLIDO).int_rgb, np.uint8), (len(modelo["cara"]), 1))
            colores[modelo["cara"] < 0] = pv.Color(SUELTA).int_rgb
            for marca in modelo["marcas"]:
                if marca["dim"] == 2:
                    colores[np.isin(modelo["cara"], marca["ids"])] = pv.Color(MARCAS[marca["clase"]]).int_rgb
            caras.cell_data["color"] = colores
            caras.cell_data["cara"] = modelo["cara"]
            self._actores["faces"] = self.add_mesh(
                caras, scalars="color", rgb=True, smooth_shading=False, ambient=0.25, pickable=True, render=False,
                name="faces",
            )  # fmt: skip
            if len(modelo["segmentos"]):
                self.add_mesh(_lineas(p, modelo["segmentos"]), color=BORDE, line_width=2, name="edges", render=False)
            for k, marca in enumerate(modelo["marcas"]):
                if marca["dim"] < 2:
                    self._resaltar(marca["dim"], marca["ids"], MARCAS[marca["clase"]], f"marca{k}")
        self._terminar(encuadrar)

    def _resaltar(self, dim, ids, color, nombre):
        g = self._dibujo
        if dim >= 2:
            if dim == 3:
                ids = sorted({f for k in ids for f in g["bodies"][k]["faces"]})
            si = np.isin(g["cara"], ids)
            d = pv.PolyData.from_regular_faces(g["points"], g["triangles"][si])
            d.cell_data["cara"] = g["cara"][si]
        elif dim == 1:
            d = _lineas(g["points"], g["segmentos"][np.isin(g["arista"], ids)])
        else:
            d = pv.PolyData(np.array([g["vertices"][i] for i in ids], float).reshape(-1, 3))
        a = self.add_mesh(
            d, color=color, line_width=6, point_size=14, render_points_as_spheres=dim == 0, ambient=0.4,
            name=nombre, pickable=False, render=False, reset_camera=False,
        )  # fmt: skip
        _adelantar(a)

    # ---- revisión de una búsqueda ------------------------------------------------------
    def revisar(self, grupos, elegidos=(), dibujos=()):
        """Deja los cuerpos transparentes y resalta lo que señala cada hallazgo, con otro color si está elegido.

        Cada grupo es una lista de (dim, id) de caras o aristas. `dibujos` tiene, para lo que no es parte
        del modelo, como una cavidad, sus puntos y sus triángulos.
        """
        if self._revision is None or self._revision[0] != grupos:
            dibujos = list(dibujos) or [()] * len(grupos)
            self._revision = grupos, set(elegidos), [self._senas(g, d) for g, d in zip(grupos, dibujos)]
        self._revision = grupos, set(elegidos), self._revision[2]
        self._actores["faces"].prop.opacity = 0.15
        for nombre in ("hallados", "confirmados"):
            for parte in ("", " lineas", " puntos", " dibujo"):
                self.remove_actor(nombre + parte, render=False)
        verdes = [s for k, s in enumerate(self._revision[2]) if k in elegidos]
        rosas = [s for k, s in enumerate(self._revision[2]) if k not in elegidos]
        tapadas = set().union(*(s["faces"] for s in verdes), set())
        p = self._dibujo["points"]
        for senas, color, nombre, quitar in ((rosas, HALLADO, "hallados", tapadas), (verdes, CONFIRMADO, "confirmados", set())):
            if caras := set().union(*(s["faces"] for s in senas), set()) - quitar:
                self._resaltar(2, sorted(caras), color, nombre)
            opciones = dict(color=color, ambient=0.4, pickable=False, render=False, reset_camera=False)
            if len(lineas := np.vstack([np.zeros((0, 2), int), *(s["lineas"] for s in senas)])):
                _adelantar(self.add_mesh(_lineas(p, lineas), line_width=6, name=f"{nombre} lineas", **opciones))
            if con := [(k, s["dibujo"]) for k, s in enumerate(self._revision[2]) if s["dibujo"] and any(s is x for x in senas)]:
                n = np.cumsum([0, *(len(x) for _, (x, _) in con)])
                d = pv.PolyData.from_regular_faces(np.vstack([x for _, (x, _) in con]), np.vstack([t + b for (_, (_, t)), b in zip(con, n)]))
                d.cell_data["hallazgo"] = np.repeat([k for k, _ in con], [len(t) for _, (_, t) in con])
                _adelantar(self.add_mesh(d, name=f"{nombre} dibujo", **opciones))
            if puntos := [s["punto"] for s in senas if s["punto"] is not None]:
                esferas = dict(point_size=16, render_points_as_spheres=True)
                _adelantar(self.add_mesh(pv.PolyData(np.array(puntos)), name=f"{nombre} puntos", **esferas, **opciones))
        self.render()

    def _senas(self, grupo, dibujo=()):
        """Con qué se señala un hallazgo: sus caras, sus líneas y, si es muy chico para verse, un punto."""
        g = self._dibujo
        caras, aristas = ({i for d, i in grupo if d == dim} for dim in (2, 1))
        lineas = g["segmentos"][np.isin(g["arista"], sorted(aristas))]
        if caras:
            t = g["triangles"][np.isin(g["cara"], sorted(caras))]
            lados = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
            unicos, veces = np.unique(lados, axis=0, return_counts=True)
            borde, x = unicos[veces == 1], g["points"][t]
            area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum() / 2
            largo = np.linalg.norm(np.diff(g["points"][borde], axis=1)[:, 0], axis=1).sum()
            if 2 * area < 0.01 * self.talla * largo:  # una cara tan angosta solo se ve por su contorno
                lineas = np.vstack([lineas, borde])
        else:
            t = lineas
        punto = None
        if len(t) or dibujo:
            x = np.asarray(dibujo[0]) if dibujo else g["points"][t].reshape(-1, 3)
            if np.linalg.norm(np.ptp(x, axis=0)) < 0.03 * self.talla:
                punto = x.mean(0)
        return {"faces": caras, "lineas": lineas, "punto": punto, "dibujo": dibujo}

    def _hallazgo_en(self, x, y):
        """El hallazgo bajo el clic. Si varios comparten el lugar, primero uno sin elegir."""
        _, elegidos, senas = self._revision
        # Las líneas y los puntos son difíciles de tocar: cuenta el más cercano.
        cerca = {}
        for k, s in enumerate(senas):
            extremos = self._dibujo["points"][s["lineas"]]
            medios = extremos[:, :1] + (extremos[:, 1:] - extremos[:, :1]) * np.linspace(0, 1, 9)[None, :, None]
            puntos = np.vstack([medios.reshape(-1, 3), *([s["punto"][None]] if s["punto"] is not None else [])])
            if len(puntos):
                px, _ = self._proyectar(puntos)
                d = np.hypot(px[:, 0] - x, px[:, 1] - y).min()
                if d < 14 * self.devicePixelRatioF():
                    cerca[k] = round(float(d), 1), k in elegidos
        if cerca:
            return min(cerca, key=cerca.get)
        toca = None
        for nombre in ("hallados", "confirmados", "hallados dibujo", "confirmados dibujo"):
            actor = self.renderer.actors.get(nombre)
            if actor is None:
                continue
            actor.SetPickable(True)
            celda, punto = self._tocar(x, y, actor)
            actor.SetPickable(False)
            if celda is not None:
                fondo = self._proyectar(punto[None])[1][0]
                if toca is None or fondo < toca[0]:
                    celdas = actor.mapper.dataset.cell_data
                    toca = fondo, "dibujo" in nombre, int(celdas["hallazgo" if "dibujo" in nombre else "cara"][celda])
        if toca is None:
            return None
        if toca[1]:
            return toca[2]
        con = [k for k, s in enumerate(senas) if toca[2] in s["faces"]]
        return next((k for k in con if k not in elegidos), con[0])

    def _pintar_seleccion(self):
        for d in range(4):
            self.remove_actor(f"elegido{d}", render=False)
            ids = [i for dim, i in self.seleccion if dim == d]
            if ids:
                self._resaltar(d, ids, ELEGIDO, f"elegido{d}")
        # Los demás cuerpos se ven a través, para encontrar el elegido aunque esté dentro de otro.
        if a := self._actores.get("faces"):
            hay_mas = len(self._dibujo["bodies"]) > 1
            a.prop.opacity = 0.25 if hay_mas and any(d == 3 for d, _ in self.seleccion) else 1.0
        self.render()

    def elegir(self, elementos):
        self.seleccion = list(elementos)
        if self._dibujo is not None:
            self._pintar_seleccion()

    def apartar(self):
        """Deja a la vista lo elegido, en otro color, y empieza una selección nueva."""
        self.remove_actor("apartado", render=False)
        if self._dibujo is not None and self.seleccion:
            self._resaltar(self.seleccion[0][0], [i for _, i in self.seleccion], CONFIRMADO, "apartado")
        self.elegir([])

    def _mostrar_barras(self, m):
        p = m["points"]
        if not len(p):
            return
        self.talla = float(np.linalg.norm(np.ptp(p, axis=0))) or 1.0
        lineas = m["elements"]
        if m.get("real") and len(lineas):
            forma, sin = _vigas_reales(m, p[lineas].reshape(-1, 3), 2)
            lineas = lineas[sin]
            if forma is not None:
                self.talla = max(self.talla, forma.length)
                self.add_mesh(forma, color=SOLIDO, ambient=0.25, name="vigas", render=False)
                self.add_mesh(forma.extract_feature_edges(30), color=BORDE, line_width=1, name="orillas", render=False)
        if len(lineas):
            self.add_mesh(_lineas(p, lineas), color="#4a6a8a", line_width=5, name="barras", render=False)
        self.add_mesh(pv.PolyData(p), color=BORDE, point_size=9, render_points_as_spheres=True, render=False)
        if m["apoyados"]:
            self.add_mesh(pv.PolyData(p[m["apoyados"]]), color=MARCAS["support"], point_size=18,
                          render_points_as_spheres=True, name="apoyos", render=False)  # fmt: skip
        for n, f in m["cargas"].items():
            if np.linalg.norm(f[:3]) > 0:
                v = f[:3] / np.linalg.norm(f[:3]) * self.talla * 0.12
                self.add_mesh(pv.Arrow(start=p[n] - v, direction=v, scale="auto"), color=MARCAS["load"], render=False)
        if len(p) <= 200:
            self.add_point_labels(
                p, [str(i + 1) for i in range(len(p))], font_size=13, shape=None, always_visible=True, render=False,
                show_points=False, name="numeros",
            )  # fmt: skip

    def _terminar(self, encuadrar):
        if encuadrar:
            self.view_isometric()
            self.reset_camera()
        self.reset_camera_clipping_range()
        self.render()

    # ---- malla --------------------------------------------------------------------
    def mostrar_malla(self, malla, encuadrar=False):
        self.limpiar()
        self._malla = malla
        rejilla = _rejilla(malla)
        rejilla.cell_data["volume"] = _por_celda(malla)
        self.talla = rejilla.length
        self._actores["solido"] = self._agregar_solido(rejilla, dict(color="#cfd8e3"), None, True)
        if faltan := sin_malla(self._malla):
            # Los sólidos que faltan se ven a través, para saber dónde están.
            g = malla["model"]
            si = np.isin(g["cara"], sorted({f for k in faltan for f in g["bodies"][k]["faces"]}))
            caras = pv.PolyData.from_regular_faces(g["points"], g["triangles"][si])
            caras.cell_data["cara"] = g["cara"][si]
            self._actores["faces"] = self.add_mesh(
                caras, color=SOLIDO, opacity=0.25, name="faces", render=False, reset_camera=False,
            )  # fmt: skip
            if len(g["segmentos"]):
                lineas = _lineas(g["points"], g["segmentos"])
                self.add_mesh(lineas, color=BORDE, line_width=1, opacity=0.5, name="edges", render=False)
        self._terminar(encuadrar)

    def _agregar_solido(self, rejilla, opciones, corte, bordes):
        """Dibuja el sólido; `corte` es (eje, fracción) o None."""
        if corte:
            eje, fraccion = corte
            b = np.array(rejilla.bounds).reshape(3, 2)
            k = "xyz".index(eje)
            origen = b.mean(1)
            origen[k] = b[k, 0] + fraccion * (b[k, 1] - b[k, 0])
            rejilla = rejilla.clip(normal=eje, origin=origen, crinkle=bordes)
            if not rejilla.n_cells:
                return None
        cuadratica = bool(np.isin(rejilla.celltypes, [24, 25, 26, 27]).any())
        s = rejilla.extract_surface(nonlinear_subdivision=1 if cuadratica else 0, algorithm="dataset_surface")
        a = self.add_mesh(s, smooth_shading=False, ambient=0.3, name="solido", render=False, **opciones)
        if bordes:
            # Solo los lados de los elementos, no los triángulos con que se dibujan las caras curvas.
            lados = rejilla.extract_surface(nonlinear_subdivision=0, algorithm="dataset_surface").extract_all_edges()
            linea = self.add_mesh(lados, color=BORDE, line_width=1, opacity=0.6, name="lados", render=False,
                                  reset_camera=False)  # fmt: skip
            _adelantar(linea)
        return a

    # ---- resultados -------------------------------------------------------------------
    def escala_automatica(self, r):
        if r["clase"] == "thermal" or not len(r["u"]):
            return 0.0
        mayor = np.linalg.norm(r["u"], axis=1).max()
        puntos = r["points"] if r["clase"] == "barras" else r["mesh"]["points"]
        return 0.08 * float(np.linalg.norm(np.ptp(puntos, axis=0))) / mayor if mayor > 0 else 0.0

    def mostrar_resultado(self, r, campo, escala=0.0, instante=0, bordes=False, corte=None, rango=None, encuadrar=False, real=False):
        anterior = self._resultado
        self.limpiar()
        valores = np.asarray(r["campos"][campo], float)
        todos = valores
        if r["times"] is not None or valores.ndim == 2:
            valores = valores[instante]
        rango = rango or (float(np.nanmin(todos)), float(np.nanmax(todos)))
        if rango[1] - rango[0] <= 1e-9 * max(map(abs, rango)):
            rango = (rango[0] - 0.5e-3 * (abs(rango[0]) or 1), rango[1] + 0.5e-3 * (abs(rango[1]) or 1))
        nombres = NOMBRES_BARRAS if r["clase"] == "barras" else NOMBRES
        colores = dict(
            scalars="valor", cmap=MAPA, clim=rango, n_colors=len(MAPA), show_scalar_bar=True,
            scalar_bar_args=dict(
                title=nombres.get(campo, campo), vertical=True, position_x=0.86, position_y=0.2, height=0.6,
                width=0.07, title_font_size=15, label_font_size=13, color="black", fmt="%.4g", n_labels=7,
            ),
        )  # fmt: skip
        nodo = anterior.get("node") if anterior and anterior["r"] is r else None
        self._resultado = dict(r=r, values=valores, field=campo, escala=escala)
        if r["clase"] == "barras":
            self._resultado_barras(r, campo, valores, escala, colores, real)
        else:
            rejilla = _rejilla(r["mesh"])
            self.talla = rejilla.length
            rejilla.point_data["valor"] = valores
            rejilla.cell_data["celda"] = np.arange(rejilla.n_cells)
            self._resultado["rejilla"] = rejilla
            if r["clase"] == "solido" and escala:
                rejilla.points = rejilla.points + escala * r["u"]
            self._actores["solido"] = self._agregar_solido(rejilla, colores, corte, bordes)
            self._resultado["points"] = np.asarray(rejilla.points)
        if nodo is not None:
            self.leer_nodo(nodo)
        self._terminar(encuadrar)

    def _resultado_barras(self, r, campo, valores, escala, colores, real):
        n = r["por_elemento"]
        ne = len(r["points"]) // n
        self.talla = float(np.linalg.norm(np.ptp(r["points"], axis=0))) or 1.0
        i = np.arange(ne * n).reshape(ne, n)
        pares = np.column_stack([i[:, :-1].ravel(), i[:, 1:].ravel()])
        puntos = r["points"] + (escala * r["u"] if campo == "u" else 0)
        self.add_mesh(_lineas(r["points"], pares), color="#9aa5b1", line_width=2, render=False)
        forma, sin = _vigas_reales(r, r["points"] + escala * r["u"], n) if real else (None, [])
        if forma is not None:
            # El color va sobre las vigas mismas; las que no tienen contorno siguen como línea.
            forma.point_data["valor"] = valores[forma.point_data["eje"]]
            self.add_mesh(forma, ambient=0.3, name="vigas", render=False, **{**colores, "show_scalar_bar": False})
            puntos = r["points"] + escala * r["u"]
            linea = _lineas(puntos, pares)
            if sin:
                self.add_mesh(_lineas(puntos, pares[np.isin(pares[:, 0] // n, sin)]), color="#9aa5b1", line_width=4, render=False)
        elif campo in ("u", "N", "T"):
            linea = _lineas(puntos, pares)
        else:
            # Diagrama perpendicular a cada elemento, como en los libros.
            eje = 1 if campo in ("Vy", "Mz") else 2
            mayor = np.abs(valores).max() or 1.0
            fuera = np.repeat(r["axes"][:, eje], n, axis=0) * (valores / mayor * 0.12 * self.talla)[:, None]
            borde = r["points"] + fuera
            a, b = pares.T
            relleno = pv.PolyData.from_regular_faces(
                np.vstack([r["points"], borde]),
                np.vstack([np.column_stack([a, b, b + ne * n]), np.column_stack([a, b + ne * n, a + ne * n])]),
            )
            relleno.point_data["valor"] = np.tile(valores, 2)
            self.add_mesh(relleno, opacity=0.75, render=False, **{**colores, "show_scalar_bar": False})
            linea = _lineas(borde, pares)
        linea.point_data["valor"] = valores
        self._actores["solido"] = self.add_mesh(linea, line_width=6, name="solido", render=False, **colores)
        self._resultado["points"] = np.asarray(linea.points)

    def _leer(self, x, y):
        """Muestra el valor del nodo más cercano al clic."""
        r, actor = self._resultado, self._actores.get("solido")
        if actor is None:
            return
        celda, punto = self._tocar(x, y, actor, 0.0005 if r["r"]["clase"] != "barras" else 0.01)
        if celda is None:
            return
        if "rejilla" in r:
            # Solo los nodos del elemento tocado: donde dos cuerpos se tocan sin estar unidos hay nodos repetidos.
            nodos = np.array(r["rejilla"].get_cell(int(actor.mapper.dataset.cell_data["celda"][celda])).point_ids)
        else:
            nodos = np.arange(len(r["points"]))
        self.leer_nodo(int(nodos[np.linalg.norm(r["points"][nodos] - punto, axis=1).argmin()]))

    def leer_nodo(self, i):
        r = self._resultado
        r["node"] = i
        original = r["r"]["points"] if r["r"]["clase"] == "barras" else r["r"]["mesh"]["points"]
        self.add_mesh(pv.PolyData(r["points"][i]), color="black", point_size=12, render_points_as_spheres=True,
                      name="sonda", reset_camera=False)  # fmt: skip
        nombres = NOMBRES_BARRAS if r["r"]["clase"] == "barras" else NOMBRES
        lugar = ", ".join(f"{v:.5g}" for v in original[i])
        self.sonda.emit(f"{nombres.get(r['field'], r['field'])} = {r['values'][i]:.6g} at ({lugar})")
