"""Pasa a inglés los scripts escritos con los comandos en español de las versiones 0.5 y anteriores.

Solo cambia lo que es del programa: comandos, argumentos con nombre y opciones. Las variables, los
textos y los comentarios de quien escribió el script quedan como estaban.

Lo que no se puede reconocer leyendo el texto (una opción guardada en una variable, argumentos en un
diccionario, otro archivo del usuario que importa `estructural`) se atiende al ejecutar: las clases
aceptan también los nombres anteriores (`con_nombres_viejos`, `admitir_importacion`).
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.machinery
import re
import sys

VIEJO = "estructural"
CLASES = {
    "Modelo": "FrameModel", "ModeloSolido": "SolidModel", "Resultados": "FrameResults", "Cuerpo": "Body",
    "Seleccion": "Selection", "ErrorModelo": "ModelError", "ErrorPrecision": "PrecisionError",
    "Mecanismo": "MechanismError", "ResultadosSolido": "SolidResults", "ResultadosGeometria": "GeometryResults",
    "ResultadosTermicos": "ThermalResults",
}  # fmt: skip
MODULOS = {"modelo": "model", "malla": "mesh", "capas": "layers", "barrido": "sweep"}
# Opciones que van como texto: comando o comandos, y sus valores.
OPCIONES = {
    "Modelo": {"espacial": "space", "plano": "plane", "emparrillado": "grid"},
    "viga": {"ambos": "both"},
    "apoyo": {"fijo": "fixed", "articulado": "pinned"},
    "analisis": {"termico": "thermal", "estructural": "structural"},
    "dividir_aristas": {"extremos": "ends", "centro": "center"},
    "barrer": {"hexaedros": "hexahedra", "prismas": "prisms"},
    "forma_caras": {
        "cuadrilateros": "quadrilaterals", "triangulos": "triangles", "adaptado": "meshadapt", "cuadros": "packing",
    },
    "conveccion": {"tiempo": "time", "superficie": "surface", "pelicula": "film", "diferencia": "difference"},
    "resolver": {
        "mejorada": "enhanced", "completa": "full", "directo": "direct", "iterativo": "iterative",
    },
}  # fmt: skip
IGUALES = {"material"}  # comandos que se llaman igual, con argumentos que sí cambian
CALIDAD = {"minima": "minimum", "media": "mean", "malos": "poor", "elementos": "elements"}
METODOS = {
    "achaflanar": "chamfer", "analisis": "analysis", "aplicar_temperatura": "apply_temperature", "apoyo": "support",
    "apoyo_elastico": "spring_support", "aristas": "edges", "asignar": "assign", "avisos": "warnings", "barra":
    "truss", "barrer": "sweep_mesh", "caja": "box", "calidad": "quality", "calor": "heat_flow", "calor_nodal":
    "nodal_heat", "campo": "field", "capas": "inflation", "caras": "faces", "carga": "load", "carga_distribuida":
    "distributed_load", "centro": "center", "cerrar": "close", "cilindro": "cylinder", "cilindro_eliptico":
    "elliptic_cylinder", "cono": "cone", "conveccion": "convection", "copiar": "copy", "cuerpos": "bodies",
    "desplazamiento": "displacement", "diagrama": "diagram", "dividir_aristas": "divide_edges",
    "dividir_en_hexaedros": "split_into_hexahedra", "ejes": "axes", "elementos": "elements", "eliminar": "delete",
    "en": "at", "equilibrio": "equilibrium", "es_transitorio": "is_transient", "esfera": "sphere", "esfuerzo":
    "stress", "estructurar": "mapped_mesh", "esfuerzos_elemento": "element_stresses", "exportar": "export_cad", "extruir": "extrude", "flujo": "heat_flux",
    "flujo_calor": "heat_flux", "forma_caras": "face_mesh", "fuerza": "force", "fuerzas": "forces", "generacion":
    "heat_generation", "girar": "rotate", "gravedad": "gravity", "guardar_csv": "save_csv", "guardar_vtk":
    "save_vtk", "historia": "history", "importar": "import_cad", "intersecar": "intersect", "malla": "mesh",
    "malla_automatica": "automatic_mesh", "mallado": "mesh_settings", "mallar": "generate_mesh", "materiales":
    "materials", "maximo": "maximum", "medida": "measure", "modelo": "model", "momento": "moment", "mover": "move",
    "nodo": "node", "nodo_cercano": "nearest_node", "nodos": "nodes", "nombre": "name", "partir": "split",
    "presion": "pressure", "puntos": "points", "quitar_cargas_termicas": "clear_thermal_loads", "quitar_malla":
    "clear_mesh", "reaccion": "reaction", "reacciones": "reactions", "redondear": "fillet", "refinar": "refine",
    "reiniciar_malla": "reset_mesh", "resolver": "solve", "resolver_termico": "solve_thermal",
    "resolver_transitorio": "solve_transient", "restar": "subtract", "resumen": "summary", "revolucionar":
    "revolve", "seccion": "section", "seccion_circular": "circular_section", "seccion_rectangular":
    "rectangular_section", "secciones": "sections", "tamano": "size", "temperatura": "temperature", "tetraedros":
    "tetrahedra", "tiempos": "times", "tipo": "kind", "toro": "torus", "traccion": "traction", "unir": "unite",
    "unir_caras": "bond", "valores": "values", "viga": "beam", "volumen": "volume",
}  # fmt: skip
ARGUMENTOS = {
    **METODOS,
    "T_ambiente": "T_ambient", "T_dilatacion": "T_expansion", "agujeros": "holes", "alcance": "transition",
    "algoritmo": "algorithm", "altura": "height", "angulo": "angle", "archivo": "file", "articulado": "hinged",
    "barrido": "sweep", "calor_especifico": "specific_heat", "capas": "layers", "carpeta": "folder", "cerca":
    "near", "conductividad": "conductivity", "conservar": "keep", "contorno": "profile", "cortante": "shear",
    "crecimiento": "growth", "cuerpo": "body", "curvatura": "curvature", "d_interior": "inner_d", "densidad":
    "density", "dentro": "inside", "desde": "source", "dilatacion": "expansion", "direccion": "direction",
    "distancia": "distance", "duracion": "duration", "eje": "axis", "eje_y": "y_axis", "elemento": "element",
    "espesor": "thickness", "esquina": "corner", "extremos": "ends", "forma": "shape", "formulacion": "formulation",
    "fuente": "source", "guardar": "save_every", "hacia": "toward", "hexaedros": "hexahedra", "inicial": "initial",
    "interiores": "internal", "medidas": "dimensions", "metodo": "method", "minimo": "min_size", "orden": "order",
    "pasos": "steps", "progresion": "ratio", "punto": "point", "q_final": "q_end", "radio": "radius", "radio1":
    "radius1", "radio2": "radius2", "radio_tubo": "tube_radius", "radio_x": "radius_x", "radio_y": "radius_y",
    "segun": "varies_with", "sin_esfuerzos": "stress_free", "tiempo": "time", "unidad": "unit", "unidos": "bonded",
    "zona": "region",
}  # fmt: skip


# Comentarios que escribía la ventana al separar los análisis.
COMENTARIOS = {
    "# ---- Análisis térmico: su malla, sus cargas y su cálculo ----":
    "# ---- Thermal analysis: mesh, loads and solution ----",
    "# ---- Análisis estructural: su malla, sus apoyos, sus cargas y su cálculo ----":
    "# ---- Structural analysis: mesh, supports, loads and solution ----",
}  # fmt: skip


def es_viejo(codigo):
    return bool(re.search(rf"^\s*(from\s+|import\s+([\w. ]+,\s*)*){VIEJO}\b", codigo, re.M))


def convertir(codigo):
    """El script con los comandos en inglés; el mismo texto si no es de una versión anterior."""
    if not es_viejo(codigo):
        return codigo
    try:
        arbol = ast.parse(codigo)
    except (SyntaxError, ValueError):
        return codigo
    nuevo = _Conversion(codigo, arbol).hacer()
    for a, b in COMENTARIOS.items():
        nuevo = nuevo.replace(a, b)
    return nuevo


class _Conversion:
    def __init__(self, codigo, arbol):
        self.arbol, self.renglones = arbol, codigo.split("\n")
        self.bytes = codigo.encode("utf-8")
        self.inicio = [0]
        for r in self.renglones:
            self.inicio.append(self.inicio[-1] + len(r.encode("utf-8")) + 1)
        self.cambios = {}  # {(desde, hasta) en bytes: texto nuevo}
        self.clases, self.ajenos, self.propios = {}, set(), set()

    def hacer(self):
        nodos = list(ast.walk(self.arbol))
        self._leer_nombres(nodos)
        for n in nodos:
            if isinstance(n, ast.ImportFrom):
                self._importacion(n)
            elif isinstance(n, ast.Import):
                self._nombre_del_modulo(n)
            elif isinstance(n, ast.Name) and n.id in self.clases:
                self._cambiar(n.lineno, n.col_offset, n.id, self.clases[n.id])
            elif isinstance(n, ast.Name) and n.id == VIEJO and self.con_modulo:
                self._cambiar(n.lineno, n.col_offset, VIEJO, "myonx")
            elif isinstance(n, ast.Call):
                self._llamada(n)
            elif isinstance(n, ast.Subscript):
                self._calidad(n)
        for n in nodos:
            if isinstance(n, ast.Attribute):
                self._atributo(n)
        partes, fin = [], 0
        for (a, b), nuevo in sorted(self.cambios.items()):
            partes += [self.bytes[fin:a], nuevo.encode("utf-8")]
            fin = b
        return b"".join([*partes, self.bytes[fin:]]).decode("utf-8")

    def _leer_nombres(self, nodos):
        self.con_modulo = False
        for n in nodos:
            if isinstance(n, ast.ImportFrom):
                del_programa = (n.module or "").split(".")[0] == VIEJO
                for a in n.names:
                    if not del_programa:
                        self.ajenos.add(a.asname or a.name)
                    elif a.name in CLASES and not a.asname:
                        self.clases[a.name] = CLASES[a.name]
                    elif a.name == "*":
                        self.clases.update(CLASES)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] != VIEJO:
                        self.ajenos.add(a.asname or a.name.split(".")[0])
                    elif not a.asname:
                        self.con_modulo = True
            elif isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "namedtuple":
                for x in ast.walk(n):
                    if isinstance(x, ast.Constant) and isinstance(x.value, str):
                        self.propios.update(x.value.replace(",", " ").split())
            elif isinstance(n, ast.ClassDef):
                # Lo que define una clase del script no es un comando del programa.
                for x in ast.walk(n):
                    if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.propios.add(x.name)
                    elif isinstance(x, ast.Attribute) and isinstance(x.ctx, ast.Store):
                        self.propios.add(x.attr)
                    elif isinstance(x, ast.AnnAssign) and isinstance(x.target, ast.Name):
                        self.propios.add(x.target.id)

    def _cambiar(self, linea, columna, viejo, nuevo):
        a = self.inicio[linea - 1] + columna
        b = a + len(viejo.encode("utf-8"))
        if self.bytes[a:b] == viejo.encode("utf-8"):
            self.cambios[a, b] = nuevo

    def _importacion(self, n):
        modulo = (n.module or "").split(".")
        if modulo[0] != VIEJO or n.level:
            return
        a, b = self.inicio[n.lineno - 1] + n.col_offset, self.inicio[n.end_lineno - 1] + n.end_col_offset
        texto = self.bytes[a:b].decode("utf-8")
        nuevo = ".".join(["myonx", *(MODULOS.get(x, x) for x in modulo[1:])])
        texto = re.sub(rf"^from\s+{re.escape(n.module)}", f"from {nuevo}", texto)
        cabeza, nombres = texto.split("import", 1)
        nombres = re.sub(r"[A-Za-z]\w*", lambda g: CLASES.get(g[0]) or MODULOS.get(g[0], g[0]), nombres)
        self.cambios[a, b] = f"{cabeza}import{nombres}"

    def _nombre_del_modulo(self, n):
        for a in n.names:
            partes = a.name.split(".")
            if partes[0] == VIEJO:
                nuevo = ".".join(["myonx", *(MODULOS.get(x, x) for x in partes[1:])])
                self._cambiar(a.lineno, a.col_offset, a.name, nuevo)

    def _ajeno(self, n):
        """Si un objeto es de otra biblioteca, como np o math."""
        while isinstance(n, (ast.Attribute, ast.Call, ast.Subscript)):
            n = n.func if isinstance(n, ast.Call) else n.value
        return isinstance(n, ast.Name) and n.id in self.ajenos

    def _comando(self, f):
        """Nombre del comando o clase del programa al que llama, o None."""
        if isinstance(f, ast.Name):
            return next((k for k, v in CLASES.items() if f.id == k and self.clases.get(f.id) == v), None)
        if isinstance(f, ast.Attribute) and not self._ajeno(f) and f.attr not in self.propios:
            return f.attr if f.attr in METODOS or f.attr in CLASES or f.attr in IGUALES else None
        return None

    def _llamada(self, n):
        c = self._comando(n.func)
        if c is None:
            return
        for k in n.keywords:
            if k.arg in ARGUMENTOS:
                self._cambiar(k.lineno, k.col_offset, k.arg, ARGUMENTOS[k.arg])
        validos = OPCIONES.get(c)
        if validos:
            for v in (*n.args, *(k.value for k in n.keywords)):
                self._textos(v, validos)

    def _textos(self, nodo, validos):
        """Cambia los textos que son una opción, también dentro de una lista o un if en línea."""
        for x in [nodo] if isinstance(nodo, ast.Constant) else ast.iter_child_nodes(nodo):
            if isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value in validos:
                a = self.inicio[x.lineno - 1] + x.col_offset + 1
                b = a + len(x.value.encode("utf-8"))
                if self.bytes[a:b] == x.value.encode("utf-8"):
                    self.cambios[a, b] = validos[x.value]
            elif isinstance(x, (ast.Tuple, ast.List, ast.IfExp)):
                self._textos(x, validos)

    def _calidad(self, n):
        """m.calidad["minima"], o q["minima"] si q es la calidad de la malla."""
        if isinstance(n.slice, ast.Constant) and n.slice.value in CALIDAD:
            v = n.value
            if self._es_calidad(v) or (isinstance(v, ast.Name) and v.id in self._calidades()):
                self._textos(n.slice, CALIDAD)

    @staticmethod
    def _es_calidad(v):
        v = v.func if isinstance(v, ast.Call) else v
        return isinstance(v, ast.Attribute) and v.attr == "calidad"

    def _calidades(self):
        if not hasattr(self, "_de_calidad"):
            self._de_calidad = {
                x.id
                for n in ast.walk(self.arbol)
                if isinstance(n, ast.Assign) and self._es_calidad(n.value)
                for x in n.targets
                if isinstance(x, ast.Name)
            }
        return self._de_calidad

    def _atributo(self, n):
        if self._ajeno(n) or n.attr in self.propios:
            return
        nuevo = METODOS.get(n.attr) or CLASES.get(n.attr) or (MODULOS.get(n.attr) if self.con_modulo else None)
        if nuevo:
            fin = n.end_col_offset - len(n.attr.encode("utf-8"))
            self._cambiar(n.end_lineno, fin, n.attr, nuevo)


# ---- nombres anteriores al ejecutar -------------------------------------------------------------
def argumentos_nuevos(k):
    """Los argumentos con nombre de una llamada, con sus nombres actuales."""
    return {ARGUMENTOS.get(n, n): v for n, v in k.items()}


class Calidad(dict):
    """La calidad de la malla; también se puede pedir con las claves anteriores."""

    def __missing__(self, clave):
        if clave in CALIDAD:
            return self[CALIDAD[clave]]
        raise KeyError(clave)


def con_nombres_viejos(clase):
    """Hace que una clase entienda también los métodos, argumentos y opciones de la versión 0.5."""
    opciones = {METODOS.get(k, "__init__"): v for k, v in OPCIONES.items() if k not in CLASES or CLASES[k] == clase.__name__}
    for nombre, f in list(vars(clase).items()):
        if callable(f) and not isinstance(f, type) and (nombre == "__init__" or nombre[0] != "_"):
            setattr(clase, nombre, _traducida(f, opciones.get(nombre, {})))

    def __getattr__(self, nombre):
        nuevo = METODOS.get(nombre, nombre)
        if nuevo == nombre:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {nombre!r}", name=nombre, obj=self)
        return getattr(self, nuevo)

    if "__getattr__" not in vars(clase):
        clase.__getattr__ = __getattr__
    return clase


def _traducida(f, opciones):
    @functools.wraps(f)
    def metodo(*a, **k):
        if opciones:
            a = [opciones.get(v, v) if isinstance(v, str) else v for v in a]
            k = {n: opciones.get(v, v) if isinstance(v, str) else v for n, v in k.items()}
        return f(*a, **(argumentos_nuevos(k) if k else k))

    return metodo


class _ModuloViejo:
    """Encuentra `estructural` si nadie más lo tiene: lo importan los archivos de apoyo de un script."""

    @staticmethod
    def find_spec(nombre, ruta=None, destino=None):
        if nombre.split(".")[0] == VIEJO:
            return importlib.machinery.ModuleSpec(nombre, _ModuloViejo, is_package=True)

    @staticmethod
    def create_module(spec):
        return None

    @staticmethod
    def exec_module(modulo):
        _, *resto = modulo.__name__.split(".")
        actual = importlib.import_module(".".join(["myonx", *(MODULOS.get(x, x) for x in resto)]))

        def buscar(nombre):
            nuevo = CLASES.get(nombre, nombre)
            for lugar in (actual, *(importlib.import_module(f"myonx.{x}") for x in ("errores", "geometria", "solidos", "termico"))):
                if hasattr(lugar, nuevo) and not nombre.startswith("__"):
                    return getattr(lugar, nuevo)
            raise AttributeError(f"module {modulo.__name__!r} has no attribute {nombre!r}")

        modulo.__getattr__ = buscar
        modulo.__all__ = ["Modelo", "ModeloSolido", "Resultados", "ErrorModelo", "ErrorPrecision", "Mecanismo"]


def admitir_importacion():
    if _ModuloViejo not in sys.meta_path:
        sys.meta_path.append(_ModuloViejo)
