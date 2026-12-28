"""Comandos que la ventana ofrece como formularios. Cada uno escribe una línea del script."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..errores import ErrorModelo
from .guion import TERMICOS, cuantos


@dataclass(frozen=True)
class Campo:
    """tipo: numero, expresion, vector, texto, cuerpo, cuerpos, caras, aristas, puntos, zona,
    archivo, material u opcion. Con `clave` se escribe clave=valor; vacío, se omite."""

    etiqueta: str
    tipo: str = "numero"
    defecto: str = ""
    clave: str = ""
    opciones: tuple = ()
    opcional: bool = False


@dataclass(frozen=True)
class Comando:
    grupo: str
    titulo: str
    metodo: str
    campos: tuple = ()
    base: str = ""  # nombre de la variable que recibe el resultado
    lugar: str = "modelo"
    nota: str = ""
    zonas: tuple = field(default=("caras",))

    @property
    def apartados(self):
        """En qué pestañas de la ventana se ofrece."""
        if self.metodo in TERMICOS:
            return ("termico",)
        return GRUPOS.get(self.grupo, ("estructural",))


GRUPOS = {
    "Crear": ("geometria",),
    "Modificar": ("geometria",),
    "Materiales": ("geometria", "termico", "estructural"),
    "Malla": ("termico", "estructural"),
    "Método de malla": ("termico", "estructural"),
    "Cargas térmicas": ("termico",),
}

C = Campo
_eje = C("Eje", "opcion", '"z"', opciones=('"x"', '"y"', '"z"'))
_tabla = "Un número o una tabla [(temperatura, valor), ...]"
_tiempo = "Un número, una tabla [(tiempo, valor), ...] o una función del tiempo."

SOLIDO = [
    Comando("Crear", "Caja", "caja", (C("Esquina", "vector", "0, 0, 0"), C("Medidas", "vector", "1, 1, 1")), "caja"),
    Comando(
        "Crear", "Cilindro", "cilindro",
        (C("Centro de la base", "vector", "0, 0, 0"), _eje, C("Radio", defecto="0.5"), C("Altura", defecto="1"),
         C("Ángulo", defecto="360", clave="angulo")),
        "cilindro",
    ),
    Comando(
        "Crear", "Cono", "cono",
        (C("Centro de la base", "vector", "0, 0, 0"), C("Eje con su longitud", "vector", "0, 0, 1"),
         C("Radio de la base", defecto="0.5"), C("Radio final", defecto="0")),
        "cono",
    ),
    Comando("Crear", "Esfera", "esfera", (C("Centro", "vector", "0, 0, 0"), C("Radio", defecto="0.5")), "esfera"),
    Comando(
        "Crear", "Toro", "toro",
        (C("Centro", "vector", "0, 0, 0"), C("Radio", defecto="1"), C("Radio del tubo", defecto="0.2")), "toro",
    ),
    Comando(
        "Crear", "Extruir un contorno", "extruir",
        (C("Puntos del contorno", "expresion", "[(0, 0, 0), (1, 0, 0), (0, 1, 0)]"),
         C("Vector", "vector", "0, 0, 1")),
        "extrusion", nota="Los puntos van en orden y están en un mismo plano.",
    ),
    Comando(
        "Crear", "Revolucionar un contorno", "revolucionar",
        (C("Puntos del contorno", "expresion", "[(1, 0, 0), (2, 0, 0), (2, 0, 1), (1, 0, 1)]"),
         C("Punto del eje", "vector", "0, 0, 0"), _eje, C("Ángulo", defecto="360")),
        "revolucion",
    ),
    Comando("Crear", "Importar STEP, IGES o BREP", "importar", (C("Archivo", "archivo"),), "pieza",
            nota="Si el archivo trae varios cuerpos, quedan juntos en una variable."),
    Comando("Modificar", "Unir en un solo cuerpo", "unir", (C("Cuerpos", "cuerpos"),), "union"),
    Comando("Modificar", "Restar", "restar", (C("Cuerpo", "cuerpo"), C("Herramientas", "cuerpos"))),
    Comando("Modificar", "Intersecar", "intersecar", (C("Cuerpo", "cuerpo"), C("Con", "cuerpos"))),
    Comando(
        "Modificar", "Partir con un plano", "partir",
        (C("Cuerpo", "cuerpo"), C("Punto del plano", "vector", "0, 0, 0"),
         C("Normal", "opcion", '"x"', opciones=('"x"', '"y"', '"z"')),
         C("Dejar las partes pegadas", "opcion", "True", "unidos", ("True", "False"))),
        "partes",
    ),
    Comando("Modificar", "Pegar cuerpos que se tocan", "unir_caras", (C("Cuerpos", "cuerpos"),),
            nota="Simula un contacto pegado: cada cuerpo conserva su material."),
    Comando("Modificar", "Redondear aristas", "redondear",
            (C("Cuerpo", "cuerpo"), C("Aristas", "aristas"), C("Radio", defecto="0.1"))),
    Comando("Modificar", "Achaflanar aristas", "achaflanar",
            (C("Cuerpo", "cuerpo"), C("Aristas", "aristas"), C("Distancia", defecto="0.1"))),
    Comando("Modificar", "Mover", "mover", (C("Cuerpos", "cuerpos"), C("Vector", "vector", "1, 0, 0", "vector"))),
    Comando(
        "Modificar", "Girar", "girar",
        (C("Cuerpos", "cuerpos"), C("Punto del eje", "vector", "0, 0, 0", "punto"),
         C("Eje", "opcion", '"z"', "eje", ('"x"', '"y"', '"z"')), C("Ángulo en grados", defecto="90", clave="angulo")),
    ),
    Comando("Modificar", "Copiar", "copiar", (C("Cuerpo", "cuerpo"), C("Vector", "vector", "1, 0, 0")), "copia"),
    Comando("Modificar", "Eliminar", "eliminar", (C("Cuerpos", "cuerpos"),)),
    Comando(
        "Materiales", "Definir un material", "material",
        (C("Nombre", "texto", "acero"), C("E", "expresion", "200e9", "E", opcional=True),
         C("nu", "expresion", "0.3", "nu", opcional=True),
         C("Densidad", "expresion", "", "densidad", opcional=True),
         C("Conductividad", "expresion", "", "conductividad", opcional=True),
         C("Calor específico", "expresion", "", "calor_especifico", opcional=True),
         C("Dilatación", "expresion", "", "dilatacion", opcional=True)),
        nota=_tabla + ". Deja vacío lo que no uses.",
    ),
    Comando("Materiales", "Asignar a cuerpos", "asignar", (C("Material", "material"), C("Cuerpos", "cuerpos"))),
    Comando(
        "Malla", "Ajustes generales", "mallado",
        (C("Tamaño del elemento", defecto="", clave="tamano", opcional=True),
         C("Orden", "opcion", "2", "orden", ("2", "1")),
         C("Elementos por vuelta en curvas", defecto="12", clave="curvatura", opcional=True)),
    ),
    Comando(
        "Malla", "Refinar una zona", "refinar",
        (C("Zona", "zona"), C("Tamaño", defecto="0.05"), C("Distancia de transición", clave="alcance", opcional=True)),
    ),
    Comando(
        "Malla", "Dividir aristas", "dividir_aristas",
        (C("Aristas", "aristas"), C("Divisiones", defecto="10"),
         C("Razón entre elementos", clave="progresion", opcional=True),
         C("Concentrar hacia", "opcion", '"extremos"', "hacia", ('"extremos"', '"centro"'), True)),
        nota="Con una razón mayor que 1, por ejemplo 1.3, los elementos crecen al alejarse de los extremos, del centro "
        "o de una selección que escribas, como m.caras(x=0).",
    ),
    Comando(
        "Malla", "Capas delgadas junto a caras", "capas",
        (C("Caras", "caras"), C("Espesor de la primera", defecto="0.01"), C("Capas", defecto="4", clave="n"),
         C("Crecimiento", defecto="1.3", clave="crecimiento"), C("Cuerpo", "cuerpo", "", "cuerpo", opcional=True)),
        nota="Van hacia adentro del cuerpo. Indica el cuerpo solo si dos comparten la cara.",
    ),
    Comando(
        "Malla", "Triángulos o cuadriláteros", "forma_caras",
        (C("Caras", "caras"), C("Forma", "opcion", '"cuadrilateros"', opciones=('"cuadrilateros"', '"triangulos"')),
         C("Método", "opcion", "None", "algoritmo", ("None", '"delaunay"', '"frontal"', '"adaptado"', '"cuadros"'))),
        nota="Un cuerpo de tetraedros se une a los cuadriláteros con pirámides.",
    ),
    Comando(
        "Método de malla", "Automática: hexaedros donde se pueda", "malla_automatica",
        (C("Cuerpos", "cuerpos", opcional=True),
         C("Probar también el barrido", "opcion", "True", "barrido", ("True", "False"))),
        nota="Malla ordenada si el cuerpo tiene seis caras de cuatro lados, barrido si se puede repetir una cara, y "
        "tetraedros en los demás. Sin elegir cuerpos vale para todos.",
    ),
    Comando(
        "Método de malla", "Hexaedros ordenados", "estructurar",
        (C("Cuerpo", "cuerpo"), C("Divisiones en x", defecto="10"), C("Divisiones en y", defecto="4"),
         C("Divisiones en z", defecto="4"),
         C("Razón entre elementos x, y, z", "vector", "", "progresion", opcional=True),
         C("Desde los dos extremos en", "opcion", '""', "extremos", ('""', '"x"', '"y"', '"z"', '"xy"', '"xz"', '"yz"',
                                                                    '"xyz"'))),
        nota="El cuerpo debe tener seis caras de cuatro lados. Una razón de 1.3, 1, 1 concentra los elementos hacia la "
        "x menor.",
    ),
    Comando(
        "Método de malla", "Barrido por capas", "barrer",
        (C("Cuerpo", "cuerpo"), C("Capas", clave="capas", opcional=True),
         C("Cara de origen", "caras", clave="desde", opcional=True),
         C("Razón entre capas", clave="progresion", opcional=True),
         C("Elementos", "opcion", '"hexaedros"', "elementos", ('"hexaedros"', '"prismas"'))),
        nota="Repite la malla de una cara hasta la opuesta, en línea recta o girando: placas con agujeros, tubos, discos.",
    ),
    Comando(
        "Método de malla", "Tetraedros", "tetraedros",
        (C("Cuerpos", "cuerpos", opcional=True),
         C("Método", "opcion", '"delaunay"', "algoritmo", ('"delaunay"', '"frontal"', '"hxt"'))),
        nota="Delaunay es el más resistente, Frontal da elementos más parejos y HXT es el más rápido en mallas grandes.",
    ),
    Comando(
        "Método de malla", "Hexaedros en cualquier forma", "dividir_en_hexaedros",
        (C("Cuerpos", "cuerpos", opcional=True),),
        nota="Avanzado: parte cada tetraedro en cuatro hexaedros. Quedan deformados; úsalo si necesitas hexaedros y no "
        "sirven los otros métodos.",
    ),
    Comando(
        "Apoyos y cargas", "Apoyo", "apoyo",
        (C("Zona", "zona"),
         C("Tipo", "opcion", '"fijo"', opciones=('"fijo"', '"normal"', '"ux"', '"uy"', '"uz"', '"ux uy"', '"ux uz"',
                                                 '"uy uz"'))),
        nota='"normal" solo impide moverse perpendicular a la cara: sirve para la simetría.',
    ),
    Comando(
        "Apoyos y cargas", "Desplazamiento impuesto", "apoyo",
        (C("Zona", "zona"), C("ux", clave="ux", opcional=True), C("uy", clave="uy", opcional=True),
         C("uz", clave="uz", opcional=True)),
    ),
    Comando("Apoyos y cargas", "Presión", "presion", (C("Caras", "caras"), C("Presión", "expresion", "1e6")),
            nota="Positiva empuja hacia adentro."),
    Comando("Apoyos y cargas", "Fuerza total", "fuerza", (C("Caras o puntos", "zona"), C("Fuerza", "vector", "0, 0, -1000"))),
    Comando("Apoyos y cargas", "Fuerza por área", "traccion", (C("Caras", "caras"), C("Tracción", "vector", "0, 0, -1e6"))),
    Comando("Apoyos y cargas", "Momento", "momento", (C("Caras", "caras"), C("Momento", "vector", "0, 0, 100"))),
    Comando("Apoyos y cargas", "Gravedad", "gravedad", (C("Aceleración", "vector", "0, 0, -9.81"),),
            nota="Necesita la densidad de los materiales."),
    Comando("Cargas térmicas", "Temperatura fija", "temperatura", (C("Zona", "zona"), C("Temperatura", "expresion", "100")),
            nota=_tiempo),
    Comando(
        "Cargas térmicas", "Convección", "conveccion",
        (C("Caras", "caras"), C("Coeficiente h", "expresion", "10"), C("Temperatura del fluido", "expresion", "20"),
         C("h cambia con", "opcion", '"tiempo"', "segun", ('"tiempo"', '"superficie"', '"pelicula"', '"diferencia"'))),
        nota=_tiempo + ' Con "superficie", "pelicula" (media con el fluido) o "diferencia" (entre las dos), la tabla '
        "de h va por temperatura.",
    ),
    Comando("Cargas térmicas", "Flujo por área", "flujo_calor", (C("Caras", "caras"), C("Flujo", "expresion", "1000")),
            nota="Positivo entra al sólido. " + _tiempo),
    Comando("Cargas térmicas", "Calor total", "calor", (C("Caras", "caras"), C("Calor", "expresion", "100")),
            nota="Positivo entra al sólido. " + _tiempo),
    Comando("Cargas térmicas", "Calor generado", "generacion", (C("Cuerpo", "cuerpo"), C("Calor por volumen", "expresion", "1e5")),
            nota=_tiempo),
    Comando(
        "Temperaturas", "Usar unas temperaturas", "aplicar_temperatura",
        (C("Resultado térmico o temperatura", "expresion", "termico"),
         C("Temperatura sin esfuerzos", defecto="20", clave="sin_esfuerzos"),
         C("Instante", clave="tiempo", opcional=True)),
        lugar="acoplar", nota="Las lleva a la malla estructural. Sin instante se usa el último de un transitorio.",
    ),
    Comando(
        "Resolver", "Análisis estructural", "resolver",
        (C("Hexaedros lineales", "opcion", '"mejorada"', "formulacion", ('"mejorada"', '"bbar"', '"completa"')),),
        "resultado", "final",
    ),
    Comando("Resolver", "Temperatura permanente", "resolver_termico", (), "termico", "final"),
    Comando(
        "Resolver", "Temperatura transitoria", "resolver_transitorio",
        (C("Duración", defecto="10"), C("Pasos", defecto="20"), C("Temperatura inicial", defecto="20", clave="inicial"),
         C("Método", "opcion", '"euler"', "metodo", ('"euler"', '"crank-nicolson"'))),
        "termico", "final",
    ),
]  # fmt: skip

BARRAS = [
    Comando(
        "Propiedades", "Material", "material",
        (C("Nombre", "texto", "acero"), C("E", defecto="200e9"), C("nu", defecto="0.3", clave="nu")),
    ),
    Comando(
        "Propiedades", "Sección rectangular", "seccion_rectangular",
        (C("Nombre", "texto", "viga"), C("Ancho b", defecto="0.2"), C("Peralte h", defecto="0.4")),
    ),
    Comando(
        "Propiedades", "Sección circular o tubo", "seccion_circular",
        (C("Nombre", "texto", "tubo"), C("Diámetro", defecto="0.1"), C("Diámetro interior", defecto="0")),
    ),
    Comando(
        "Propiedades", "Sección general", "seccion",
        (C("Nombre", "texto", "perfil"), C("A", defecto="0.01"), C("Iy", defecto="1e-5", clave="Iy"),
         C("Iz", defecto="1e-4", clave="Iz"), C("J", defecto="1e-6", clave="J"),
         C("cy", clave="cy", opcional=True), C("cz", clave="cz", opcional=True)),
    ),
    Comando("Estructura", "Nodo", "nodo", (C("x", defecto="0"), C("y", defecto="0"), C("z", defecto="0")), "n"),
    Comando(
        "Estructura", "Viga", "viga",
        (C("Nodo inicial", "expresion", "1"), C("Nodo final", "expresion", "2"), C("Material", "material"),
         C("Sección", "seccion"),
         C("Hacia dónde va el peralte", "vector", "0, 0, 1", "eje_y", opcional=True),
         C("Articulada en", "opcion", "None", "articulado", ("None", '"i"', '"j"', '"ambos"'))),
        nota="El peralte h va en esa dirección. En columnas usa 1, 0, 0. En un modelo plano déjalo vacío.",
    ),
    Comando(
        "Estructura", "Barra de armadura", "barra",
        (C("Nodo inicial", "expresion", "1"), C("Nodo final", "expresion", "2"), C("Material", "material"),
         C("Sección", "seccion")),
    ),
    Comando(
        "Apoyos y cargas", "Apoyo", "apoyo",
        (C("Nodo", "expresion", "1"),
         C("Tipo", "opcion", '"fijo"', opciones=('"fijo"', '"articulado"', '"ux"', '"uy"', '"uz"', '"uy uz"'))),
    ),
    Comando(
        "Apoyos y cargas", "Carga en un nodo", "carga",
        (C("Nodo", "expresion", "2"), *(C(g, clave=g, opcional=True) for g in ("fx", "fy", "fz", "mx", "my", "mz"))),
    ),
    Comando(
        "Apoyos y cargas", "Carga distribuida", "carga_distribuida",
        (C("Elemento", "expresion", "1"), C("Fuerza por longitud", "vector", "0, 0, -1000")),
    ),
    Comando("Resolver", "Análisis estructural", "resolver", (), "resultado", "final"),
]  # fmt: skip


def escribir(comando, valores, modelo, variable=""):
    """La línea de script de un comando con el texto de cada campo."""
    partes = []
    for c, v in zip(comando.campos, valores):
        v = v.strip()
        if not v:
            if c.opcional:
                continue
            raise ErrorModelo(f"falta: {c.etiqueta}")
        if c.tipo in ("texto", "archivo"):
            v = repr(v).replace("'", '"') if not set("\"'\\") & set(v) else repr(v)
        elif c.tipo == "vector" and cuantos(v) > 1:
            v = f"({v})"
        if cuantos(v) != 1 and not (c.tipo == "cuerpos" and cuantos(v)):
            raise ErrorModelo(f"{c.etiqueta}: no se entiende {v!r}")
        partes.append(f"{c.clave}={v}" if c.clave else v)
    orden = f"{modelo}.{comando.metodo}({', '.join(partes)})"
    return f"{variable} = {orden}" if variable else orden
