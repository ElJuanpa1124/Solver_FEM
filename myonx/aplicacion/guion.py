"""Cambios al texto del script: parámetros, comandos nuevos y plantillas."""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

from ..errores import ModelError

TERMICOS = ("solve_thermal", "solve_transient")
LEEN = ("material", "apply_temperature", "import_cad")  # comandos que leen archivos
CALCULO = ("solve", *TERMICOS, "generate_mesh", "mesh", "quality")

SOLIDO = (
    '"""New model. Use consistent units, for example N, mm and MPa."""\n\n'
    "from myonx import SolidModel\n\nm = SolidModel()\n"
)
BARRAS = (
    '"""New structure. Use consistent units, for example N, m and Pa."""\n\n'
    "from myonx import FrameModel\n\nm = FrameModel()\n"
)


@dataclass
class Parametro:
    """Un número asignado a una variable al principio del script."""

    nombre: str
    texto: str
    linea: int  # desde 1
    inicio: int  # columna en caracteres
    fin: int


def _arbol(codigo):
    try:
        return ast.parse(codigo)
    except (SyntaxError, ValueError):
        return None


def _columna(linea, n):
    """El módulo ast cuenta bytes; aquí se cuentan caracteres."""
    return len(linea.encode("utf-8")[:n].decode("utf-8", "ignore"))


def es_numero(texto):
    try:
        return isinstance(ast.literal_eval(texto.strip()), (int, float)) and texto.strip() not in ("True", "False")
    except (ValueError, SyntaxError):
        return False


def parametros(codigo):
    """Las asignaciones `nombre = número` y `a, b = 1, 2` del nivel principal."""
    arbol, lineas, r = _arbol(codigo), codigo.split("\n"), []
    for s in arbol.body if arbol else ():
        if not isinstance(s, ast.Assign) or len(s.targets) != 1:
            continue
        a, b = s.targets[0], s.value
        pares = [(a, b)]
        if isinstance(a, ast.Tuple) and isinstance(b, ast.Tuple) and len(a.elts) == len(b.elts):
            pares = zip(a.elts, b.elts)
        for x, v in pares:
            if isinstance(x, ast.Name) and v.lineno == v.end_lineno:
                linea = lineas[v.lineno - 1]
                i, f = _columna(linea, v.col_offset), _columna(linea, v.end_col_offset)
                if es_numero(linea[i:f]):
                    r.append(Parametro(x.id, linea[i:f], v.lineno, i, f))
    return r


def cambiar_parametro(codigo, p: Parametro, texto):
    lineas = codigo.split("\n")
    linea = lineas[p.linea - 1]
    lineas[p.linea - 1] = linea[: p.inicio] + texto + linea[p.fin :]
    return "\n".join(lineas)


def cuantos(texto):
    """Cuántos argumentos forma el texto dentro de una llamada; 0 si no se entiende."""
    try:
        # compile rechaza lo que ast.parse deja pasar, como un argumento con nombre repetido.
        arbol = compile(f"f({texto}\n)", "field", "eval", ast.PyCF_ONLY_AST)
        compile(f"f({texto}\n)", "field", "eval")
        compile(f"f({texto})", "field", "eval")  # un comentario al final se comería el paréntesis
    except (SyntaxError, ValueError):
        return 0
    f = arbol.body
    if "\n" in texto or not isinstance(f, ast.Call) or not isinstance(f.func, ast.Name) or f.keywords:
        return 0
    return 0 if any(isinstance(a, ast.Starred) for a in f.args) else len(f.args)


def nombre_libre(codigo, base):
    """`base`, o `base2`, `base3`... si ya se usa."""
    try:
        # Lo que está en un texto o un comentario no cuenta: m.analisis("termico") no ocupa el nombre termico.
        usados = {t.string for t in tokenize.generate_tokens(io.StringIO(codigo).readline) if t.type == tokenize.NAME}
    except (tokenize.TokenError, SyntaxError):
        usados = set(re.findall(r"\w+", codigo))
    n, nombre = 1, base
    while nombre in usados:
        n += 1
        nombre = f"{base}{n}"
    return nombre


def _bloques(s):
    """Los bloques de sentencias de un if, for, while, with o try; ninguno si define algo."""
    if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    r = [getattr(s, n) for n in ("body", "orelse", "finalbody") if getattr(s, n, None)]
    return r + [h.body for h in getattr(s, "handlers", ())]


def _sentencias(bloque):
    for s in bloque:
        yield s
        for b in _bloques(s):
            yield from _sentencias(b)


def variable_del_modelo(codigo):
    """(variable, "solido" o "barras") del primer modelo que crea el script, o None.

    No cuenta los que se crean dentro de una función: ahí no se puede agregar una línea.
    """
    arbol = _arbol(codigo)
    for s in _sentencias(arbol.body if arbol else ()):
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and isinstance(s.targets[0], ast.Name):
            f = s.value.func
            clase = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if clase in ("SolidModel", "FrameModel"):
                return s.targets[0].id, "solido" if clase == "SolidModel" else "barras"
    return None


def _llama(s, nombres):
    """Si la sentencia llama a un método al ejecutarse, no solo al definir una función."""
    if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return False
    if isinstance(s, ast.Attribute) and s.attr in nombres:
        return True
    return any(_llama(n, nombres) for n in ast.iter_child_nodes(s))


def _malla_aparte(s):
    """Si lo único que calcula la sentencia es la malla de unos sólidos: `m.mallar(pieza)`."""
    con_cuerpos = {n.func for n in ast.walk(s) if isinstance(n, ast.Call) and n.args}
    llamadas = [n for n in ast.walk(s) if isinstance(n, ast.Attribute) and n.attr in CALCULO]
    return bool(llamadas) and all(n.attr == "generate_mesh" and n in con_cuerpos for n in llamadas)


def _define(s, variable):
    """Si la sentencia asigna la variable, sin contar los bloques que tenga dentro."""
    destinos = s.targets if isinstance(s, ast.Assign) else [getattr(s, "target", None)]
    return any(isinstance(n, ast.Name) and n.id == variable for d in destinos if d is not None for n in ast.walk(d))


def _bloque_de(bloque, variable):
    """(bloque, posición siguiente a la que define la variable), o None."""
    for k, s in enumerate(bloque):
        if _define(s, variable) and isinstance(s, (ast.Assign, ast.AnnAssign)):
            return bloque, k + 1
        for b in _bloques(s):
            if r := _bloque_de(b, variable):
                return r
    return None


def _usa_funciones(s, funciones):
    """Si llama a una función del script que hace un cálculo."""
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funciones for n in ast.walk(s))


def _primera_linea(s):
    return min([s.lineno, *(d.lineno for d in getattr(s, "decorator_list", ()))])


APARTADOS = {
    "thermal": "# ---- Thermal analysis: mesh, loads and solution ----",
    "structural": "# ---- Structural analysis: mesh, supports, loads and solution ----",
}


def _marcas(bloque, desde, variable):
    """[(posición, análisis)] de cada `m.analisis("...")` del bloque."""
    r = []
    for k, s in enumerate(bloque[desde:], desde):
        c = s.value if isinstance(s, ast.Expr) else None
        if (
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "analysis"
            and isinstance(c.func.value, ast.Name) and c.func.value.id == variable
            and len(c.args) == 1 and isinstance(c.args[0], ast.Constant)
        ):  # fmt: skip
            r.append((k, c.args[0].value))
    return r


def _retroceder(lineas, en):
    """Sube sobre los comentarios y renglones vacíos que hay antes de una línea."""
    while en > 0 and (not lineas[en - 1].strip() or lineas[en - 1].lstrip().startswith("#")):
        en -= 1
    return en


def _en_apartado(codigo, lineas, bloque, desde, orden, lugar, variable, apartado, es_principal):
    """Dónde va la orden en un script con apartados, o que todavía se puede dividir en ellos.

    Devuelve (posición, líneas nuevas), o None si el script calcula sin usar `analisis`.
    """
    marcas = _marcas(bloque, desde, variable)
    if not marcas and apartado == "thermal" and es_principal:
        # Un script que solo calcula esfuerzos se divide en apartados: el térmico va antes de su cálculo.
        # Lo que ya ajustó de la malla vale para los dos.
        def calcula(s, nombres):
            return _llama(s, nombres) or _usa_funciones(s, _que_calculan(bloque, nombres))

        k = next((k for k in range(desde, len(bloque)) if calcula(bloque[k], CALCULO)), None)
        if k is not None and not any(calcula(s, TERMICOS) for s in bloque):
            en = _primera_linea(bloque[k]) - 1
            while en > 0 and lineas[en - 1].lstrip().startswith("#"):
                en -= 1
            nuevas = [APARTADOS["thermal"], f'{variable}.analysis("thermal")', orden, ""]
            return en, [*nuevas, APARTADOS["structural"], f'{variable}.analysis("structural")']
    if not marcas:
        if apartado == "geometria" or not es_principal or any(_llama(s, CALCULO) for s in bloque[desde:]):
            return None
        funciones = [s for s in bloque if isinstance(s, ast.FunctionDef) and _llama_dentro(s)]
        if any(_usa_funciones(s, {f.name for f in funciones}) for s in bloque[desde:]):
            return None

    def linea(k):
        """Primera línea de la sentencia k; al final del bloque, la siguiente a la última."""
        if k < len(bloque):
            return _primera_linea(bloque[k]) - 1
        return len(lineas) if es_principal else bloque[-1].end_lineno

    if apartado == "geometria":
        inicio, fin = desde, marcas[0][0]
    else:
        propias = [i for i, (_, a) in enumerate(marcas) if a == apartado]
        if not propias:
            nuevas = [APARTADOS[apartado], f'{variable}.analysis("{apartado}")', orden]
            otra = next((k for k, a in marcas if a == "structural"), None) if apartado == "thermal" else None
            if otra is None:
                return linea(len(bloque)), ["", *nuevas]
            return _retroceder(lineas, linea(otra)), ["", *nuevas]
        i = propias[-1]
        inicio, fin = marcas[i][0] + 1, marcas[i + 1][0] if i + 1 < len(marcas) else len(bloque)
    if lugar != "final":
        # Cada sólido mallado aparte usa los ajustes que tiene antes: lo nuevo va después de él.
        calculo = next((k for k in range(inicio, fin) if _llama(bloque[k], CALCULO) and not _malla_aparte(bloque[k])), None)
        if calculo is not None:
            if calculo and bloque[calculo - 1].end_lineno == bloque[calculo].lineno and marcas:
                raise ModelError(
                    f"on line {bloque[calculo].lineno} the solution shares the line with another statement; put "
                    "them on separate lines"
                )
            en = linea(calculo)
            while en > 0 and lineas[en - 1].lstrip().startswith("#"):
                en -= 1
            return en, [orden]
    en = linea(fin)
    return (_retroceder(lineas, en) if fin < len(bloque) else en), [orden]


def _que_calculan(bloque, nombres):
    """Nombres de las funciones del script que llaman a alguno de esos métodos."""
    funciones = [s for s in bloque if isinstance(s, ast.FunctionDef)]
    return {f.name for f in funciones if any(isinstance(n, ast.Attribute) and n.attr in nombres for n in ast.walk(f))}


def _llama_dentro(f):
    return any(isinstance(n, ast.Attribute) and n.attr in CALCULO for n in ast.walk(f))


def sin_estructural(codigo, variable="m"):
    """El script sin el apartado estructural: de qué dependen la malla y el resultado térmicos."""
    arbol = _arbol(codigo)
    if arbol is None:
        return codigo
    lineas = codigo.split("\n")
    marcas = _marcas(arbol.body, 0, variable)
    for i in reversed(range(len(marcas))):
        k, a = marcas[i]
        if a == "structural":
            fin = arbol.body[marcas[i + 1][0]].lineno - 1 if i + 1 < len(marcas) else len(lineas)
            del lineas[arbol.body[k].lineno - 1 : fin]
    return "\n".join(x.rstrip() for x in lineas if x.strip() and not x.lstrip().startswith("#"))


def resultados_termicos(codigo):
    """[(variable, si es transitorio)] de los cálculos térmicos del script."""
    r = {}
    for s in _sentencias(getattr(_arbol(codigo), "body", ())):
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name):
            f = getattr(s.value, "func", None)
            if isinstance(f, ast.Attribute) and f.attr in TERMICOS:
                r[s.targets[0].id] = f.attr == "solve_transient"
    return list(r.items())


def temperatura_actual(codigo, variable="m"):
    """Los textos de los argumentos del paso de temperaturas que ya tiene el script."""
    s = _paso_de_temperaturas(_arbol(codigo), variable)
    if s is None:
        return {}
    c = s.value
    r = dict(zip(("source", "stress_free", "time"), c.args)) | {k.arg: k.value for k in c.keywords if k.arg}
    return {k: ast.get_source_segment(codigo, v) for k, v in r.items()}


def _paso_de_temperaturas(arbol, variable):
    """La sentencia `m.aplicar_temperatura(...)` del último apartado estructural, o None."""
    encontrado = _bloque_de(arbol.body, variable) if arbol else None
    bloque, desde = encontrado or ([], 0)
    marcas = _marcas(bloque, desde, variable)
    # Solo el del último apartado estructural, si hay apartados.
    inicio = max([k for k, a in marcas if a == "structural"], default=len(bloque) if marcas else desde)
    for s in bloque[inicio:]:
        c = s.value if isinstance(s, ast.Expr) else None
        if (
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "apply_temperature"
            and isinstance(c.func.value, ast.Name) and c.func.value.id == variable
        ):  # fmt: skip
            return s
    return None


def poner_temperatura(codigo, orden, variable="m"):
    """Escribe el paso de temperaturas al análisis estructural; reemplaza el que ya hubiera."""
    s = _paso_de_temperaturas(_arbol(codigo), variable)
    if s is not None:
        return _cambiar_sentencia(codigo, s, orden)
    return insertar(codigo, orden, "acoplar", variable, "structural")


ARGUMENTOS_MATERIAL = (
    "name", "E", "nu", "density", "conductivity", "specific_heat", "expansion", "T_expansion",
)  # fmt: skip


def _definicion_de_material(codigo, variable, nombre):
    """La última sentencia `m.material("nombre", ...)` del nivel del modelo, o None."""
    arbol = _arbol(codigo)
    encontrado = _bloque_de(arbol.body, variable) if arbol else None
    bloque, desde = encontrado or ([], 0)
    for s in reversed(bloque[desde:]):
        c = s.value if isinstance(s, ast.Expr) else None
        if (
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "material"
            and isinstance(c.func.value, ast.Name) and c.func.value.id == variable
            and not any(isinstance(a, ast.Starred) for a in c.args) and all(k.arg for k in c.keywords)
        ):  # fmt: skip
            de = dict(zip(ARGUMENTOS_MATERIAL, c.args)) | {k.arg: k.value for k in c.keywords}
            if isinstance(de.get("name"), ast.Constant) and de["name"].value == nombre:
                return s, de
    return None


def _en_un_renglon(texto):
    """Una expresión en un solo renglón, sin sus comentarios y con sus textos intactos."""
    if "\n" not in texto:
        return texto
    partes, fin = [], (1, 0)
    for t in tokenize.generate_tokens(io.StringIO(f"({texto})").readline):
        if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER):
            continue
        junto = t.start == fin or t.string in "),]}" or (partes and partes[-1] in ("(", "[", "{"))
        partes += [t.string] if junto else [" ", t.string]
        fin = t.end
    return "".join(partes)[1:-1]


def mover_rutas(codigo, antes, ahora):
    """Corrige las rutas relativas de los archivos que lee el script cuando cambia de carpeta.

    Devuelve (código, [rutas cambiadas]). Solo cambia las que existen junto al script en `antes`.
    """
    arbol, lineas, cambios = _arbol(codigo), codigo.split("\n"), []
    for n in ast.walk(arbol) if arbol else ():
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in LEEN):
            continue
        con_nombre = n.func.attr == "material"  # su primer argumento es el nombre, no un archivo
        for v in (*n.args[con_nombre:], *(k.value for k in n.keywords if not (con_nombre and k.arg == "name"))):
            if not (isinstance(v, ast.Constant) and isinstance(v.value, str) and v.lineno == v.end_lineno):
                continue
            try:
                ruta = antes / v.value
                if Path(v.value).is_absolute() or not ruta.is_file() or (ahora / v.value).is_file():
                    continue
            except (OSError, ValueError):
                continue
            cambios.append((v, ruta.resolve().as_posix()))
    for v, ruta in sorted(cambios, key=lambda x: (x[0].lineno, x[0].col_offset), reverse=True):
        x = lineas[v.lineno - 1]
        lineas[v.lineno - 1] = x[: _columna(x, v.col_offset)] + json.dumps(ruta, ensure_ascii=False) + x[_columna(x, v.end_col_offset) :]
    return "\n".join(lineas), [r for _, r in cambios]


def leer_material(codigo, variable, nombre):
    """{argumento: texto} de un material del script, o None si no está en una sentencia sencilla."""
    d = _definicion_de_material(codigo, variable, nombre)
    return d and {k: _en_un_renglon(ast.get_source_segment(codigo, v)) for k, v in d[1].items() if k != "name"}


def poner_material(codigo, orden, variable, nombre):
    """Escribe un material; si ya estaba en el script, cambia su definición en el mismo lugar."""
    d = _definicion_de_material(codigo, variable, nombre)
    if d is None:
        return insertar(codigo, orden, "model", variable, "geometria")
    return _cambiar_sentencia(codigo, d[0], orden)


def _cambiar_sentencia(codigo, s, orden):
    lineas = codigo.split("\n")
    primera, ultima = lineas[s.lineno - 1], lineas[s.end_lineno - 1]
    resto = ultima.encode()[s.end_col_offset :].decode()
    lineas[s.lineno - 1 : s.end_lineno] = [primera[: _columna(primera, s.col_offset)] + orden + resto]
    return "\n".join(lineas), s.lineno


APARTE = ("generate_mesh", "clear_mesh")


def mallas_aparte(codigo, variable="m", apartado=""):
    """Los sólidos que el script deja mallados aparte en ese análisis, en orden."""
    r = {}
    for _, metodo, solidos in _mallas_aparte(codigo, variable, apartado):
        for x in solidos:
            r.pop(x, None)
        if metodo == "generate_mesh":
            r.update(dict.fromkeys(solidos))
    return list(r)


def _mallas_aparte(codigo, variable, apartado, solo_propias=False):
    """[(sentencia, método, sólidos)] de las sentencias del nivel del modelo que mallan o quitan sólidos.

    Las que están antes de los apartados valen para los dos análisis; con `solo_propias` no se cuentan.
    Los sólidos son None si la sentencia no es una llamada sencilla, por ejemplo un ciclo.
    """
    arbol = _arbol(codigo)
    encontrado = _bloque_de(arbol.body, variable) if arbol else None
    bloque, desde = encontrado or ([], 0)
    marcas, r, actual = dict(_marcas(bloque, desde, variable)), [], ""
    for k, s in enumerate(bloque[desde:], desde):
        actual = marcas.get(k, actual)
        if (apartado and actual not in ("", apartado)) or (solo_propias and marcas and not actual):
            continue
        c = s.value if isinstance(s, ast.Expr) else None
        if (
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in APARTE and c.args
            and isinstance(c.func.value, ast.Name) and c.func.value.id == variable
        ):  # fmt: skip
            r.append((s, c.func.attr, [ast.get_source_segment(codigo, a) for a in c.args]))
        elif solo_propias and _llama(s, APARTE):
            r.append((s, "", None))
    return r


def _quitar_sentencia(codigo, s):
    """El script sin una sentencia, con lo demás que haya en sus renglones."""
    lineas = codigo.split("\n")
    antes = lineas[s.lineno - 1].encode()[: s.col_offset].decode()
    despues = lineas[s.end_lineno - 1].encode()[s.end_col_offset :].decode()
    resto = re.sub(r"^\s*;?\s*", "", despues)
    if not resto or resto.startswith("#"):
        antes = re.sub(r"\s*;\s*$", "", antes)
        resto = f"  {resto}" if resto and antes.strip() else resto
    lineas[s.lineno - 1 : s.end_lineno] = [antes + resto] * bool((antes + resto).strip())
    nuevo = "\n".join(lineas)
    return nuevo if _arbol(nuevo) else codigo


def _sin_lo_ultimo(codigo, solidos, variable, apartado):
    """Quita las últimas mallas aparte que solo son de esos sólidos.

    Las que tienen después la malla de otro sólido se quedan: ese otro usa sus nodos en las caras
    que comparten, y sin ella cambiaría.
    """
    while propias := _mallas_aparte(codigo, variable, apartado, True):
        s, _, suyos = propias[-1]
        if suyos is None or not set(suyos) <= set(solidos):
            break
        nuevo = _quitar_sentencia(codigo, s)
        if nuevo == codigo:
            break
        codigo = nuevo
    return codigo


def mallar_aparte(codigo, solidos, variable="m", apartado=""):
    """Agrega la malla de unos sólidos, con los ajustes que hay hasta ahora. Devuelve lo mismo que `insertar`."""
    codigo = _sin_lo_ultimo(codigo, solidos, variable, apartado)
    return insertar(codigo, f"{variable}.generate_mesh({', '.join(solidos)})", "model", variable, apartado)


def quitar_malla(codigo, solidos, variable="m", apartado=""):
    """Quita la malla aparte de unos sólidos sin cambiar la de los demás. Devuelve lo mismo que `insertar`."""
    codigo = _sin_lo_ultimo(codigo, solidos, variable, apartado)
    quedan = [x for x in mallas_aparte(codigo, variable, apartado) if x in solidos]
    if not quedan:
        return codigo, None
    return insertar(codigo, f"{variable}.clear_mesh({', '.join(quedan)})", "model", variable, apartado)


def insertar(codigo, orden, lugar="model", variable="m", apartado=""):
    """Agrega una línea al script. Devuelve (código, número de la línea nueva).

    lugar: "modelo" la pone después de crear el modelo y antes de su primer cálculo, para
    que cuente en él; "acoplar", después del último cálculo térmico; "final", al final.
    apartado: "geometria", "termico" o "estructural". Si el script usa `analisis`, la orden va
    en ese apartado; si todavía no calcula nada, el apartado se crea.
    """
    lineas = codigo.rstrip().split("\n") if codigo.strip() else []
    arbol = _arbol(codigo)
    if arbol is None:
        raise ModelError("the script has a syntax error; fix it before adding commands")
    encontrado = _bloque_de(arbol.body, variable)
    if encontrado is None:
        raise ModelError(f"the script does not define {variable} outside a function; write the command by hand")
    bloque, desde = encontrado
    resto = bloque[desde:]
    if apartado:
        principal = bloque is arbol.body
        lugar_nuevo = _en_apartado(codigo, lineas, bloque, desde, orden, lugar, variable, apartado, principal)
        if lugar_nuevo:
            en, nuevas = lugar_nuevo
            sangria = "" if principal else lineas[bloque[0].lineno - 1][: bloque[0].col_offset]
            lineas[en:en] = [sangria + x if x else x for x in nuevas]
            return "\n".join(lineas) + "\n", en + nuevas.index(orden) + 1
        if apartado == "structural" and lugar == "model":
            lugar = "tras el térmico"  # después del cálculo térmico, para no cambiarlo

    def linea_de(sentencias, nombres, con_funciones=False):
        return next(
            (
                _primera_linea(s) - 1
                for s in sentencias
                if (_llama(s, nombres) and (apartado == "geometria" or not _malla_aparte(s)))
                or (con_funciones and _usa_funciones(s, _que_calculan(arbol.body, nombres)))
            ),
            None,
        )

    fin = bloque[-1].end_lineno
    if lugar == "model":
        en = linea_de(resto, CALCULO, True)
    elif lugar in ("acoplar", "tras el térmico"):
        con_termico = _que_calculan(arbol.body, TERMICOS)
        termicos = [k for k, s in enumerate(resto) if _llama(s, TERMICOS) or _usa_funciones(s, con_termico)]
        en = linea_de(resto[termicos[-1] + 1 if termicos else 0 :], ("solve",), True)
        if en is None and linea_de(resto, ("solve",), True) is not None:
            # Los esfuerzos se calculan antes que las temperaturas o en el mismo ciclo o función.
            if lugar == "acoplar":
                raise ModelError(
                    "the script does not solve for stresses after the temperatures; write apply_temperature by "
                    "hand before the solve that must use them"
                )
            en = linea_de(resto, CALCULO, True)
    else:
        en = None
    if en is None:
        # Al final del nivel principal quedan también los comentarios; en un bloque, no.
        en = len(lineas) if bloque is arbol.body else fin
    else:
        # Antes del comentario que describe el cálculo.
        while en > 0 and lineas[en - 1].lstrip().startswith("#"):
            en -= 1
    sangria = lineas[bloque[0].lineno - 1][: bloque[0].col_offset] if bloque is not arbol.body else ""
    orden = sangria + orden
    lineas.insert(en, orden)
    return "\n".join(lineas) + "\n", en + 1
