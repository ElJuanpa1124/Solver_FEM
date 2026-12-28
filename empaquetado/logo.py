"""Dibuja el logo de Myon-X: un álabe de turbina calculado con el propio programa.

Uso, desde la carpeta del proyecto: python empaquetado/logo.py
"""

import math
import sys
from pathlib import Path

import gmsh
import numpy as np
import pyvista as pv
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).parents[1]))
from estructural.geometria import ModeloSolido  # noqa: E402

DESTINO = Path(__file__).parents[1] / "recursos"
ALTO = 1.5
TALLA = 0.055 if "--rapido" not in sys.argv else 0.12


def perfil(cuerda, grueso, comba, giro, n=26):
    """Contorno de un álabe: línea media en arco con un espesor que se afila hacia atrás."""
    s = (1 - np.cos(np.linspace(0, math.pi, n))) / 2
    e = grueso * 5 * (0.2969 * np.sqrt(s) - 0.126 * s - 0.3516 * s**2 + 0.2843 * s**3 - 0.1015 * s**4) + 0.012 * s
    media, pendiente = comba * 4 * s * (1 - s), comba * 4 * (1 - 2 * s)
    a = np.arctan(pendiente)
    arriba = np.column_stack([s - e * np.sin(a), media + e * np.cos(a)])
    abajo = np.column_stack([s + e * np.sin(a), media - e * np.cos(a)])
    p = (np.vstack([arriba[::-1], abajo[1:]]) - [0.45, comba * 0.6]) * cuerda
    c, d = math.cos(giro), math.sin(giro)
    return p @ np.array([[c, d], [-d, c]])


def alabe(m):
    def crear():
        o, vueltas = gmsh.model.occ, []
        for z, cuerda, giro in ((0.0, 1.0, 0.0), (0.5, 0.98, 0.04), (1.0, 0.96, 0.08), (ALTO, 0.94, 0.12)):
            p = [o.addPoint(x, y, z) for x, y in perfil(cuerda, 0.2, 0.15, 0.3 + giro)]
            vueltas.append(o.addCurveLoop([o.addSpline(p), o.addLine(p[-1], p[0])]))
        solido = o.addThruSections(vueltas, makeSolid=True)
        o.synchronize()
        return [i for d, i in solido if d == 3]

    return m._nuevo(crear, "álabe")


def raiz(m):
    """Plataforma con sus dos alas y raíz de abeto, extruidas a lo largo de x."""
    lado = [(0.52, 0.0), (0.52, -0.12), (0.30, -0.16), (0.24, -0.32), (0.36, -0.42), (0.36, -0.50), (0.19, -0.58),
            (0.19, -0.64), (0.27, -0.72), (0.27, -0.79), (0.13, -0.88)]  # fmt: skip
    contorno = [(-0.62, y, z) for y, z in lado] + [(-0.62, -y, z) for y, z in reversed(lado)]
    base = m.extruir(contorno, (1.24, 0, 0))
    alas = [m.caja((-0.78, -0.46, -0.10), (0.16, 0.92, 0.05)), m.caja((0.62, -0.46, -0.10), (0.16, 0.92, 0.05))]
    return m.unir(base, *alas)


m = ModeloSolido()
pieza = m.unir(raiz(m), alabe(m))
# Conductos de enfriamiento: siguen la línea media a media altura.
c, d = math.cos(0.36), math.sin(0.36)
conductos = []
for x, radio in ((0.14, 0.048), (0.29, 0.06), (0.45, 0.052), (0.6, 0.036)):
    u, v = 0.97 * (x - 0.45), 0.97 * (0.6 * x * (1 - x) - 0.09)
    centro = u * c - v * d, u * d + v * c
    conductos.append((centro, radio))
    m.restar(pieza, m.cilindro((*centro, 0.15), "z", radio, 3))
m.material("níquel", E=200e3, nu=0.3, conductividad=22.0)
m.mallado(TALLA, curvatura=20)
# Gas caliente en el álabe y raíz fría.
frias = m.caras(radio=conductos[0][1])
for _, radio in conductos[1:]:
    frias = frias + m.caras(radio=radio)
m.conveccion(m.caras(dentro=((-2, -2, -0.02), (2, 2, 2))) - frias, 150.0, 1000.0)
m.conveccion(frias, 190.0, 420.0)
m.conveccion(m.caras(dentro=((-2, -2, -0.9), (2, 2, -0.3))), 400.0, 450.0)
r = m.resolver_termico()
print(r.resumen())
T = r.temperatura()

b = r.malla.bloques[0]
rejilla = pv.UnstructuredGrid({pv.CellType.QUADRATIC_TETRA: b.con[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]}, r.malla.nodos)
rejilla["T"] = T
s = rejilla.extract_surface(nonlinear_subdivision=2, algorithm="dataset_surface")
p = pv.Plotter(off_screen=True, window_size=(2048, 2048))
p.enable_parallel_projection()
p.enable_anti_aliasing("ssaa")
p.add_mesh(s, scalars="T", cmap="jet", n_colors=12, show_scalar_bar=False, ambient=0.62, diffuse=0.45, specular=0.1)
orillas = s.extract_feature_edges(28, boundary_edges=False, non_manifold_edges=False, manifold_edges=False)
p.add_mesh(orillas, color="#10151c", line_width=9, render_lines_as_tubes=False)
p.camera_position = [(-3.2, -4.6, 2.6), (0, 0, 0.38), (0, 0, 1)]
p.reset_camera()
p.camera.zoom(0.95)
imagen = Image.fromarray(p.screenshot(transparent_background=True, return_img=True))
imagen = imagen.crop(imagen.getbbox())
lado = round(max(imagen.size) * 1.06)
cuadro = Image.new("RGBA", (lado, lado))
cuadro.paste(imagen, ((lado - imagen.width) // 2, (lado - imagen.height) // 2))
DESTINO.mkdir(exist_ok=True)
cuadro.resize((1024, 1024), Image.LANCZOS).save(DESTINO / "logo.png")


def icono(n):
    """El logo en n píxeles con un contorno blanco, para que se vea sobre un fondo oscuro."""
    grande, borde = 8 * n, 8 * max(1.0, n / 40)
    dentro = round(grande - 2 * borde)
    pieza = cuadro.crop(cuadro.getbbox())
    escala = dentro / max(pieza.size)
    pieza = pieza.resize([round(x * escala) for x in pieza.size], Image.LANCZOS)
    r = Image.new("RGBA", (grande, grande))
    r.paste(pieza, ((grande - pieza.width) // 2, (grande - pieza.height) // 2))
    lejos = distance_transform_edt(np.asarray(r)[..., 3] < 128)
    fondo = np.full((grande, grande, 4), 255, np.uint8)
    fondo[..., 3] = 255 * np.clip(borde - lejos, 0, 1)
    return Image.alpha_composite(Image.fromarray(fondo), r).resize((n, n), Image.LANCZOS)


iconos = [icono(n) for n in (256, 128, 64, 48, 32, 24, 16)]
iconos[0].save(DESTINO / "logo.ico", sizes=[i.size for i in iconos], append_images=iconos[1:])

# Portada: el logo con el nombre, para la pantalla de inicio.
from PIL import ImageDraw, ImageFont  # noqa: E402

fondo = Image.new("RGB", (1500, 840), "#ffffff")
chico = cuadro.resize((800, 800), Image.LANCZOS)
fondo.paste(chico, (-55, 20), chico)
dibujo = ImageDraw.Draw(fondo)
# Michroma, con licencia OFL 1.1 (empaquetado/fuentes/OFL.txt). Solo tiene un grosor: el nombre lleva un trazo extra.
letra = str(Path(__file__).parent / "fuentes" / "Michroma-Regular.ttf")
azul, gris = "#101a33", "#4a5568"
dibujo.text((690, 390), "Myon-X", font=ImageFont.truetype(letra, 143), fill=azul, anchor="ls", stroke_width=2, stroke_fill=azul)
for y, renglon in ((500, "Thermomechanical"), (576, "structural analysis")):
    dibujo.text((694, y), renglon, font=ImageFont.truetype(letra, 53), fill=gris, anchor="ls")
fondo.save(DESTINO / "portada.png", optimize=True)
