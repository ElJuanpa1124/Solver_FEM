# Myon-X

<img src="recursos/portada.png" alt="Myon-X, Thermomechanical structural analysis" width="480">

An open code FEM static strucutral software for student and research analisis

Motor de análisis estático lineal con barras, vigas y sólidos 3D, y análisis térmico de sólidos, manejado con scripts de Python.

```
pip install -e ".[desarrollo]"
myonx --validate --detail
myonx ejemplos/parametric_truss.py
pytest
```

## Aplicación de escritorio

`myonx-app` abre la ventana (`pip install -e ".[app]"`). En Windows, cada prueba de GitHub Actions deja el instalador en el archivo `instalador-windows`. La guía está en [docs/guia.md](docs/guia.md).

- Todo lo que haces en la ventana escribe una línea en el script, así que el modelo siempre se puede repetir, editar y guardar.
- Las pestañas Geometry, Thermal y Structural separan el trabajo. Los materiales se definen una sola vez, en Geometry. Cada análisis tiene su malla, y la sección Temperature mapping interpola las temperaturas en la malla estructural.
- Cada propiedad de un material es una constante o un archivo de puntos con encabezado, y su curva se puede ver.
- Al resolver un script guardado, la consola y los resultados quedan en la carpeta `<script>_results`, junto a él.
- El programa y sus comandos están en inglés. Los scripts de la versión 0.5, en español, se convierten al abrirlos o ejecutarlos.
- Haz clic en cuerpos, caras, aristas o puntos de la vista 3D para usarlos en un comando. El panel Model resalta un cuerpo por su nombre y filtra la lista.
- Messages muestra en tiempo real cada comando, la salida de Gmsh y el avance de los cálculos.
- La pestaña Parameters muestra los números con nombre del script. Al cambiar uno, el modelo se rehace.
- F5 dibuja la geometría, F6 la malla y F7 resuelve. Con clic derecho sobre un sólido se malla solo ese. Esc detiene el cálculo.
- En los resultados, haz clic para leer un valor.

## Barras y vigas

- `FrameModel("plane")`: armaduras y marcos en X-Y. `FrameModel("grid")`: estructura en X-Y cargada en Z. `FrameModel()`: 3D.
- Usa cualquier sistema de unidades coherente (N, m, Pa o kN, m, kPa).
- El eje local `x` va del nodo i al j. `Iz` flexiona en el plano local x-y e `Iy` en el x-z. Si no das `y_axis`, el eje local `y` es horizontal.
- Las reacciones son las fuerzas del apoyo sobre la estructura.

## Sólidos 3D

`SolidModel` reúne geometría, malla, cargas y solución. Hay ejemplos en `ejemplos/solid_bracket.py`, `ejemplos/split_block.py` y `ejemplos/mesh_methods.py`.

| Tarea | Comandos |
|---|---|
| Crear | `box` `cylinder` `elliptic_cylinder` `cone` `sphere` `torus` `extrude` `revolve` `import_cad` (STEP, IGES, BREP) |
| Modificar | `unite` `subtract` `intersect` `split` `bond` `fillet` `chamfer` `move` `rotate` `copy` `delete` |
| Seleccionar | `faces` `edges` `points`, con filtros como `x="max"`, `normal="z"`, `radius=5`, `inside=...`, y las operaciones `+` `-` `&` |
| Mallar | `mesh_settings` (tamaño, orden, curvatura) `refine` (cara, arista, punto, cuerpo, caja o esfera) `divide_edges` `inflation` `face_mesh` `generate_mesh` (todo o solo unos cuerpos) `clear_mesh` `quality` |
| Elegir el método de malla | `automatic_mesh` `mapped_mesh` (hexaedros ordenados) `sweep_mesh` (hexaedros o prismas) `tetrahedra` (Delaunay, Frontal o HXT) `split_into_hexahedra` |
| Cargar | `support` `pressure` `traction` `force` `moment` `gravity` |
| Resultados | `field` `values` `maximum` `at` `reaction` `summary` `save_vtk` (ParaView) |

- Dos cuerpos que se tocan no están pegados hasta usar `bond`. No hay contacto con separación ni fricción.
- Elementos: tetraedros, hexaedros, prismas y pirámides, lineales o cuadráticos. Los hexaedros ordenados piden cuerpos de seis caras; `split` ayuda a obtenerlos. Las pirámides unen hexaedros con tetraedros.
- Gmsh genera la geometría y la malla. Su licencia es GPL 2 o posterior, y se aplica al programa cuando se distribuye con ella.

## Análisis térmico

El mismo `SolidModel` calcula temperaturas y las pasa al análisis estructural. El ejemplo es `ejemplos/brake_disk.py`.

| Tarea | Comandos |
|---|---|
| Cargar | `temperature` `convection` `heat_flux` `heat_flow` `heat_generation` `clear_thermal_loads` |
| Resolver | `solve_thermal` (permanente) `solve_transient` |
| Pasar al modelo estructural | `apply_temperature` y luego `solve` |
| Resultados | `temperature` `heat_flux` `field` `history` `at` `maximum` `summary` `nodal_heat` `save_vtk` |

- `E`, `nu`, `density`, `conductivity`, `specific_heat` y `expansion` pueden ser un número, una tabla `[(temperatura, valor), ...]` o un archivo. Fuera de la tabla se usa el valor del extremo.
- La dilatación es el coeficiente medio (secante) medido desde la temperatura sin esfuerzos. Si tu tabla parte de otra temperatura, dala en `T_expansion`.
- Las cargas térmicas pueden cambiar con el tiempo: una tabla `[(tiempo, valor), ...]` o una función del tiempo.
- `h` también puede depender de la temperatura: `m.convection(faces, [(0, 5), (50, 12)], 20, varies_with="difference")`. Las opciones son la temperatura de la `"surface"`, la de la `"film"` (media entre superficie y fluido) y la `"difference"` entre ambas. Fuera de la tabla se usa el valor del extremo.
- Tras un cambio brusco, un paso de tiempo muy corto para el tamaño de los elementos da temperaturas fuera del rango posible. El resultado lo avisa en `warnings` y en `summary`.
- Con `m.analysis("thermal")` y `m.analysis("structural")`, cada análisis conserva sus ajustes de malla y su malla. Las temperaturas se toman por posición: si mueves un cuerpo, calcúlalas de nuevo. No hay radiación.
