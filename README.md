# Myon-X

<img src="recursos/portada.png" alt="Myon-X, Thermomechanical structural analysis" width="480">

An open code FEM static strucutral software for student and research analisis

Motor de análisis estático lineal con barras, vigas y sólidos 3D, y análisis térmico de sólidos, manejado con scripts de Python.

```
pip install -e ".[desarrollo]"
estructural --validar --detalle
estructural ejemplos/armadura_parametrica.py
pytest
```

## Aplicación de escritorio

`estructural-app` abre la ventana (`pip install -e ".[app]"`). En Windows, cada prueba de GitHub Actions deja el instalador en el archivo `instalador-windows`. La guía está en [docs/guia.md](docs/guia.md).

- Todo lo que haces en la ventana escribe una línea en el script, así que el modelo siempre se puede repetir, editar y guardar.
- Las pestañas Geometría, Térmico y Estructural separan el trabajo. Cada análisis tiene su malla, y un botón interpola las temperaturas en la malla estructural.
- Haz clic en cuerpos, caras, aristas o puntos de la vista 3D para usarlos en un comando. El panel Modelo resalta un cuerpo por su nombre y filtra la lista.
- Mensajes muestra en tiempo real cada comando, la salida de Gmsh y el avance de los cálculos.
- La pestaña Parámetros muestra los números con nombre del script. Al cambiar uno, el modelo se rehace.
- F5 dibuja la geometría, F6 la malla y F7 resuelve. Con clic derecho sobre un sólido se malla solo ese. Esc detiene el cálculo.
- En los resultados, haz clic para leer un valor.

## Barras y vigas

- `Modelo("plano")`: armaduras y marcos en X-Y. `Modelo("emparrillado")`: estructura en X-Y cargada en Z. `Modelo()`: 3D.
- Usa cualquier sistema de unidades coherente (N, m, Pa o kN, m, kPa).
- El eje local `x` va del nodo i al j. `Iz` flexiona en el plano local x-y e `Iy` en el x-z. Si no das `eje_y`, el eje local `y` es horizontal.
- Las reacciones son las fuerzas del apoyo sobre la estructura.

## Sólidos 3D

`ModeloSolido` reúne geometría, malla, cargas y solución. Hay ejemplos en `ejemplos/mensula_solida.py`, `ejemplos/bloque_partido.py` y `ejemplos/malla_por_metodos.py`.

| Tarea | Comandos |
|---|---|
| Crear | `caja` `cilindro` `cilindro_eliptico` `cono` `esfera` `toro` `extruir` `revolucionar` `importar` (STEP, IGES, BREP) |
| Modificar | `unir` `restar` `intersecar` `partir` `unir_caras` `redondear` `achaflanar` `mover` `girar` `copiar` `eliminar` |
| Seleccionar | `caras` `aristas` `puntos`, con filtros como `x="max"`, `normal="z"`, `radio=5`, `dentro=...`, y las operaciones `+` `-` `&` |
| Mallar | `mallado` (tamaño, orden, curvatura) `refinar` (cara, arista, punto, cuerpo, caja o esfera) `dividir_aristas` `capas` `forma_caras` `mallar` (todo o solo unos cuerpos) `quitar_malla` `calidad` |
| Elegir el método de malla | `malla_automatica` `estructurar` (hexaedros ordenados) `barrer` (hexaedros o prismas) `tetraedros` (Delaunay, Frontal o HXT) `dividir_en_hexaedros` |
| Cargar | `apoyo` `presion` `traccion` `fuerza` `momento` `gravedad` |
| Resultados | `campo` `valores` `maximo` `en` `reaccion` `resumen` `guardar_vtk` (ParaView) |

- Dos cuerpos que se tocan no están pegados hasta usar `unir_caras`. No hay contacto con separación ni fricción.
- Elementos: tetraedros, hexaedros, prismas y pirámides, lineales o cuadráticos. Los hexaedros ordenados piden cuerpos de seis caras; `partir` ayuda a obtenerlos. Las pirámides unen hexaedros con tetraedros.
- Gmsh genera la geometría y la malla. Su licencia es GPL 2 o posterior, y se aplica al programa cuando se distribuye con ella.

## Análisis térmico

El mismo `ModeloSolido` calcula temperaturas y las pasa al análisis estructural. El ejemplo es `ejemplos/disco_de_freno.py`.

| Tarea | Comandos |
|---|---|
| Cargar | `temperatura` `conveccion` `flujo_calor` `calor` `generacion` `quitar_cargas_termicas` |
| Resolver | `resolver_termico` (permanente) `resolver_transitorio` |
| Pasar al modelo estructural | `aplicar_temperatura` y luego `resolver` |
| Resultados | `temperatura` `flujo` `campo` `historia` `en` `maximo` `resumen` `calor_nodal` `guardar_vtk` |

- `E`, `nu`, `conductividad`, `calor_especifico` y `dilatacion` pueden ser un número o una tabla `[(temperatura, valor), ...]`. Fuera de la tabla se usa el valor del extremo.
- La dilatación es el coeficiente medio (secante) medido desde la temperatura sin esfuerzos. Si tu tabla parte de otra temperatura, dala en `T_dilatacion`.
- Las cargas térmicas pueden cambiar con el tiempo: una tabla `[(tiempo, valor), ...]` o una función del tiempo.
- `h` también puede depender de la temperatura: `m.conveccion(caras, [(0, 5), (50, 12)], 20, segun="diferencia")`. Las opciones son la temperatura de la `"superficie"`, la de la `"pelicula"` (media entre superficie y fluido) y la `"diferencia"` entre ambas. Fuera de la tabla se usa el valor del extremo.
- Tras un cambio brusco, un paso de tiempo muy corto para el tamaño de los elementos da temperaturas fuera del rango posible. El resultado lo avisa en `avisos` y en `resumen`.
- Con `m.analisis("termico")` y `m.analisis("estructural")`, cada análisis conserva sus ajustes de malla y su malla. Las temperaturas se toman por posición: si mueves un cuerpo, calcúlalas de nuevo. No hay radiación.
