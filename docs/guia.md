# Guía de uso

## Instalar

1. Ejecuta `instalar-myon-x.exe`. Reemplaza a la versión anterior, que se llamaba Análisis estructural. Se instala para tu usuario y no pide permisos de administrador.
2. Windows puede avisar que no reconoce el programa, porque no está firmado. Elige **Más información** y luego **Ejecutar de todas formas**.
3. Abre **Myon-X** desde el menú de inicio.

## Cómo está organizada la ventana

![Ventana principal](ventana.png)

Arriba hay tres pestañas. Cada una muestra solo sus comandos, su malla, sus cargas y sus resultados:

- **Geometría**: crear y modificar los cuerpos, y definir materiales. Los dos análisis usan la misma geometría.
- **Térmico**: malla térmica, cargas térmicas y cálculo de temperaturas.
- **Estructural**: malla estructural, apoyos, cargas y cálculo de esfuerzos.

El resto de la ventana:

- **Comandos** (izquierda): los formularios de la pestaña.
- **Modelo**: cuerpos, materiales y cargas. Haz clic en un cuerpo, un material o una carga para verlo resaltado.
- **Parámetros**: los números con nombre del script. Cambia uno y el modelo se rehace.
- **Vista 3D** (centro): arrastra para girar, usa la rueda para acercar y Mayús + arrastrar para mover.
- **Script** (derecha): el modelo completo. Cada comando agrega una línea, y también puedes escribir aquí.
- **Mensajes** (abajo): la consola, en tiempo real. Muestra cada comando del script con ✓ y su tiempo, o con ✗ si falló, lo que hace Gmsh para mallar, el avance de los cálculos y lo que vas seleccionando. **Limpiar** borra lo anterior. La línea con error se marca en rojo en el script.

| Tecla | Acción |
|---|---|
| F5 | Dibujar la geometría |
| F6 | Generar la malla del análisis de la pestaña |
| F7 | Resolver el análisis de la pestaña; en Geometría, todo el script |
| F8 | Pasar las temperaturas a la malla estructural |
| Clic derecho en un sólido | Mallar solo ese sólido, cambiar su método o el tamaño de sus elementos |
| Esc | Detener el cálculo |

## Primer modelo: una viga empotrada

El programa no tiene unidades propias: usa siempre un conjunto coherente. Por ejemplo, N, mm y MPa.

1. **Crear > Caja**. Medidas `1000, 50, 100`.
2. **Materiales > Definir un material**. E `200e3`, nu `0.3`.
3. Cambia a la pestaña **Estructural**. **Apoyos y cargas > Apoyo**. Haz clic en la cara de un extremo y elige `"fijo"`.
4. **Apoyos y cargas > Fuerza total**. Haz clic en la cara del otro extremo y escribe `0, 0, -1000`.
5. **Método de malla > Hexaedros ordenados**. Divisiones `40`, `2` y `4`.
6. **Resolver > Análisis estructural**.

El desplazamiento vertical debe quedar cerca de 0.4 mm, el valor de la teoría de vigas: F L³ / (3 E I).

## Elegir cuerpos, caras, aristas y puntos

La lista **Elegir**, sobre la vista, decide qué toma un clic: cuerpos, caras, aristas o puntos. También puedes elegir un cuerpo por su nombre en el panel **Modelo**: se resalta en naranja y los demás se vuelven transparentes. Con Ctrl eliges varios.

Para encontrar cuerpos, escribe parte del nombre o del material en el filtro del panel **Modelo**. **Elegir todos** selecciona los que quedan en la lista. Los cuerpos elegidos se escriben en el comando abierto, y Mensajes dice qué entra y qué sale de la selección.

Haz clic en la vista y la selección aparece en el comando. Otro clic en lo mismo la quita. El programa prefiere filtros que siguen valiendo si cambias las medidas:

```python
m.caras(x="max")                    # la cara más lejana en x
m.caras(radio=5)                    # caras cilíndricas o esféricas de radio 5
m.aristas(x="max", z="max")         # la arista de arriba en ese extremo
m.caras(pieza, normal="z")          # caras planas de un cuerpo, perpendiculares a z
m.caras() - m.caras(z="min")        # todas menos la de abajo
```

Si solo queda `cerca=((x, y, z), distancia)`, la selección depende de coordenadas fijas. Revísala si cambias medidas.

## Modificar la geometría

- `partir` corta un cuerpo con un plano. Sirve para mallar con hexaedros o para cargar solo una parte de una cara.
- `unir` funde cuerpos en uno. `unir_caras` los pega y cada uno conserva su material: así se simula un contacto pegado.
- Dos cuerpos que se tocan **no** están pegados hasta usar `unir_caras`. No hay contacto con separación ni fricción.
- `importar` lee archivos STEP, IGES y BREP.

Como el modelo es un script, puedes usar ciclos y fórmulas:

```python
for i in range(6):
    m.restar(placa, m.cilindro((20 + 30 * i, 25, -1), "z", radio, espesor + 2))
```

## Controlar la malla

- `mallado(tamano=5)` fija el tamaño general. El orden 2 (el normal) da mejores esfuerzos que el orden 1.
- `refinar(zona, tamano=1)` usa elementos más pequeños en una cara, arista, punto o cuerpo.
- `dividir_aristas(aristas, 12, progresion=1.3)` pone 12 elementos en cada arista, cada uno 1.3 veces mayor que el anterior al alejarse de los extremos. Con `hacia="centro"` o `hacia=m.caras(x=0)` se concentran en otro lado.
- `capas(caras, espesor=0.1, n=4, crecimiento=1.3)` pone elementos delgados junto a una superficie, hacia adentro. Sirve para un calentamiento brusco o un esfuerzo que cambia mucho cerca de la pared.
- `forma_caras(caras, "cuadrilateros")` elige triángulos o cuadriláteros en unas caras.

### Método de cada sólido

Sin elegir nada, los sólidos se mallan con tetraedros. En **Método de malla** eliges otro para cada uno:

| Método | Cuándo usarlo | En el script |
|---|---|---|
| Automática | Quieres hexaedros donde se pueda y tetraedros en lo demás | `malla_automatica()` |
| Hexaedros ordenados | Cuerpos de seis caras de cuatro lados | `estructurar(cuerpo, 20, 4, 4, progresion=(1.2, 1, 1))` |
| Barrido por capas | Una cara que se repite hasta la opuesta, recta o girando: placas con agujeros, tubos, discos | `barrer(cuerpo, capas=10)` |
| Tetraedros | Cualquier forma. `"delaunay"` es el más resistente, `"frontal"` da elementos más parejos y `"hxt"` es el más rápido en mallas grandes | `tetraedros(cuerpo, algoritmo="hxt")` |
| Hexaedros en cualquier forma | Avanzado: parte cada tetraedro en cuatro hexaedros, que quedan deformados. Suele dar mejor resultado dejar los tetraedros | `dividir_en_hexaedros(cuerpo)` |

Donde un sólido de hexaedros está pegado a uno de tetraedros, el programa pone pirámides en el de tetraedros para que todos los nodos coincidan.

### Mallar un solo sólido

En **Térmico** o **Estructural**, haz clic derecho sobre un sólido, en la vista o en el panel **Modelo**, y elige **Mallar solo este sólido**. Si hay varios elegidos, se mallan todos ellos.

- Los demás sólidos no se tocan: conservan su malla o se ven transparentes si aún no tienen.
- En una cara pegada a un sólido que ya tiene malla, se usan sus mismos nodos. Por eso cuenta el orden: malla primero el más importante.
- Un ajuste que agregues después no cambia los sólidos ya mallados así. Para usarlo, haz clic derecho y malla el sólido otra vez. La excepción es el orden de los elementos, que es el mismo en todo el modelo.
- Dos sólidos pegados van juntos (elige los dos) si ambos se dividen en hexaedros, si ambos son ordenados de tetraedros, o si unas capas delgadas pasan de uno al otro.
- **Quitar su malla** la borra sin cambiar la de los demás. **Malla** (F6) y **Resolver** (F7) completan los sólidos que falten.

Cada paso queda en el script como `m.mallar(cuerpo)` o `m.quitar_malla(cuerpo)`, en el orden en que lo hiciste. Si mallas otra vez un sólido y ves dos líneas iguales, no borres la primera: sus vecinos usan esos nodos. El ejemplo `malla por metodos`, en **Archivo > Ejemplos**, usa varios métodos en una pieza.

### Saber si basta

Para saber si la malla es suficiente, redúcela a la mitad y resuelve otra vez. Si el resultado cambia poco, basta. En una esquina entrante sin redondeo, el esfuerzo crece sin límite al refinar: agrega el redondeo real.

## Análisis térmico y su efecto en la estructura

1. En **Geometría**, define el material con todo lo que vas a usar: `conductividad`, `E`, `nu` y `dilatacion`. Para un transitorio agrega `densidad` y `calor_especifico`. Si defines otra vez un material con el mismo nombre, reemplaza al anterior completo.
2. En **Térmico**, ajusta su malla y agrega temperaturas, convección, flujo o calor generado. Una cara sin nada está aislada.
3. Usa **Resolver > Temperatura permanente** o **Temperatura transitoria**.
4. En **Estructural**, ajusta su malla y define los apoyos.
5. Presiona **Pasar temperaturas a la malla estructural**. Elige el instante, si es un transitorio, y la temperatura sin esfuerzos. La vista muestra las temperaturas ya interpoladas en la malla estructural.
6. Usa **Resolver > Análisis estructural**.

Las temperaturas calculadas se guardan mientras el programa está abierto. Si solo cambias la parte estructural, no se calculan otra vez.

En el script, cada parte empieza con `m.analisis("termico")` o `m.analisis("estructural")`. Lo que ajustes de la malla después de esa línea vale solo para ese análisis:

```python
m.analisis("termico")
m.mallado(8)
termico = m.resolver_termico()
m.analisis("estructural")
m.mallado(5)
m.aplicar_temperatura(termico, sin_esfuerzos=20)
r = m.resolver()
```

Las propiedades pueden depender de la temperatura. Entre puntos se interpola:

```python
m.material("acero", E=[(20, 200e3), (400, 170e3), (600, 100e3)], nu=0.3, dilatacion=12e-6)
```

El coeficiente de convección puede cambiar con el tiempo o con la temperatura. En la convección natural depende de la diferencia entre la superficie y el fluido:

```python
m.conveccion(m.caras(z="max"), [(0, 0), (20, 6), (100, 9)], 20, segun="diferencia")
```

Hay un ejemplo completo: `disco de freno`, en **Archivo > Ejemplos**.

## Barras y vigas

**Archivo > Nueva estructura de barras** cambia los formularios. Los nodos y elementos se numeran desde 1. En las vigas, indica hacia dónde va el peralte: `0, 0, 1` para una viga horizontal y `1, 0, 0` para una columna.

En los resultados puedes ver la deformada y los diagramas de fuerza axial, cortante, torsión y momento.

## Ver los resultados

- Haz clic en la pieza para leer el valor en un nodo.
- **Deformada** agranda los desplazamientos para que se vean. El número es cuántas veces; vacío, lo elige el programa.
- **Corte** muestra el interior.
- En un transitorio, mueve el tiempo con el control deslizante.
- Con `r.guardar_vtk("salida.vtk")` en el script, los resultados se abren en ParaView.

Si el modelo no se ha guardado, los archivos que cree el script quedan en la última carpeta que usaste o en Documentos.

## Usar el programa sin ventana

`estructural.exe` ejecuta un modelo en una consola. Está en la carpeta de instalación:

```
"%LOCALAPPDATA%\Programs\Myon-X\estructural.exe" modelo.py
```

Si actualizaste desde una versión anterior, la carpeta sigue llamándose `Analisis estructural`.

Con `--validar --detalle` en lugar del modelo, repite la comparación con soluciones conocidas.

## Qué no hace

- Solo análisis estático lineal: sin plasticidad, grandes desplazamientos, pandeo ni vibraciones.
- Sin contacto con separación o fricción.
- Sin radiación.
- Si la conductividad o el coeficiente de convección cambian muchísimo en pocos grados, el cálculo se detiene con un error.

Comprueba siempre las reacciones y el orden de magnitud con un cálculo a mano antes de usar un resultado.
