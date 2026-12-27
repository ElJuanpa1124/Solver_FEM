# Guía de uso

## Instalar

1. Ejecuta `instalar-analisis-estructural.exe`. Se instala para tu usuario y no pide permisos de administrador.
2. Windows puede avisar que no reconoce el programa, porque no está firmado. Elige **Más información** y luego **Ejecutar de todas formas**.
3. Abre **Análisis estructural** desde el menú de inicio.

## Cómo está organizada la ventana

![Ventana principal](ventana.png)

- **Comandos** (izquierda): formularios para crear, modificar, mallar, cargar y resolver.
- **Modelo**: cuerpos, materiales y cargas. Haz clic en una carga para ver dónde está.
- **Parámetros**: los números con nombre del script. Cambia uno y el modelo se rehace.
- **Vista 3D** (centro): arrastra para girar, usa la rueda para acercar y Mayús + arrastrar para mover.
- **Script** (derecha): el modelo completo. Cada comando agrega una línea, y también puedes escribir aquí.
- **Mensajes** (abajo): lo que imprime el script y los errores. La línea con error se marca en rojo.

| Tecla | Acción |
|---|---|
| F5 | Dibujar la geometría |
| F6 | Generar la malla |
| F7 | Resolver |
| Esc | Detener el cálculo |

## Primer modelo: una viga empotrada

El programa no tiene unidades propias: usa siempre un conjunto coherente. Por ejemplo, N, mm y MPa.

1. **Crear > Caja**. Medidas `1000, 50, 100`.
2. **Materiales > Definir un material**. E `200e3`, nu `0.3`.
3. **Apoyos y cargas > Apoyo**. Haz clic en la cara de un extremo y elige `"fijo"`.
4. **Apoyos y cargas > Fuerza total**. Haz clic en la cara del otro extremo y escribe `0, 0, -1000`.
5. **Malla > Hexaedros ordenados**. Divisiones `40`, `2` y `4`.
6. **Resolver > Análisis estructural**.

El desplazamiento vertical debe quedar cerca de 0.4 mm, el valor de la teoría de vigas: F L³ / (3 E I).

## Elegir caras, aristas y puntos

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
- `estructurar(cuerpo, 20, 4, 4)` crea hexaedros en un cuerpo de seis caras.

Para saber si la malla es suficiente, redúcela a la mitad y resuelve otra vez. Si el resultado cambia poco, basta. En una esquina entrante sin redondeo, el esfuerzo crece sin límite al refinar: agrega el redondeo real.

## Análisis térmico y su efecto en la estructura

1. Define el material con todo lo que vas a usar: `conductividad`, `E`, `nu` y `dilatacion`. Para un transitorio agrega `densidad` y `calor_especifico`. Si defines otra vez un material con el mismo nombre, reemplaza al anterior completo.
2. Agrega temperaturas, convección, flujo o calor generado. Una cara sin nada está aislada.
3. Usa **Resolver > Temperatura permanente** o **Temperatura transitoria**.
4. Define los apoyos.
5. Usa **Calor > Pasar temperaturas al análisis estructural** y después **Resolver > Análisis estructural**.

Las propiedades pueden depender de la temperatura. Entre puntos se interpola:

```python
m.material("acero", E=[(20, 200e3), (400, 170e3), (600, 100e3)], nu=0.3, dilatacion=12e-6)
```

El coeficiente de convección puede cambiar con el tiempo o con la temperatura. En la convección natural depende de la diferencia entre la superficie y el fluido:

```python
m.conveccion(m.caras(z="max"), [(0, 0), (20, 6), (100, 9)], 20, segun="diferencia")
```

La malla térmica y la estructural pueden ser distintas. Mira `disco de freno` en **Archivo > Ejemplos**.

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
"%LOCALAPPDATA%\Programs\Analisis estructural\estructural.exe" modelo.py
```

Con `--validar --detalle` en lugar del modelo, repite la comparación con soluciones conocidas.

## Qué no hace

- Solo análisis estático lineal: sin plasticidad, grandes desplazamientos, pandeo ni vibraciones.
- Sin contacto con separación o fricción.
- Sin radiación.
- Si la conductividad o el coeficiente de convección cambian muchísimo en pocos grados, el cálculo se detiene con un error.

Comprueba siempre las reacciones y el orden de magnitud con un cálculo a mano antes de usar un resultado.
