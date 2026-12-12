# Variations on autoencoder structures: Diffusion Models, modelos generativos que aprenden a crear datos mediante denoising

**Adrián Nogales, Daniel Nava, Álvaro Jiménez y Daniel Naval**

## Introducción

Los modelos de difusión han ganado mucha relevancia en los últimos años porque han demostrado una gran capacidad para generar imágenes de alta calidad. De hecho, sistemas actuales como Stable Diffusion, DALL·E o Imagen están basados en ideas relacionadas con este tipo de modelos.

Su funcionamiento se basa en una intuición sencilla: si somos capaces de aprender cómo se degrada una imagen al añadirle ruido poco a poco, también podemos entrenar una red neuronal para aprender el proceso contrario, es decir, partir de ruido puro e ir eliminándolo hasta obtener una imagen coherente [2].

Para entender su funcionamiento de forma práctica, se ha desarrollado una implementación sencilla en PyTorch utilizando el conjunto de datos MNIST, formado por imágenes de dígitos manuscritos del 0 al 9. El objetivo del proyecto no es construir un modelo generativo de máxima calidad, sino comprender paso a paso cómo funciona el proceso de difusión, cómo se entrena la red neuronal y qué resultados se obtienen al aplicar este método a imágenes sencillas.

![Modelos de Difusión (DDPM): idea, funcionamiento e implementación](imagenes/01_esquema_ddpm.png)

## Estado del arte

Uno de los trabajos que más impulsó estos modelos fue *Denoising Diffusion Probabilistic Models* (DDPM) de Ho, Jain y Abbeel, que demostró que este enfoque podía generar imágenes de alta calidad mediante una formulación relativamente sencilla [1]. En este modelo, la red aprende a predecir el ruido añadido a una imagen en cada instante temporal para posteriormente revertir el proceso [1][5].

Los DDPM surgieron como una alternativa a otros modelos generativos como las GANs. Frente al entrenamiento competitivo entre generador y discriminador característico de las GANs, los modelos de difusión plantean un objetivo más directo basado en tareas de denoising, lo que suele hacer el entrenamiento más estable [3].

Su principal desventaja es que la generación puede ser lenta, ya que requiere múltiples pasos iterativos para eliminar el ruido [2].

Posteriormente aparecieron modelos más eficientes, como los Latent Diffusion Models, que trabajan en espacios latentes comprimidos en lugar de hacerlo directamente sobre los píxeles. Este enfoque permitió el desarrollo de sistemas actuales como Stable Diffusion [3].

## Fundamentos de los modelos de difusión

Los modelos de difusión se basan en dos procesos principales: el proceso *forward* y el proceso *reverse*.

El proceso forward consiste en tomar una imagen real y añadirle ruido progresivamente durante varios pasos temporales. Al principio, la imagen conserva casi toda su información original. A medida que avanzan los pasos, el ruido aumenta y la estructura de la imagen se va perdiendo. Finalmente, después de muchos pasos, la imagen queda convertida prácticamente en ruido gaussiano [4].

El proceso reverse parte de ruido puro y se intenta eliminar ruido paso a paso hasta obtener una imagen que parezca real. Como este proceso inverso no se conoce de forma directa, se entrena una red neuronal para aproximarlo [4].

### Proceso forward: añadir ruido

El proceso forward es la parte en la que se añade ruido a la imagen original. Se denota con esta notación:

$$q(x_t \mid x_{t-1})$$

para

$$x_0 \rightarrow x_1 \rightarrow x_2 \rightarrow \dots \rightarrow x_t \rightarrow x_{500}$$

En el proyecto se utiliza una secuencia de 500 pasos temporales:

$$T = 500$$

![Proceso forward](imagenes/02_proceso_forward.png)

[4]

Esto significa que una imagen puede pasar por 500 niveles distintos de ruido. Para controlar cuánto ruido se añade en cada paso, se define una secuencia de valores beta que, en nuestro caso, aumentan linealmente.

$$\beta_t = \beta_{min} + \frac{t}{T-1}\left(\beta_{max} - \beta_{min}\right)$$

con:

$$\beta_{min} = 10^{-4} \qquad \beta_{max} = 0.02 \qquad t \in \{0,1,2,\dots,T-1\}$$

Al principio, beta es muy pequeño, por lo que apenas se añade ruido. En los pasos finales, beta es mayor y la imagen se degrada mucho más. A partir de beta se calculan los valores alpha:

$$\alpha_t = 1 - \beta_t$$

También se calcula el producto acumulado de los alpha, llamado $\bar{\alpha}_t$:

$$\bar{\alpha}_t = \alpha_1 \cdot \alpha_2 \cdot \alpha_3 \cdot \dots \cdot \alpha_t$$

Este valor indica cuánta información de la imagen original se conserva en un determinado instante temporal.

La fórmula utilizada para obtener una imagen ruidosa en el instante $t$ es:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon$$

con:

- $x_0$: imagen original
- $x_t$: imagen ruidosa en el instante $t$
- $\varepsilon \sim \mathcal{N}(0, I)$: ruido gaussiano aleatorio ($I$ es una matriz identidad)

Esta fórmula permite obtener directamente una versión ruidosa de la imagen original en cualquier paso temporal, sin tener que calcular todos los pasos anteriores uno por uno.

En el código, esto se implementa en la función `forward_diffusion`, que recibe una imagen y un valor de $t$, y devuelve la imagen con ruido y el ruido añadido. La segunda salida es importante porque el ruido añadido es el objetivo de aprendizaje de nuestra red neuronal.

![Distintos timesteps de la función forward en un elemento del dataset MNIST, timesteps [0, 50, 150, 300, 450]](imagenes/03_forward_timesteps_mnist.png)

*Distintos timesteps de la función forward en un elemento del dataset MNIST, timesteps [0, 50, 150, 300, 450]*

### Proceso reverse: eliminar ruido

La idea general del proceso reverse es la siguiente:

Primero se genera una imagen aleatoria formada únicamente por ruido. Después, se empieza desde el último paso temporal y se avanza hacia atrás. En cada paso, la red neuronal recibe la imagen actual y el instante temporal correspondiente. A partir de esta información, predice el ruido presente en la imagen. Luego se utiliza esa predicción para calcular una versión ligeramente menos ruidosa. Cada paso se representa con esta notación:

$$p_\theta(x_{t-1} \mid x_t)$$

![Proceso reverse](imagenes/04_proceso_reverse.png)

[4]

$$x_{500} \rightarrow x_{499} \rightarrow x_{498} \rightarrow \dots \rightarrow x_2 \rightarrow x_1 \rightarrow x_0$$

Este proceso se repite hasta llegar al paso 0. Si el modelo ha aprendido correctamente, la imagen final debería parecerse a una muestra real del dataset. En este caso, debería parecer un dígito manuscrito de MNIST.

La fórmula simplificada del proceso inverso es:

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\beta_t}{\sqrt{1-\bar{\alpha}_t}}\, \varepsilon_\theta(x_t, t)\right)$$

con:

- $x_t$: imagen ruidosa en el instante $t$
- $x_{t-1}$: imagen tras eliminar una etapa de ruido
- $\varepsilon_\theta(x_t, t)$: ruido estimado por la red neuronal
- $\alpha_t = 1 - \beta_t \qquad \bar{\alpha}_t = \alpha_0 \cdot \alpha_1 \cdot \dots \cdot \alpha_t$

En el código, este procedimiento se implementa en la función `sample`. Esta función comienza creando una imagen aleatoria. Después recorre los pasos temporales en orden inverso, desde 499 hasta 0. En cada paso, el modelo predice el ruido y se actualiza la imagen. Mientras $t$ sea mayor que 0, se añade también una pequeña cantidad de ruido adicional, manteniendo así el carácter probabilístico del proceso.

El resultado final es una imagen generada por el modelo.

El fundamento teórico del entrenamiento parte de maximizar la probabilidad de que el proceso inverso genere muestras pertenecientes a la distribución real de los datos. Sin embargo, calcular directamente esta probabilidad es muy difícil, porque habría que considerar todas las posibles trayectorias intermedias desde $x_T$ hasta $x_0$. Por ello, en DDPM se utiliza una cota variacional, el ELBO, que permite convertir el problema en una función de pérdida optimizable. Tras simplificar, el entrenamiento consiste en que la red prediga el ruido $\varepsilon$ añadido durante el proceso forward. Así, en lugar de predecir directamente la imagen limpia $x_0$, el modelo aprende $\varepsilon_\theta(x_t, t)$, y se entrena minimizando la diferencia entre el ruido real y el ruido predicho:

$$L = \left\| \varepsilon - \varepsilon_\theta(x_t, t) \right\|^2$$

De este modo, la conexión con el proceso reverse es directa: si la red sabe estimar qué parte de $x_t$ corresponde al ruido, entonces puede restarlo progresivamente para obtener $x_{t-1}$, repitiendo este procedimiento hasta generar una imagen final $x_0$. [4]

## Materiales y Herramientas

El dataset utilizado en el proyecto es MNIST. Este conjunto de datos contiene imágenes de dígitos manuscritos del 0 al 9. Cada imagen está en escala de grises y tiene un tamaño de 28 × 28 píxeles.

MNIST es un dataset muy utilizado en aprendizaje automático porque es sencillo, ligero y permite comprobar rápidamente si un modelo está aprendiendo correctamente. Aunque actualmente existen datasets mucho más complejos, MNIST sigue siendo útil para entender conceptos fundamentales de visión por computador y modelos generativos.

![Dataset MNIST](imagenes/05_dataset_mnist.png)

Para el desarrollo práctico del proyecto se han utilizado varias herramientas y librerías de Python.

La librería principal utilizada es PyTorch, que permite construir la red neuronal, definir el proceso de entrenamiento y ejecutar las operaciones sobre CPU o GPU. También se utiliza Torchvision, que facilita la descarga y el preprocesamiento del dataset MNIST.

Además, se utiliza Matplotlib para visualizar las imágenes originales, las imágenes con ruido y las imágenes generadas por el modelo. También se emplea NumPy como librería auxiliar para operaciones numéricas.

## Desarrollo

- **Proceso de difusión discreta:** Lo primero que implementamos fue el proceso de difusión directa (*forward process*): definimos un calendario lineal de $T = 500$ pasos con varianzas que van de $\beta_1 = 1\times10^{-4}$ a $\beta_T = 0.02$. Con esta función podemos obtener la imagen ruidosa en cualquier paso $t$ directamente desde $x_0$ con una única operación:

  ![Código: calendario de betas y forward_diffusion](imagenes/06_codigo_forward_diffusion.png)

- **Arquitectura: Mini U-Net con time embedding:** La red recibe como entrada la imagen ruidosa en el paso $t$ y el propio valor de $t$, y devuelve una predicción del ruido añadido.

- **Entrenamiento:** Utilizamos el optimizador Adam con una tasa de aprendizaje de $1\times10^{-4}$ y como función de pérdida el error cuadrático medio, `MSELoss`.

  ![Código: optimizador y bucle de entrenamiento](imagenes/07_codigo_entrenamiento.png)

  Durante cada época, se toma un lote de imágenes originales $x_0$ del dataloader y se selecciona aleatoriamente un instante temporal $t$ para cada imagen del lote. A continuación, se aplica la función `forward_diffusion`, que genera la imagen ruidosa $x_t$ y devuelve también el ruido real $\varepsilon$ que se ha añadido.

  Después, la red recibe como entrada $x_t$ y $t$, y produce una predicción del ruido:

  $$\varepsilon_\theta(x_t, t)$$

  La pérdida se calcula comparando el ruido predicho por la red con el ruido real generado durante el proceso forward:

  $$L = \mathrm{MSE}\left(\varepsilon_\theta(x_t, t), \varepsilon\right)$$

  De esta forma, el modelo no aprende directamente a reconstruir la imagen limpia, sino a identificar qué parte de la imagen ruidosa corresponde al ruido.

- **Sampling:** Una vez entrenado el modelo, utilizamos la función `sample` para generar nuevas imágenes a partir de ruido puro. Esta función representa la aplicación práctica del proceso reverse, ya que no parte de una imagen real del dataset, sino de una imagen aleatoria generada con ruido gaussiano:

  $$x_T \sim \mathcal{N}(0, I)$$

## Resultados

Realizamos distintas pruebas con distinto número de épocas, parámetros, e incluso arquitecturas de red neuronal, y los probamos generando 9 samples.

**50 Epochs · T = 300 · Red: SimpleCNN (3 capas)**
*(la función forward aún no usaba t como parámetro en este modelo)*

![Resultado: SimpleCNN, 50 epochs, T = 300](imagenes/08_resultado_simplecnn_50ep.png)

**25 Epochs · T = 300 · Red: MiniUnet**

![Resultado: MiniUnet, 25 epochs, T = 300](imagenes/09_resultado_miniunet_25ep.png)

**75 Epochs · T = 300 · Red: MiniUnet**

![Resultado: MiniUnet, 75 epochs, T = 300](imagenes/10_resultado_miniunet_75ep.png)

**Mejor versión de las pruebas — 150 Epochs · T = 500 · Red: MiniUnet**

![Resultado: MiniUnet, 150 epochs, T = 500 (mejor versión)](imagenes/11_resultado_miniunet_150ep.png)

## Discusión

El proyecto permite observar tanto el potencial como las dificultades de los modelos de difusión. La principal ventaja de este enfoque es que el entrenamiento es conceptualmente sencillo. El modelo aprende a resolver una tarea supervisada: predecir el ruido añadido. Esto hace que el entrenamiento sea más estable e interpretable. En cada iteración sabemos exactamente qué debe aprender la red: dado $x_t$ y $t$, debe predecir $\varepsilon$.

Sin embargo, también aparecen varias limitaciones. El coste computacional es alto y la generación también es lenta porque requiere recorrer los 500 pasos de difusión en orden inverso.

Otra limitación es la calidad visual de las muestras. El modelo genera patrones parecidos a números, pero no siempre produce dígitos claros. Esto se debe principalmente a la simplicidad de la red y a que el modelo no incorpora técnicas más avanzadas utilizadas en DDPM modernos.

También es importante señalar que el modelo no está condicionado por clase. Esto significa que no podemos pedirle generar un número concreto, como un 3 o un 7. El modelo simplemente genera una muestra aleatoria de la distribución aprendida. Para controlar el dígito generado, sería necesario introducir una condición adicional, por ejemplo la etiqueta de clase.

Por tanto, el proyecto cumple correctamente su objetivo principal: mostrar cómo funciona un DDPM desde cero y permitir visualizar tanto el proceso de añadir ruido como el proceso de eliminarlo. No obstante, para obtener resultados más realistas sería necesario ampliar la arquitectura y mejorar el entrenamiento.

## Conclusiones

En este proyecto se ha estudiado el funcionamiento de los modelos de difusión DDPM mediante una implementación en PyTorch sobre el dataset MNIST. El objetivo principal era comprender cómo una imagen puede degradarse progresivamente mediante ruido y cómo una red neuronal puede aprender a invertir ese proceso.

Los resultados muestran que el modelo consigue aprender parcialmente el proceso de denoising. Algunas imágenes generadas presentan patrones similares a trazos manuscritos y en algunos casos se intuyen formas de dígitos.

A pesar de estas limitaciones, nos permite entender de forma práctica cómo funcionan los DDPM y por qué se han convertido en una tecnología tan importante dentro de la inteligencia artificial generativa.

En definitiva, los modelos de difusión representan una evolución muy relevante dentro de los modelos generativos. Aunque en este trabajo se ha utilizado un ejemplo sencillo con MNIST, la misma idea sirve como base para sistemas mucho más avanzados capaces de generar imágenes realistas, editar contenido, restaurar imágenes o crear escenas completas a partir de texto.

## Referencias

1. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.* <https://arxiv.org/abs/2006.11239>
2. Weng, L. (2021). *What are Diffusion Models?* <https://lilianweng.github.io/posts/2021-07-11-diffusion-models/>
3. Dieleman, S. (2023). *Perspectives on Diffusion Models.* <https://sander.ai/2023/07/20/perspectives.html>
4. LearnOpenCV. *Denoising Diffusion Probabilistic Models Explained.* <https://learnopencv.com/denoising-diffusion-probabilistic-models/>
5. Vines. *Variational Autoencoders (VAE) — base teórica.* <https://vinesmsuic.github.io/paper-vae/index.html>
6. Comunidad Wikipedia. *Diffusion Model.* <https://en.wikipedia.org/wiki/Diffusion_model>
