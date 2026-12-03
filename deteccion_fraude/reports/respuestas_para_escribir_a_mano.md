# Respuestas finales para escribir a mano

## Proyecto: detección de fraude financiero

Estas respuestas están redactadas en formato breve para copiarlas y desarrollarlas a
mano. Conviene conservar las ecuaciones y explicar con palabras propias cada paso.

## 1. ¿Por qué se estandarizan los datos antes de PCA?

PCA selecciona las direcciones que tienen mayor varianza. Si las variables están en
escalas diferentes, las de mayor magnitud numérica dominan artificialmente el análisis.
Por eso se transforma cada variable mediante

$$
z_j=\frac{x_j-\mu_j}{\sigma_j}.
$$

Así, cada característica de entrenamiento tiene media cero y varianza uno. La media y
la desviación se calculan solamente con $X_{train}$; en $X_{test}$ se usan esos mismos
parámetros para evitar fuga de información.

## 2. ¿Cuáles son las diez componentes en términos de la SVD?

Sea $Z_{train}$ la matriz estandarizada. Su SVD es

$$
Z_{train}=U\Sigma V^T.
$$

Las componentes principales son los vectores singulares derechos $v_i$, es decir, las
columnas de $V$. Se eligen los diez asociados con los diez valores singulares más
grandes:

$$
V_{10}=[v_1,\ldots,v_{10}].
$$

La codificación de entrenamiento es

$$
X_{train,pca}=Z_{train}V_{10}=U_{10}\Sigma_{10}.
$$

En `scikit-learn`, estos vectores aparecen como renglones de `pca.components_`.

## 3. ¿Qué se calcula exactamente para $X_{test}$?

No se ajusta otro escalador ni se vuelve a calcular PCA. Primero se estandariza con los
parámetros de entrenamiento y después se proyecta sobre las mismas componentes:

$$
Z_{test}=\frac{X_{test}-\mu_{train}}{\sigma_{train}},
\qquad
X_{test,pca}=Z_{test}V_{10}.
$$

Por tanto, entrenamiento y prueba quedan expresados en el mismo sistema de coordenadas.

## 4. ¿En qué dimensión se calcula Mahalanobis?

La distancia se calcula en la dimensión del espacio PCA utilizado. Para las gráficas se
calcula en $\mathbb{R}^2$ y sus conjuntos de nivel son elipses. Para el detector principal
se calcula en $\mathbb{R}^{10}$. La fórmula centrada es

$$
d_M(x)^2=(x-\mu)^T(\Sigma+\varepsilon I)^{-1}(x-\mu),
$$

donde $\mu$ y $\Sigma$ se estiman usando únicamente transacciones legítimas de
entrenamiento.

## 5. ¿Cómo se construyen los radios y qué ocurre al usar dos componentes?

Para el ejercicio didáctico se conservan únicamente las dos primeras coordenadas PCA,
$z=(z_1,z_2)^T$. Con las transacciones legítimas de entrenamiento se estiman su media
$\mu_L$ y su matriz de covarianza $\Sigma_L$. La distancia queda definida por

$$
d_M(z)^2=(z-\mu_L)^T(\Sigma_L+\varepsilon I)^{-1}(z-\mu_L).
$$

El conjunto que queda dentro de un radio $\rho$ es

$$
B_\rho=\left\{z\in\mathbb{R}^2:
(z-\mu_L)^T(\Sigma_L+\varepsilon I)^{-1}(z-\mu_L)\leq\rho^2\right\}.
$$

En dos dimensiones este conjunto es una elipse centrada en $\mu_L$, no necesariamente
en el origen. Si

$$
\Sigma_L=Q\operatorname{diag}(\lambda_1,\lambda_2)Q^T,
$$

las columnas de $Q$ determinan la orientación de la elipse y sus semiejes tienen
longitudes aproximadas $\rho\sqrt{\lambda_1}$ y $\rho\sqrt{\lambda_2}$. Por ello, al
aumentar $\rho$ se obtienen elipses anidadas con la misma orientación.

Cada radio $\rho_n$ se obtiene como el percentil $n$ de las distancias legítimas de
entrenamiento:

$$
\rho_n=Q_n\bigl(\{d_M(x_i):y_i=0\}\bigr).
$$

Aproximadamente $n\%$ de las transacciones legítimas queda dentro de
$B_{\rho_n}=\{x:d_M(x)\leq\rho_n\}$. En una muestra finita puede no existir una separación
exacta entre $n\%$ y $(n+1)\%$ si hay empates.

Los radios obtenidos con dos componentes fueron

| Porcentaje legítimo | Radio |
|---:|---:|
| 50% | $\rho_{50}=1.0332$ |
| 75% | $\rho_{75}=1.3782$ |
| 90% | $\rho_{90}=1.9126$ |
| 95% | $\rho_{95}=2.1747$ |
| 99% | $\rho_{99}=3.6027$ |

El segundo $\rho_{95}$ escrito en el enunciado es una repetición tipográfica; el último
radio corresponde a $\rho_{99}$, porque se solicita contener 99% de las transacciones
legítimas.

Sí existe una pérdida de eficacia estadística al usar solo dos componentes. Estas
explicaron **22.02% de la varianza total**, de modo que se descartó 77.98%. Diez
componentes explicaron 66.92%. Dos transacciones que parecen cercanas en el plano
$(z_1,z_2)$ pueden estar separadas en las componentes omitidas, y esa información ya no
puede ser utilizada por Mahalanobis.

Los resultados de prueba confirman esta pérdida al percentil 50:

| Representación | Matriz $(TN,FP,FN,TP)$ | Recall de fraude |
|---|---|---:|
| 2 componentes | $(176,199,6,4)$ | 40% |
| 10 componentes | $(198,177,3,7)$ | 70% |

Con dos componentes se detectaron 4 de 10 fraudes; con diez se detectaron 7 de 10 y,
además, hubo menos falsos positivos. Sin embargo, computacionalmente el modelo 2D fue
un poco más rápido: aproximadamente 0.00323 s frente a 0.00491 s. Por tanto, dos
componentes mejoran la eficiencia computacional y facilitan la gráfica, pero reducen la
información conservada y, en este experimento, empeoran la capacidad de detección.

## 6. ¿Qué relación tiene la matriz de momentos con Mahalanobis?

### Idea intuitiva

Mahalanobis pregunta qué tan lejos está $x$ del centro de los datos después de corregir
dos cosas: la escala de cada dirección y las correlaciones entre variables. Para ello
usa la inversa de la covarianza:

$$
d_M(x)^2=(x-\mu)^T\Sigma^{-1}(x-\mu).
$$

Christoffel-Darboux hace la misma clase de cálculo, pero primero reemplaza el punto $x$
por un vector de características $\Phi(x)$. Después mide el tamaño de $\Phi(x)$ usando
la inversa de su matriz de momentos:

$$
p_{CD}(x)=\Phi(x)^TM^{-1}\Phi(x).
$$

La diferencia principal es el espacio donde se hace la medición:

- Mahalanobis trabaja directamente con $x$.
- CD trabaja con $\Phi(x)$, que puede contener $1$, las variables, cuadrados y productos.

### ¿Por qué aparece el término constante $1$?

Conviene entender primero una sola variable. Si una observación es el número $x$, la
base lineal aumentada es

$$
\Phi_1(x)=\begin{pmatrix}1\\x\end{pmatrix}.
$$

El símbolo $\Phi_1(x)^T$ significa que el vector columna se convierte en un vector
renglón:

$$
\Phi_1(x)^T=\begin{pmatrix}1&x\end{pmatrix}.
$$

Ahora se multiplica cada entrada del vector columna por cada entrada del vector
renglón:

$$
\Phi_1(x)\Phi_1(x)^T
=
\begin{pmatrix}1\\x\end{pmatrix}
\begin{pmatrix}1&x\end{pmatrix}
=
\begin{pmatrix}
1\cdot1 & 1\cdot x\\
x\cdot1 & x\cdot x
\end{pmatrix}
=
\begin{pmatrix}
1 & x\\
x & x^2
\end{pmatrix}.
$$

Si tenemos datos $x_1,\ldots,x_N$, la matriz de momentos es el promedio de esas
matrices:

$$
M=\frac{1}{N}\sum_{i=1}^N
\begin{pmatrix}1&x_i\\x_i&x_i^2\end{pmatrix}
=
\begin{pmatrix}
1 & \frac{1}{N}\sum_i x_i\\
\frac{1}{N}\sum_i x_i & \frac{1}{N}\sum_i x_i^2
\end{pmatrix}.
$$

El promedio $\frac{1}{N}\sum_i x_i$ es la media $\mu$. Además,

$$
\frac{1}{N}\sum_i x_i^2=\mu^2+\sigma^2,
$$

porque $\sigma^2$ mide el promedio de $(x_i-\mu)^2$. Por tanto,

$$
M=
\begin{pmatrix}
1 & \mu\\
\mu & \mu^2+\sigma^2
\end{pmatrix}.
$$

Esta matriz guarda la información necesaria para medir rareza: $\mu$ indica dónde está
el centro y $\sigma^2$ indica cuánto se dispersan los datos alrededor del centro.

Con varias variables ocurre lo mismo, pero $x$ es un vector. Entonces $x^T$ es un
renglón y $xx^T$ es una matriz que contiene cuadrados y productos entre variables:

$$
\Phi_1(x)\Phi_1(x)^T=
\begin{pmatrix}
1 & x^T\\
x & xx^T
\end{pmatrix}.
$$

Al promediar, se obtiene

$$
M=
\begin{pmatrix}
1 & \mu^T\\
\mu & \Sigma+\mu\mu^T
\end{pmatrix}.
$$

Es la misma idea que en una variable: el vector $\mu$ guarda el centro y la matriz
$\Sigma$ guarda varianzas y correlaciones.

La relación aparece porque ambos métodos construyen una forma cuadrática usando la
inversa de una matriz de segundos momentos. Para una base cualquiera $\Phi(x)$, la
matriz de diseño $D$ tiene como renglón $i$ el vector $\Phi(x_i)^T$, y la matriz de
momentos empírica es

$$
M=\frac{1}{N}D^TD
=\frac{1}{N}\sum_{i=1}^N\Phi(x_i)\Phi(x_i)^T.
$$

Cada entrada $M_{jk}$ es el promedio del producto entre los monomios $\Phi_j(X)$ y
$\Phi_k(X)$. Por eso $M$ describe escalas, correlaciones e interacciones en el espacio
de características polinomiales.

La equivalencia con Mahalanobis puede demostrarse usando la base lineal aumentada

$$
\Phi_1(x)=\begin{pmatrix}1\\x\end{pmatrix}.
$$

Si $\mu=\mathbb{E}(X)$ y $\Sigma=\operatorname{Cov}(X)$, entonces

$$
M=\mathbb{E}\bigl(\Phi_1(X)\Phi_1(X)^T\bigr)
=\begin{pmatrix}
1 & \mu^T\\
\mu & \Sigma+\mu\mu^T
\end{pmatrix}.
$$

### Inversión por bloques

Escribimos $M$ en la forma general de una matriz por bloques:

$$
M=
\begin{pmatrix}
A&B\\C&D
\end{pmatrix},
$$

donde, en nuestro caso,

$$
A=1,\qquad B=\mu^T,\qquad C=\mu,
\qquad D=\Sigma+\mu\mu^T.
$$

Como $A=1$ es invertible, usamos el complemento de Schur de $A$:

$$
S=D-CA^{-1}B.
$$

Sustituyendo cada bloque,

$$
\begin{aligned}
S
&=(\Sigma+\mu\mu^T)-\mu(1)^{-1}\mu^T\\
&=\Sigma+\mu\mu^T-\mu\mu^T\\
&=\Sigma.
\end{aligned}
$$

La fórmula de la inversa por bloques es

$$
M^{-1}=
\begin{pmatrix}
A^{-1}+A^{-1}BS^{-1}CA^{-1} & -A^{-1}BS^{-1}\\
-S^{-1}CA^{-1} & S^{-1}
\end{pmatrix}.
$$

Como $A^{-1}=1$ y $S^{-1}=\Sigma^{-1}$, resulta

$$
M^{-1}=
\begin{pmatrix}
1+\mu^T\Sigma^{-1}\mu & -\mu^T\Sigma^{-1}\\
-\Sigma^{-1}\mu & \Sigma^{-1}
\end{pmatrix}.
$$

Ahora evaluamos el polinomio CD con
$\Phi_1(x)^T=(1,x^T)$:

$$
\begin{aligned}
p_{CD}(x)
&=\Phi_1(x)^TM^{-1}\Phi_1(x)\\
&=\begin{pmatrix}1&x^T\end{pmatrix}
\begin{pmatrix}
1+\mu^T\Sigma^{-1}\mu & -\mu^T\Sigma^{-1}\\
-\Sigma^{-1}\mu & \Sigma^{-1}
\end{pmatrix}
\begin{pmatrix}1\\x\end{pmatrix}.
\end{aligned}
$$

Multiplicando los bloques y reuniendo los términos escalares,

$$
\begin{aligned}
p_{CD}(x)
={}&1+\mu^T\Sigma^{-1}\mu
-\mu^T\Sigma^{-1}x
-x^T\Sigma^{-1}\mu
+x^T\Sigma^{-1}x.
\end{aligned}
$$

Como $\Sigma$ es simétrica, $\Sigma^{-1}$ también es simétrica. Por eso los dos
términos cruzados son el mismo escalar:

$$
x^T\Sigma^{-1}\mu=\mu^T\Sigma^{-1}x.
$$

Entonces,

$$
\begin{aligned}
p_{CD}(x)
&=1+x^T\Sigma^{-1}x
-2\mu^T\Sigma^{-1}x
+\mu^T\Sigma^{-1}\mu\\
&=1+(x-\mu)^T\Sigma^{-1}(x-\mu)\\
&=1+d_M(x)^2.
\end{aligned}
$$

La segunda igualdad se reconoce al desarrollar

$$
\begin{aligned}
(x-\mu)^T\Sigma^{-1}(x-\mu)
={}&x^T\Sigma^{-1}x
-x^T\Sigma^{-1}\mu\\
&-\mu^T\Sigma^{-1}x
+\mu^T\Sigma^{-1}\mu.
\end{aligned}
$$

Así queda explícitamente demostrado que

$$
\Phi_1(x)^TM^{-1}\Phi_1(x)
=1+(x-\mu)^T\Sigma^{-1}(x-\mu).
$$

El término $1$ proviene de haber incluido el monomio constante. El término restante es
exactamente la distancia de Mahalanobis al cuadrado. Por tanto, con una base lineal,
Christoffel-Darboux reproduce a Mahalanobis salvo por una constante. Con una base de
grado dos o mayor se aplica la misma idea después de transformar $x$ en
$\Phi(x)$; aparecen cuadrados, productos e interacciones capaces de describir fronteras
no elípticas.

La igualdad anterior es exacta sin regularización y usando momentos poblacionales. En
el programa se usan momentos empíricos y $M+\varepsilon I$, por lo que la igualdad se
vuelve una analogía regularizada, pero la relación geométrica permanece.

### Ejemplo en una variable

Supongamos que $X$ es una sola variable con media $\mu$ y varianza $\sigma^2$. Entonces

$$
\Phi_1(x)=\begin{pmatrix}1\\x\end{pmatrix},
\qquad
M=\begin{pmatrix}
1 & \mu\\
\mu & \mu^2+\sigma^2
\end{pmatrix}.
$$

Su inversa es

$$
M^{-1}=\frac{1}{\sigma^2}
\begin{pmatrix}
\mu^2+\sigma^2 & -\mu\\
-\mu & 1
\end{pmatrix}.
$$

Al evaluar la forma cuadrática,

$$
\begin{aligned}
p_{CD}(x)
&=\begin{pmatrix}1&x\end{pmatrix}
M^{-1}
\begin{pmatrix}1\\x\end{pmatrix}\\
&=\frac{\mu^2+\sigma^2-2\mu x+x^2}{\sigma^2}\\
&=1+\frac{(x-\mu)^2}{\sigma^2}\\
&=1+d_M(x)^2.
\end{aligned}
$$

La misma identidad se cumple en varias dimensiones:

$$
p_{CD}(x)=1+d_M(x)^2.
$$

El $1$ no cambia qué observaciones son más anómalas; solo desplaza todos los puntajes
por la misma cantidad. Por ejemplo,

$$
p_{CD}(x)\leq\rho
\quad\Longleftrightarrow\quad
d_M(x)^2\leq\rho-1.
$$

Por eso, con una base lineal, CD y Mahalanobis ordenan los puntos de la misma manera y
generan las mismas elipses después de ajustar el umbral.

### ¿Qué cambia al usar grado dos?

Con

$$
\Phi_2(x_1,x_2)=(1,x_1,x_2,x_1^2,x_1x_2,x_2^2),
$$

CD aplica una idea semejante a Mahalanobis, pero en un espacio de seis dimensiones que
también contiene curvaturas e interacciones. Una forma cuadrática en ese espacio se
convierte, al regresar a $(x_1,x_2)$, en un polinomio de grado máximo cuatro. Por ello
las fronteras dejan de ser necesariamente elipses y pueden adaptarse a geometrías más
complejas.

**Frase breve para el cuaderno:** CD con base lineal es Mahalanobis más una constante;
CD con base polinomial es una generalización de Mahalanobis que mide rareza después de
añadir potencias e interacciones.

## 7. ¿El polinomio CD es una distancia al origen?

No. Una distancia al origen debería derivarse de una métrica $d(x,0)$ y, en particular,
cumplir $d(0,0)=0$. El valor usado aquí es

$$
p_{CD}(x)=\Phi(x)^T(M+\varepsilon I)^{-1}\Phi(x)
$$

Como $M+\varepsilon I$ es definida positiva, siempre se cumple $p_{CD}(x)>0$ para
$\Phi(x)\neq0$. Debido a que la base contiene el término constante, $\Phi(x)$ nunca es
el vector cero. En particular,

$$
\Phi(0)=(1,0,\ldots,0)^T
\quad\Longrightarrow\quad
p_{CD}(0)>0.
$$

Esto muestra inmediatamente que no es una distancia al origen. Tampoco es una métrica
entre dos observaciones, porque solo recibe un punto $x$; por tanto, no tiene sentido
exigirle simetría $d(x,y)=d(y,x)$ ni desigualdad triangular.

Los conjuntos de nivel son

$$
S_\rho=\{x:p_{CD}(x)\leq\rho\}
$$

No tienen que ser bolas ni estar centrados en el origen. Su posición y forma dependen
de los momentos de las transacciones legítimas. Para una base lineal se relacionan con
elipses de Mahalanobis centradas en la media legítima. Para una base de grado dos,
$p_{CD}(x)$ es un polinomio de grado máximo cuatro y puede generar fronteras curvas,
asimétricas o incluso regiones con varios lóbulos. Por eso debe interpretarse como una
medida de qué tan poco compatible es una observación con la distribución legítima, no
como una distancia física al origen.

## 8. ¿Por qué $M+\varepsilon I$ es invertible?

Primero, $M$ es simétrica porque

$$
M^T=\left(\frac{1}{N}D^TD\right)^T=\frac{1}{N}D^TD=M.
$$

Además, para cualquier vector no nulo $z$,

$$
z^TMz=\frac{1}{N}\|Dz\|_2^2\geq0.
$$

Así, $M$ es semidefinida positiva y todos sus autovalores satisfacen
$\lambda_i(M)\geq0$. Sin embargo, puede ser singular: esto sucede si las columnas de
$D$ son linealmente dependientes, si hay pocos datos respecto al número de monomios o
si algunas características polinomiales son redundantes.

Al aplicar regularización de Tikhonov,

$$
M_{reg}=M+\varepsilon I,\qquad \varepsilon>0,
$$

para todo $z\neq0$ se obtiene

$$
z^TM_{reg}z
=\frac{1}{N}\|Dz\|_2^2+\varepsilon\|z\|_2^2>0.
$$

Por tanto, $M_{reg}$ es definida positiva. Equivalentemente, sus autovalores son

$$
\lambda_i(M+\varepsilon I)=\lambda_i(M)+\varepsilon>0.
$$

Todos son estrictamente positivos, así que ninguno es cero y la matriz es invertible.
Además, la regularización mejora el condicionamiento y evita que direcciones con
autovalores casi nulos produzcan puntajes numéricamente enormes. En el proyecto se usó
$\varepsilon=10^{-6}$. Un $\varepsilon$ demasiado pequeño puede no estabilizar; uno
demasiado grande suaviza en exceso la geometría, por lo que también funciona como un
parámetro de sesgo-estabilidad.

## 9. ¿Cuál es la base de grado cuatro?

Una base de grado total máximo cuatro contiene todos los monomios
$x_1^{\alpha_1}\cdots x_d^{\alpha_d}$ cuyos exponentes son enteros no negativos y
$\alpha_1+\cdots+\alpha_d\leq4$. En dos variables se agrupan por grado:

$$
\begin{aligned}
\Phi_4(x)=(&1,x_1,x_2,x_1^2,x_1x_2,x_2^2,\\
&x_1^3,x_1^2x_2,x_1x_2^2,x_2^3,\\
&x_1^4,x_1^3x_2,x_1^2x_2^2,x_1x_2^3,x_2^4).
\end{aligned}
$$

La base contiene 1 término de grado cero, 2 de grado uno, 3 de grado dos, 4 de grado
tres y 5 de grado cuatro: en total $1+2+3+4+5=15$.

En general, el número de exponentes no negativos con grado total menor o igual que $r$
se obtiene por el argumento combinatorio de estrellas y barras:

$$
\binom{d+r}{r}
$$

monomios. Los tamaños relevantes son

| Componentes | Grado 2 | Grado 4 |
|---:|---:|---:|
| 2 | 6 | 15 |
| 5 | 21 | 126 |
| 7 | 36 | 330 |
| 10 | 66 | 1,001 |

La matriz de momentos tiene ese número de renglones y columnas. Por ejemplo, con diez
componentes y grado cuatro sería de $1001\times1001$, mucho más costosa de construir y
resolver que la matriz $15\times15$ del caso bidimensional. También aumenta la
posibilidad de dependencia entre monomios, sobreajuste y mal condicionamiento.

En la prueba bidimensional al percentil 50, CD de grado dos produjo
$(TN,FP,FN,TP)=(177,198,6,4)$ y recall de 40%; el grado cuatro produjo
$(175,200,4,6)$ y recall de 60%. El grado cuatro detectó dos fraudes adicionales, pero
generó dos falsos positivos más y tardó aproximadamente 0.00927 s frente a 0.00433 s.
Esto ilustra el intercambio: mayor grado aporta flexibilidad, pero no garantiza una
mejora global y debe validarse fuera del entrenamiento.

## 10. Conclusión matemática del experimento

El percentil 50 permitió detectar 7 de los 10 fraudes con Mahalanobis de diez
componentes y con CD de grado dos y diez componentes. Mahalanobis produjo 177 falsos
positivos y CD produjo 180. Por tanto, en esta prueba CD no superó cuantitativamente a
Mahalanobis, aunque sí permite fronteras más flexibles. Los percentiles altos redujeron
las falsas alarmas, pero dejaron escapar casi todos los fraudes. Debido al desbalance y
a que solo hubo diez fraudes en prueba, las conclusiones son preliminares y no debe
usarse únicamente la exactitud para comparar los métodos.

