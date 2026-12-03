# Borrador de respuestas y guía de estudio

## Detección de fraude mediante Mahalanobis y Christoffel-Darboux

> **Propósito.** Este documento sirve como borrador para estudiar y preparar las
> respuestas que finalmente se escribirán a mano. Los resultados numéricos provienen
> de la notebook ejecutada. El reporte definitivo de una hoja debe ser una versión
> mucho más breve de la sección final de este documento.

**Fuentes del proyecto:** [instrucciones](../../Proyecto_final__MCD.pdf) ·
[notebook](../notebooks/deteccion_fraude.ipynb)

---

## 1. Datos y preparación

El conjunto original contiene **100,000 transacciones y 43 columnas**. Después de
filtrar `merchant_country == "Mexico"` y conservar las variables numéricas relevantes,
se obtuvieron **1,921 transacciones, 26 características y la etiqueta `is_fraud`**.

Distribución de clases en México:

- 1,869 transacciones legítimas (97.29%).
- 52 transacciones fraudulentas (2.71%).

La partición estratificada 80/20 produjo:

| Conjunto | Total | Legítimas | Fraudes |
|---|---:|---:|---:|
| Entrenamiento | 1,536 | 1,494 | 42 |
| Prueba | 385 | 375 | 10 |

> **Nota de interpretación.** La indicación “filtrar solo los fraudes de México” se
> interpretó como filtrar **todas las transacciones realizadas en México**. Si se
> conservaran únicamente los fraudes, no habría una clase legítima con la cual aprender
> la geometría normal ni evaluar falsos positivos.

### ¿Por qué es importante estandarizar antes de PCA?

Para cada característica se calcula

$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}.
$$

PCA busca direcciones de máxima varianza. Sin estandarización, una variable medida en
una escala grande -por ejemplo, límite de crédito- podría dominar la matriz de
covarianza aunque no fuera la más informativa. Al estandarizar, cada característica
entra al análisis con media cero y varianza unitaria.

Además, `StandardScaler` debe ajustarse únicamente con $X_{train}$. Ajustarlo otra vez
con $X_{test}$ incorporaría información del conjunto de prueba y produciría fuga de
datos.

### En términos de la SVD, ¿cuáles son las diez componentes?

Sea $Z_{train}$ la matriz estandarizada y sea su descomposición en valores singulares

$$
Z_{train}=U\Sigma V^T.
$$

Las componentes principales son los vectores singulares derechos $v_i$, es decir, las
columnas de $V$. En `scikit-learn`, `pca.components_` contiene $v_i^T$ como renglones.
Las diez componentes elegidas son las asociadas con los diez valores singulares más
grandes:

$$
V_{10}=[v_1,\ldots,v_{10}].
$$

Las coordenadas PCA de entrenamiento son

$$
X_{train,pca}=Z_{train}V_{10}=U_{10}\Sigma_{10}.
$$

### ¿Qué se calcula exactamente para el conjunto de prueba?

Si $\mu_{train}$ y $\sigma_{train}$ son los parámetros aprendidos por el escalador,
entonces

$$
Z_{test}=\frac{X_{test}-\mu_{train}}{\sigma_{train}},
\qquad
X_{test,pca}=Z_{test}V_{10}.
$$

No se vuelve a calcular una SVD ni se ajusta otro PCA. Las observaciones nuevas se
expresan en el mismo sistema de coordenadas aprendido con entrenamiento.

### Varianza explicada observada

| Componentes | Varianza explicada acumulada |
|---:|---:|
| 2 | 22.02% |
| 10 | 66.92% |

Con dos componentes se pierde aproximadamente **77.98%** de la varianza estandarizada.
La proyección bidimensional es útil para visualizar, pero no conserva suficiente
información para ser la representación principal del detector.

---

## 2. Primera propuesta: distancia de Mahalanobis

### Definición correcta

Aunque el enunciado escribe $x^T\Sigma^{-1}x$, la forma general debe centrar los datos
en la media legítima $\mu$:

$$
d_M(x)^2=(x-\mu)^T(\Sigma+\varepsilon I)^{-1}(x-\mu).
$$

$\Sigma$ y $\mu$ se estiman **solo con las transacciones legítimas de entrenamiento**.
La regularización pequeña $\varepsilon I$ mejora la estabilidad numérica.

### ¿En qué dimensión se calcula la distancia?

La dimensión es igual al número de componentes conservadas:

- En el ejercicio gráfico, $d_M$ se calcula en $\mathbb{R}^2$.
- En el modelo principal, se calcula en $\mathbb{R}^{10}$.

La distancia devuelve un escalar, pero ese escalar mide separación dentro del espacio
PCA de dimensión 2 o 10.

### ¿Cómo se obtienen los radios $\rho_n$?

Se calculan todas las distancias de las transacciones legítimas de entrenamiento y se
toma su percentil empírico $n$:

$$
\rho_n=Q_n\left(\{d_M(x_i):y_i=0\}\right).
$$

Entonces, aproximadamente $n\%$ de las observaciones legítimas satisfacen
$d_M(x)\leq\rho_n$.

En una muestra finita puede ser imposible contener exactamente $n\%$ pero no
$(n+1)\%$, especialmente si hay distancias empatadas. Por eso se habla de percentiles
empíricos y no de una separación continua exacta.

Radios calculados:

| Percentil | 2 componentes | 10 componentes |
|---:|---:|---:|
| 50 | 1.0332 | 2.7295 |
| 75 | 1.3782 | 3.3843 |
| 90 | 1.9126 | 4.1354 |
| 95 | 2.1747 | 4.7265 |
| 99 | 3.6027 | 6.7063 |

### Niveles de seguridad propuestos

Esta escala es una interpretación inicial; debe contrastarse con la distribución de
las distancias de los fraudes:

| Región | Interpretación |
|---|---|
| $d_M(x)\leq\rho_{50}$ | Seguridad extrema: comportamiento muy central |
| $\rho_{50}<d_M(x)\leq\rho_{75}$ | Seguridad alta |
| $\rho_{75}<d_M(x)\leq\rho_{90}$ | Seguridad moderada |
| $\rho_{90}<d_M(x)\leq\rho_{95}$ | Seguridad baja; revisar señales adicionales |
| $\rho_{95}<d_M(x)\leq\rho_{99}$ | Peligro |
| $d_M(x)>\rho_{99}$ | Peligro extremo |

No debe afirmarse que estas categorías son óptimas hasta calcular qué porcentaje de
fraudes cae en cada intervalo.

### Validación en $X_{test,pca}$ con diez componentes

La matriz se presenta en el orden **TN, FP, FN, TP**.

| Percentil | Matriz de confusión | Recall fraude | Especificidad |
|---:|---|---:|---:|
| 50 | (198, 177, 3, 7) | 70% | 52.80% |
| 75 | (300, 75, 8, 2) | 20% | 80.00% |
| 90 | (343, 32, 8, 2) | 20% | 91.47% |
| 95 | (360, 15, 9, 1) | 10% | 96.00% |
| 99 | (374, 1, 10, 0) | 0% | 99.73% |

El percentil 50 detectó 7 de los 10 fraudes, pero produjo 177 falsas alarmas. Los
percentiles altos redujeron los falsos positivos a costa de perder casi todos los
fraudes. La elección del radio es, por tanto, una decisión de costo y no solamente una
decisión geométrica.

![Conjuntos de nivel de Mahalanobis](figures/mahalanobis_conjuntos_nivel.png)

### ¿Pierde eficiencia el método con solo dos componentes?

En el plano PCA, si $z=(z_1,z_2)^T$, cada conjunto de nivel se escribe como

$$
B_\rho=\left\{z:(z-\mu_L)^T(\Sigma_L+\varepsilon I)^{-1}
(z-\mu_L)\leq\rho^2\right\}.
$$

Este conjunto es una elipse centrada en la media legítima $\mu_L$. Si
$\Sigma_L=Q\operatorname{diag}(\lambda_1,\lambda_2)Q^T$, los autovectores de $Q$
determinan su orientación y los semiejes miden aproximadamente
$\rho\sqrt{\lambda_1}$ y $\rho\sqrt{\lambda_2}$. Los radios
$\rho_{50},\rho_{75},\rho_{90},\rho_{95},\rho_{99}$ producen elipses anidadas que
contienen esos porcentajes empíricos de transacciones legítimas. El segundo $\rho_{95}$
del enunciado debe interpretarse como $\rho_{99}$.

Sí se pierde eficacia estadística: dos componentes explican solo 22.02% de la
varianza, por lo que se descarta 77.98%. Diez componentes explican 66.92%. La
proyección 2D puede superponer transacciones que estaban separadas en las componentes
omitidas.

La comparación al percentil 50 respalda esta conclusión:

| Componentes | Tiempo | Matriz $(TN,FP,FN,TP)$ | Recall |
|---:|---:|---|---:|
| 2 | 0.00323 s | (176, 199, 6, 4) | 40% |
| 10 | 0.00491 s | (198, 177, 3, 7) | 70% |

Con dos componentes se detectaron 4 de 10 fraudes y con diez se detectaron 7 de 10;
además, la representación 10D produjo 22 falsos positivos menos.

En el sentido computacional ocurre lo contrario: dos dimensiones son más rápidas y la
matriz de covarianza es menor. Por eso hay que distinguir:

- **Eficiencia computacional:** mejora ligeramente con dos componentes y la gráfica es
  posible directamente.
- **Eficacia estadística:** empeora porque se conserva menos varianza y, en este
  experimento, disminuye el recall de fraude.

Por tanto, las dos primeras componentes son apropiadas para fines didácticos y de
visualización, pero las diez componentes son más adecuadas para el detector final.

---

## 3. Segunda propuesta: kernel de Christoffel-Darboux

### Base de grado dos y matriz de momentos

Para $x=(x_1,x_2)$,

$$
\Phi_2(x)=(1,x_1,x_2,x_1^2,x_1x_2,x_2^2).
$$

Si $D$ contiene los vectores $\Phi_2(x_i)^T$ de las $N$ transacciones legítimas, la
matriz empírica de momentos es

$$
M=\frac{1}{N}D^TD
 =\frac{1}{N}\sum_{i=1}^N\Phi(x_i)\Phi(x_i)^T.
$$

El puntaje de Christoffel-Darboux usado es

$$
p_{CD}(x)=\Phi(x)^T(M+\varepsilon I)^{-1}\Phi(x).
$$

Un valor pequeño indica que $\Phi(x)$ está bien representado por la geometría de los
datos legítimos; un valor grande indica rareza.

### ¿Qué relación existe con Mahalanobis?

Ambos métodos usan una forma cuadrática con una matriz de segundo momento o
covarianza inversa. El kernel CD puede verse como una generalización de Mahalanobis al
espacio de características polinomiales.

La relación es especialmente clara para $\Phi_1(x)=(1,x^T)^T$. Si

$$
M=\mathbb{E}\bigl(\Phi_1(X)\Phi_1(X)^T\bigr),
$$

entonces, usando $\mu=\mathbb{E}(X)$ y
$\Sigma=\mathbb{E}\bigl((X-\mu)(X-\mu)^T\bigr)$,

$$
M=
\begin{pmatrix}
1 & \mu^T\\
\mu & \Sigma+\mu\mu^T
\end{pmatrix}.
$$

Usando el complemento de Schur del bloque $A=1$,

$$
S=(\Sigma+\mu\mu^T)-\mu(1)^{-1}\mu^T=\Sigma.
$$

La fórmula de inversión por bloques produce

$$
M^{-1}=
\begin{pmatrix}
1+\mu^T\Sigma^{-1}\mu & -\mu^T\Sigma^{-1}\\
-\Sigma^{-1}\mu & \Sigma^{-1}
\end{pmatrix}.
$$

Al evaluar la forma cuadrática y usar que $\Sigma^{-1}$ es simétrica,

$$
\begin{aligned}
\Phi_1(x)^TM^{-1}\Phi_1(x)
&=1+\mu^T\Sigma^{-1}\mu-2\mu^T\Sigma^{-1}x
  +x^T\Sigma^{-1}x\\
&=1+(x-\mu)^T\Sigma^{-1}(x-\mu).
\end{aligned}
$$

Por tanto, sin regularización y con $\Sigma$ invertible, se obtiene

$$
\Phi_1(x)^TM^{-1}\Phi_1(x)
=1+(x-\mu)^T\Sigma^{-1}(x-\mu).
$$

El término constante $1$ procede del primer monomio de $\Phi_1$. La parte restante es
exactamente la distancia de Mahalanobis al cuadrado. Con grados mayores se conserva la
misma estructura cuadrática, pero aplicada a potencias e interacciones; por ello CD es
una generalización no lineal de Mahalanobis en el espacio de características.

La igualdad es exacta para momentos poblacionales sin regularización. En el algoritmo
se usan momentos empíricos y $M+\varepsilon I$, así que se obtiene una versión
regularizada de esta relación.

Una forma sencilla de observarlo es el caso unidimensional. Si $X$ tiene media $\mu$ y
varianza $\sigma^2$, entonces

$$
M=\begin{pmatrix}1&\mu\\\mu&\mu^2+\sigma^2\end{pmatrix},
\qquad
M^{-1}=\frac{1}{\sigma^2}
\begin{pmatrix}\mu^2+\sigma^2&-\mu\\-\mu&1\end{pmatrix}.
$$

Por tanto,

$$
\begin{pmatrix}1&x\end{pmatrix}M^{-1}
\begin{pmatrix}1\\x\end{pmatrix}
=1+\frac{(x-\mu)^2}{\sigma^2}.
$$

El término constante no cambia el orden de rareza ni la forma de los niveles; solamente
desplaza el umbral. Para grado dos, la misma forma cuadrática se calcula sobre
$(1,x_1,x_2,x_1^2,x_1x_2,x_2^2)$ y se convierte en una frontera de grado máximo cuatro
en el espacio original.

### ¿$p_{CD}$ es una distancia al origen? ¿Sus niveles son bolas centradas?

No. $p_{CD}$ es un **puntaje polinomial de rareza**, no una métrica. Como
$M+\varepsilon I$ es definida positiva y la base incluye el término constante,

$$
\Phi(0)=(1,0,\ldots,0)^T
\quad\Longrightarrow\quad p_{CD}(0)>0.
$$

Esto contradice la propiedad $d(0,0)=0$ que debería satisfacer una distancia al
origen. Además:

- No recibe dos puntos como argumentos.
- No tiene por qué valer cero en el origen.
- No satisface las propiedades de simetría o desigualdad triangular de una distancia.
- El término constante de $\Phi$ y los momentos de los datos desplazan y deforman los
  conjuntos de nivel.

Por tanto,

$$
S_\rho=\{x:p_{CD}(x)\leq\rho\}
$$

no tiene que ser una bola ni estar centrado en el origen. Su centro y su forma dependen
de los momentos de los datos legítimos. Con una base lineal se recuperan elipses
relacionadas con Mahalanobis; con una base de grado dos, $p_{CD}$ puede tener grado
cuatro y producir fronteras asimétricas, no convexas o con varios lóbulos.

### ¿Por qué $M+\varepsilon I$ siempre es invertible?

$M=D^TD/N$ es simétrica porque $M^T=M$ y es semidefinida positiva, pues para cualquier
vector $z$,

$$
z^TMz=\frac{1}{N}\|Dz\|_2^2\geq0.
$$

Puede ser singular cuando las columnas de $D$ son dependientes, cuando el número de
monomios es grande respecto al número de observaciones o cuando existen características
redundantes. Si $\varepsilon>0$, para cualquier $z\neq0$,

$$
z^T(M+\varepsilon I)z
=\frac{1}{N}\|Dz\|_2^2+\varepsilon\|z\|_2^2>0.
$$

Así, $M+\varepsilon I$ es definida positiva. Espectralmente,

$$
\lambda_i(M+\varepsilon I)=\lambda_i(M)+\varepsilon>0.
$$

Por ello ningún autovalor es cero y la matriz es invertible. La regularización también
mejora el condicionamiento: impide que autovalores muy pequeños amplifiquen el error
numérico. Se usó $\varepsilon=10^{-6}$; un valor demasiado grande estabilizaría más,
pero deformaría en exceso la geometría aprendida.

### Niveles obtenidos para grado dos y dos componentes

| Percentil | $\rho$ del kernel CD |
|---:|---:|
| 50 | 3.1756 |
| 75 | 4.8485 |
| 90 | 9.4188 |
| 95 | 13.4152 |
| 99 | 39.3019 |

![Conjuntos de nivel del kernel CD de grado 2](figures/kernel_cd_grado_2_conjuntos_nivel.png)

### Base de polinomios de grado cuatro

En dos variables se incluyen todos los monomios $x_1^a x_2^b$ tales que
$a+b\leq4$:

$$
\begin{aligned}
\Phi_4(x)=(&1,\\
&x_1,x_2,\\
&x_1^2,x_1x_2,x_2^2,\\
&x_1^3,x_1^2x_2,x_1x_2^2,x_2^3,\\
&x_1^4,x_1^3x_2,x_1^2x_2^2,x_1x_2^3,x_2^4).
\end{aligned}
$$

Hay 1 monomio de grado cero, 2 de grado uno, 3 de grado dos, 4 de grado tres y 5 de
grado cuatro; por tanto, son $1+2+3+4+5=15$ monomios. En general, mediante el argumento
de estrellas y barras, para $d$ variables y grado total máximo $r$ hay

$$
\binom{d+r}{r}
$$

monomios. Cada incremento de grado no solo agrega potencias puras, sino también todas
las interacciones cuyo grado total no supera $r$.

![Conjuntos de nivel del kernel CD de grado 4](figures/kernel_cd_grado_4_conjuntos_nivel.png)

### ¿Qué sucede al usar 5, 7 y 10 componentes?

Para grado dos, el tamaño de la base crece de la siguiente manera:

| Componentes $d$ | Monomios $\binom{d+2}{2}$ |
|---:|---:|
| 2 | 6 |
| 5 | 21 |
| 7 | 36 |
| 10 | 66 |

Para grado cuatro el crecimiento es mucho mayor:

| Componentes $d$ | Monomios $\binom{d+4}{4}$ |
|---:|---:|
| 2 | 15 |
| 5 | 126 |
| 7 | 330 |
| 10 | 1,001 |

Esto explica el aumento del tiempo de ejecución y de la sensibilidad numérica. La
regularización se vuelve más importante y no debe elegirse el grado solo por la
apariencia detallada de la frontera.

En dos componentes y percentil 50, el grado dos obtuvo
$(TN,FP,FN,TP)=(177,198,6,4)$, recall de 40% y tiempo de 0.00433 s. El grado cuatro
obtuvo $(175,200,4,6)$, recall de 60% y tiempo de 0.00927 s. Detectó dos fraudes más,
pero aumentó los falsos positivos y duplicó aproximadamente el tiempo. Por tanto, una
frontera más flexible no es automáticamente mejor: debe evaluarse en prueba y en
función del costo de cada error.

### Validación del kernel CD de grado dos

Resultados representativos, en orden **TN, FP, FN, TP**:

| Componentes | Percentil | Matriz | Recall fraude | Especificidad |
|---:|---:|---|---:|---:|
| 2 | 50 | (177, 198, 6, 4) | 40% | 47.20% |
| 5 | 50 | (191, 184, 4, 6) | 60% | 50.93% |
| 7 | 50 | (192, 183, 4, 6) | 60% | 51.20% |
| 10 | 50 | (195, 180, 3, 7) | 70% | 52.00% |
| 10 | 75 | (289, 86, 7, 3) | 30% | 77.07% |
| 10 | 95 | (355, 20, 9, 1) | 10% | 94.67% |
| 10 | 99 | (371, 4, 9, 1) | 10% | 98.93% |

En el percentil 50, aumentar de dos a diez componentes mejoró el recall de 40% a 70%.
Sin embargo, siguieron existiendo 180 falsos positivos. En este experimento, el kernel
CD de grado dos y diez componentes no superó claramente a Mahalanobis: ambos detectaron
7 fraudes en el percentil 50, pero Mahalanobis produjo 177 falsos positivos y CD 180.

---

## 4. Comparación crítica de los métodos

| Método | Configuración | Matriz (TN, FP, FN, TP) | Precisión fraude | Recall | F1 |
|---|---|---|---:|---:|---:|
| Mahalanobis | 10 comp., p50 | (198, 177, 3, 7) | 3.80% | 70% | 7.22% |
| Mahalanobis | 10 comp., p75 | (300, 75, 8, 2) | 2.60% | 20% | 4.60% |
| CD grado 2 | 10 comp., p50 | (195, 180, 3, 7) | 3.74% | 70% | 7.11% |
| CD grado 2 | 10 comp., p75 | (289, 86, 7, 3) | 3.37% | 30% | 6.06% |

### Conclusiones que sí respaldan los resultados

1. **El umbral domina el comportamiento del detector.** Los percentiles bajos recuperan
   más fraudes, pero generan muchas alertas falsas.
2. **Dos componentes son insuficientes como modelo principal.** Solo explican 22.02%
   de la varianza y el CD bidimensional obtuvo menor recall que su versión de diez
   componentes en el percentil 50.
3. **Diez componentes ayudan, pero no resuelven el desbalance.** Solo hay diez fraudes
   en prueba; una observación cambia el recall en diez puntos porcentuales.
4. **CD no mostró todavía una ventaja cuantitativa clara sobre Mahalanobis.** En la
   comparación disponible de grado dos, Mahalanobis fue ligeramente mejor al mismo
   percentil 50.
5. **La exactitud no es una métrica suficiente.** El modelo que predijera todo como
   legítimo tendría $375/385=97.40\%$ de exactitud y detectaría cero fraudes. Deben
   reportarse recall, precisión, F1, especificidad y, de ser posible, PR-AUC.
6. **No debe concluirse que un grado mayor es mejor solo por la gráfica.** Aún falta
   registrar matrices de confusión y tiempos para los grados 3 a 8.

### Limitaciones que conviene declarar

- El conjunto de prueba contiene únicamente diez fraudes.
- Los radios se calibraron con cuantiles de datos legítimos, no optimizando un costo
  de negocio.
- La selección final del percentil usando repetidamente $X_{test}$ convertiría la
  prueba en validación. Para un estudio más riguroso hace falta separar validación y
  prueba final.
- PCA maximiza varianza total, no separación entre fraude y no fraude.
- Las variables identificadoras numéricas o indicadores derivados deben revisarse para
  evitar fuga de información.

---

## 5. Tiempo de ejecución

Los tiempos se reprodujeron con el mismo CSV, partición estratificada (`random_state=42`),
escalamiento y PCA de la notebook. Se midió el detector completo -ajuste de covarianza o
matriz de momentos, cálculo del percentil 50 y predicción de $X_{test,pca}$-, excluyendo
la preparación común de datos y el PCA. Se reporta la mediana de 11 repeticiones:

| Método | Dimensión | Grado | Tiempo mediano |
|---|---:|---:|---:|
| Mahalanobis | 2 | - | 0.00323 s |
| Mahalanobis | 10 | - | 0.00491 s |
| CD | 2 | 2 | 0.00433 s |
| CD | 10 | 2 | 0.10536 s |
| CD | 2 | 4 | 0.00927 s |

El siguiente patrón permite repetir la medición dentro de la notebook:

```python
from time import perf_counter

def medir_metodo(funcion, repeticiones=11):
    tiempos = []
    resultado = None
    for _ in range(repeticiones):
        inicio = perf_counter()
        resultado = funcion()
        tiempos.append(perf_counter() - inicio)
    return resultado, np.median(tiempos)


def ejecutar_mahalanobis_10d():
    referencia = X_train_pca[mascara_legitima_train, :10]
    return calcular_distancias_mahalanobis(
        X_test_pca[:, :10], X_referencia=referencia
    )


def ejecutar_cd_10d_grado_2():
    referencia = X_train_pca[mascara_legitima_train, :10]
    momentos = calcular_matriz_momentos(referencia, grado=2)
    return calcular_kernel_cd(
        X_test_pca[:, :10], momentos, grado=2
    )


_, tiempo_mahalanobis = medir_metodo(ejecutar_mahalanobis_10d)
_, tiempo_cd = medir_metodo(ejecutar_cd_10d_grado_2)

print(f"Mahalanobis: {tiempo_mahalanobis:.6f} s")
print(f"CD grado 2: {tiempo_cd:.6f} s")
```

Para una comparación justa siempre se debe aclarar si el tiempo incluye:

- construcción de la covarianza o matriz de momentos;
- regularización y resolución del sistema;
- evaluación sobre $X_{test,pca}$;
- PCA o solamente el detector.

En el reporte se informa **ajuste + predicción** y la mediana, no una sola ejecución.

---

## 6. Borrador del reporte de una hoja

> Esta sección se condensó y maquetó en el PDF final de una sola página.

### Objetivo y datos

Se compararon dos detectores geométricos de fraude -Mahalanobis y
Christoffel-Darboux- usando transacciones mexicanas. De 1,921 observaciones, 1,536 se
usaron para entrenamiento y 385 para prueba estratificada, con 10 fraudes en prueba.
Las 26 variables numéricas se estandarizaron con parámetros de entrenamiento y se
proyectaron mediante PCA. Dos componentes explicaron 22.02% de la varianza y diez,
66.92%.

### Resultados principales

| Método | Configuración | Tiempo | Var. expl. | Matriz (TN, FP, FN, TP) |
|---|---|---:|---:|---|
| Mahalanobis | 2 comp., p50 | 0.00323 s | 22.02% | (176, 199, 6, 4) |
| Mahalanobis | 10 comp., p50 | 0.00491 s | 66.92% | (198, 177, 3, 7) |
| CD grado 2 | 2 comp., p50 | 0.00433 s | 22.02% | (177, 198, 6, 4) |
| CD grado 2 | 10 comp., p50 | 0.10536 s | 66.92% | (195, 180, 3, 7) |
| CD grado 4 | 2 comp., p50 | 0.00927 s | 22.02% | (175, 200, 4, 6) |

### Conclusión breve para el reporte

El percentil 50 obtuvo el mayor recall observado: ambos métodos detectaron 7 de 10
fraudes. Mahalanobis produjo ligeramente menos falsos positivos (177 frente a 180), por
lo que el kernel CD de grado dos no mostró una ventaja cuantitativa en esta prueba. Al
aumentar el percentil disminuyeron las alertas falsas, pero se perdieron la mayoría de
los fraudes. Dos componentes son apropiados para visualización, no para el detector
final, pues explican solo 22.02% de la varianza. Debido al fuerte desbalance y a los diez
fraudes disponibles en prueba, estos resultados deben considerarse preliminares.

Figuras sugeridas para la hoja:

- `figures/mahalanobis_conjuntos_nivel.png`
- `figures/kernel_cd_grado_2_conjuntos_nivel.png`

---

## 7. Guía para estudiar la defensa escrita

### Ideas que hay que poder explicar sin memorizar código

1. **Estandarización:** evita que la escala determine artificialmente el PCA.
2. **SVD y PCA:** las componentes son vectores singulares derechos; las coordenadas son
   $ZV_k=U_k\Sigma_k$.
3. **Fuga de datos:** `fit` solo en entrenamiento; en prueba únicamente `transform`.
4. **Mahalanobis:** distancia euclidiana después de corregir escala y correlaciones.
5. **Matriz de momentos:** promedio empírico de $\Phi(x)\Phi(x)^T$.
6. **Relación entre métodos:** CD es una forma cuadrática tipo Mahalanobis en un espacio
   polinomial.
7. **Regularización:** desplaza los autovalores por $\varepsilon$ y garantiza
   invertibilidad.
8. **Grado del kernel:** aumenta flexibilidad y número de monomios, pero también costo y
   riesgo de sobreajuste.
9. **Percentil:** controla el intercambio entre falsos positivos y falsos negativos.
10. **Desbalance:** la exactitud puede ser engañosa; interesa especialmente el recall de
    fraude y la precisión de las alertas.

### Preguntas de autoevaluación

- ¿Por qué $D^TD/N$ es semidefinida positiva?
- ¿Por qué el kernel CD no es una distancia?
- ¿Cómo cambia el número de monomios al aumentar dimensión o grado?
- ¿Qué sucede si se ajusta el escalador con todos los datos?
- ¿Por qué un percentil 99 puede tener gran exactitud y ser inútil para detectar fraude?
- ¿Qué diferencia hay entre eficiencia computacional y eficacia predictiva?
- ¿Por qué no basta comparar las fronteras de forma visual?
- ¿Qué costo representa un falso positivo y cuál un falso negativo?

### Pendientes antes de entregar

- [x] Medir y registrar tiempos con el mismo protocolo para los métodos comparados.
- [ ] Obtener matrices de confusión para CD grado 4 y para los grados que se decida reportar.
- [ ] Elegir un criterio explícito para el umbral: costo, recall mínimo o validación separada.
- [ ] Revisar que el reporte final quepa realmente en una hoja.
- [ ] Incluir solo dos gráficas legibles y con leyenda clara.
- [ ] Practicar la derivación de SVD/PCA y la prueba de invertibilidad de $M+\varepsilon I$.
- [ ] Escribir las respuestas matemáticas a mano con notación consistente.

