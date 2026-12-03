from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _como_matriz(X: ArrayLike, nombre: str = "X") -> NDArray[np.float64]:
    """Convierte una entrada en una matriz numerica bidimensional valida."""
    matriz = np.asarray(X, dtype=float)
    if matriz.ndim != 2:
        raise ValueError(f"{nombre} debe ser una matriz bidimensional.")
    if matriz.shape[0] == 0 or matriz.shape[1] == 0:
        raise ValueError(f"{nombre} no puede estar vacia.")
    if not np.isfinite(matriz).all():
        raise ValueError(f"{nombre} contiene valores no finitos.")
    return matriz


def _validar_regularizacion(regularizacion: float) -> None:
    if regularizacion < 0:
        raise ValueError("regularizacion debe ser mayor o igual que cero.")


def calcular_distancias_mahalanobis(
    X: ArrayLike,
    X_referencia: ArrayLike | None = None,
    regularizacion: float = 1e-6,
    devolver_cuadradas: bool = False,
) -> NDArray[np.float64]:
    """Calcula la distancia de Mahalanobis respecto a datos de referencia.

    La media y la covarianza se estiman unicamente con ``X_referencia``. Si no
    se proporciona, se usa ``X`` como referencia. En el proyecto, la referencia
    debe contener solo las transacciones legitimas del conjunto de entrenamiento.

    Parameters
    ----------
    X:
        Observaciones que se desean evaluar, con forma ``(n, d)``.
    X_referencia:
        Observaciones usadas para estimar el centro y la covarianza.
    regularizacion:
        Valor sumado a la diagonal de la matriz de covarianza.
    devolver_cuadradas:
        Si es ``True``, devuelve :math:`d_M(x)^2` en vez de :math:`d_M(x)`.
    """
    _validar_regularizacion(regularizacion)
    observaciones = _como_matriz(X)
    referencia = (
        observaciones
        if X_referencia is None
        else _como_matriz(X_referencia, "X_referencia")
    )
    if observaciones.shape[1] != referencia.shape[1]:
        raise ValueError("X y X_referencia deben tener el mismo numero de columnas.")
    if referencia.shape[0] < 2:
        raise ValueError("X_referencia debe contener al menos dos observaciones.")

    centro = referencia.mean(axis=0)
    covarianza = np.atleast_2d(np.cov(referencia, rowvar=False, ddof=1))
    covarianza_regularizada = covarianza + regularizacion * np.eye(
        referencia.shape[1]
    )
    diferencias = observaciones - centro

    try:
        soluciones = np.linalg.solve(covarianza_regularizada, diferencias.T).T
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "La covarianza no es invertible; usa una regularizacion positiva."
        ) from error

    distancias_cuadradas = np.einsum("ij,ij->i", diferencias, soluciones)
    distancias_cuadradas = np.maximum(distancias_cuadradas, 0.0)
    if devolver_cuadradas:
        return distancias_cuadradas
    return np.sqrt(distancias_cuadradas)


def calcular_radios_percentiles(
    valores: ArrayLike,
    percentiles: ArrayLike = (50, 75, 90, 95, 99),
) -> dict[float, float]:
    """Obtiene los radios cuyos conjuntos de nivel contienen cada porcentaje."""
    datos = np.asarray(valores, dtype=float).reshape(-1)
    porcentajes = np.asarray(percentiles, dtype=float).reshape(-1)
    if datos.size == 0 or not np.isfinite(datos).all():
        raise ValueError("valores debe contener datos finitos.")
    if porcentajes.size == 0 or not np.isfinite(porcentajes).all():
        raise ValueError("percentiles debe contener datos finitos.")
    if np.any((porcentajes < 0) | (porcentajes > 100)):
        raise ValueError("Los percentiles deben estar entre 0 y 100.")

    radios = np.percentile(datos, porcentajes)
    return {
        float(porcentaje): float(radio)
        for porcentaje, radio in zip(porcentajes, radios, strict=True)
    }


def clasificar_por_radio_mahalanobis(
    distancias: ArrayLike,
    radio: float,
) -> NDArray[np.int_]:
    """Clasifica como fraude (1) una observacion situada fuera del radio dado."""
    valores = np.asarray(distancias, dtype=float).reshape(-1)
    if not np.isfinite(valores).all():
        raise ValueError("distancias contiene valores no finitos.")
    if not np.isfinite(radio) or radio < 0:
        raise ValueError("radio debe ser un numero finito mayor o igual que cero.")
    return (valores > radio).astype(int)


def generar_base_polinomial(
    X: ArrayLike,
    grado: int = 2,
    devolver_exponentes: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Evalua todos los monomios de grado total menor o igual que ``grado``.

    Para dos variables y grado dos, el orden es
    ``(1, x1, x2, x1**2, x1*x2, x2**2)``.
    """
    observaciones = _como_matriz(X)
    if not isinstance(grado, (int, np.integer)) or grado < 0:
        raise ValueError("grado debe ser un entero mayor o igual que cero.")

    dimension = observaciones.shape[1]
    exponentes: list[tuple[int, ...]] = []
    for grado_actual in range(grado + 1):
        for indices in combinations_with_replacement(range(dimension), grado_actual):
            exponente = [0] * dimension
            for indice in indices:
                exponente[indice] += 1
            exponentes.append(tuple(exponente))

    matriz_exponentes = np.asarray(exponentes, dtype=int)
    base = np.prod(
        observaciones[:, np.newaxis, :] ** matriz_exponentes[np.newaxis, :, :],
        axis=2,
    )
    if devolver_exponentes:
        return base, matriz_exponentes
    return base


def calcular_matriz_momentos(
    X: ArrayLike,
    grado: int = 2,
) -> NDArray[np.float64]:
    """Calcula la matriz empirica de momentos ``D.T @ D / N``."""
    base = generar_base_polinomial(X, grado=grado)
    return (base.T @ base) / base.shape[0]


def calcular_kernel_cd(
    X: ArrayLike,
    matriz_momentos: ArrayLike,
    grado: int = 2,
    regularizacion: float = 1e-6,
) -> NDArray[np.float64]:
    """Evalua ``Phi(x).T @ (M + epsilon I)^-1 @ Phi(x)`` para cada fila."""
    _validar_regularizacion(regularizacion)
    base = generar_base_polinomial(X, grado=grado)
    momentos = _como_matriz(matriz_momentos, "matriz_momentos")
    if momentos.shape[0] != momentos.shape[1]:
        raise ValueError("matriz_momentos debe ser cuadrada.")
    if momentos.shape[0] != base.shape[1]:
        raise ValueError(
            "matriz_momentos no coincide con el grado y la dimension de X."
        )

    momentos_regularizados = momentos + regularizacion * np.eye(momentos.shape[0])
    try:
        soluciones = np.linalg.solve(momentos_regularizados, base.T).T
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "La matriz de momentos no es invertible; usa una regularizacion positiva."
        ) from error

    valores = np.einsum("ij,ij->i", base, soluciones)
    return np.maximum(valores, 0.0)


def calcular_niveles_kernel_cd(
    valores_kernel: ArrayLike,
    percentiles: ArrayLike = (50, 75, 90, 95, 99),
) -> dict[float, float]:
    """Calcula los niveles rho del kernel CD para los percentiles indicados."""
    return calcular_radios_percentiles(valores_kernel, percentiles)
