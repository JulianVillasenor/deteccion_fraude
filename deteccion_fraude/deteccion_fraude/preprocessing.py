
from sklearn.model_selection import train_test_split


def separar_entrenamiento_prueba(
    df,
    target="is_fraud",
    test_size=0.20,
    random_state=42,
):
    """
    Separa las características y etiquetas en
    conjuntos de entrenamiento y prueba.

    Utiliza estratificación para conservar
    la proporción de fraudes.
    """

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test
