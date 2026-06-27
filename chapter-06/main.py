from numpy import array
from numpy._typing import NDArray


def split_sequence(sequence: NDArray, n_steps: int) -> tuple[NDArray, NDArray]:
    X, y = [], []

    for i in range(len(sequence)):
        end_ix = i + n_steps
        if end_ix > len(sequence) - 1:
            break
        seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
        X.append(seq_x)
        y.append(seq_y)

    return array(X), array(y)


def main():
    # Definir serie temporal univariada
    series = array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    print(series.shape)

    # Transformarla a un problema de aprendizaje supervisado
    X, y = split_sequence(series, 3)
    print(X.shape, y.shape)
    print(X)
    print(y)

    # Transformar los inputs de [samples, features] a [samples, timesteps, features]
    X = X.reshape((X.shape[0], X.shape[1], 1))
    print(X.shape)

    # -----------
    # Ejemplo de preparación de datos para un problema de aprendizaje supervisado
    # -----------

    # Generar datos
    data = []
    n = 5000

    for i in range(n):
        data.append([i + 1, (i + 1) * 10])

    data = array(data)
    print(data[:5, :])
    print(data.shape)

    # Quitar el tiempo
    data = data[:, 1]
    print(data.shape)

    # Transformarla a un problema de aprendizaje supervisado
    samples = []
    length = 200

    for i in range(0, n, length):
        sample = data[i : i + length]
        samples.append(sample)

    data = array(samples)
    print(data.shape)

    # Transformar los inputs de [samples, features] a [samples, timesteps, features]
    data = data.reshape((len(samples), length, 1))
    print(data.shape)


if __name__ == "__main__":
    main()
