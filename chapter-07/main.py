import os

os.environ["KERAS_BACKEND"] = "torch"

from numpy import array, hstack
from keras.models import Sequential, Model
from keras.layers import Dense, Input, Concatenate


def univariate_mlp_example():
    # Función para dividir una secuencia univariante en muestras
    def split_sequence(sequence: list, n_steps: int):
        X, y = [], []

        for i in range(len(sequence)):
            end_ix = i + n_steps
            if end_ix > len(sequence) - 1:
                break
            seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
            X.append(seq_x)
            y.append(seq_y)

        return array(X), array(y)

    # Definir datos univariantes
    raw_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    n_steps = 3
    # Dividir en muestras
    X, y = split_sequence(raw_seq, n_steps)

    for i in range(len(X)):
        print(X[i], y[i])

    # Definir el modelo
    model = Sequential()
    model.add(Input(shape=(X.shape[1],)))
    model.add(Dense(100, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")

    # Entrenar el modelo
    model.fit(X, y, epochs=2000, verbose=0)

    # Demostración del pronóstico
    x_input = array([70, 80, 90])
    print(x_input)
    print(x_input.shape)
    x_input = x_input.reshape((1, n_steps))
    print(x_input)
    print(x_input.shape)
    yhat = model.predict(x_input, verbose=0)
    print(yhat)


def multivariate_mlp_example():
    # Función para dividir secuencias multivariantes en muestras
    def split_sequences(sequences: list, n_steps: int):
        X, y = [], []

        for i in range(len(sequences)):
            end_ix = i + n_steps
            if end_ix > len(sequences):
                break
            seq_x, seq_y = sequences[i:end_ix, :-1], sequences[end_ix - 1, -1]
            X.append(seq_x)
            y.append(seq_y)

        return array(X), array(y)

    # Definir series de entrada
    in_seq1 = array([10, 20, 30, 40, 50, 60, 70, 80, 90])
    in_seq2 = array([15, 25, 35, 45, 55, 65, 75, 85, 95])
    out_seq = array([in_seq1[i] + in_seq2[i] for i in range(len(in_seq1))])

    # Reformatear a columnas
    in_seq1 = in_seq1.reshape((len(in_seq1), 1))
    in_seq2 = in_seq2.reshape((len(in_seq2), 1))
    out_seq = out_seq.reshape((len(out_seq), 1))
    print(in_seq1)
    print(in_seq2)
    print(out_seq)

    # Unir columnas horizontalmente
    dataset = hstack((in_seq1, in_seq2, out_seq))
    print(dataset)

    # Dividir en muestras
    n_steps = 3
    X, y = split_sequences(dataset, n_steps)
    print(X)
    print(y)
    print(X.shape, y.shape)

    # Aplanar entrada para el modelo MLP
    n_input = X.shape[1] * X.shape[2]
    X = X.reshape((X.shape[0], n_input))
    print(X)
    print(X.shape)

    # Definir el modelo
    model = Sequential()
    model.add(Input(shape=(n_input,)))
    model.add(Dense(100, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")

    # Entrenar el modelo
    model.fit(X, y, epochs=2000, verbose=0)

    # Demostración del pronóstico
    x_input = array([[80, 85], [90, 95], [100, 105]])
    print(x_input.shape)
    x_input = x_input.reshape((1, n_input))
    print(x_input.shape)
    yhat = model.predict(x_input, verbose=0)
    print(yhat)


def multiheaded_mlp_example():
    # Función para dividir secuencias multivariantes en muestras
    def split_sequences(sequences: list, n_steps: int):
        X, y = [], []

        for i in range(len(sequences)):
            end_ix = i + n_steps
            if end_ix > len(sequences):
                break
            seq_x, seq_y = sequences[i:end_ix, :-1], sequences[end_ix - 1, -1]
            X.append(seq_x)
            y.append(seq_y)

        return array(X), array(y)

    # Definir series de entrada
    in_seq1 = array([10, 20, 30, 40, 50, 60, 70, 80, 90])
    in_seq2 = array([15, 25, 35, 45, 55, 65, 75, 85, 95])
    out_seq = array([in_seq1[i] + in_seq2[i] for i in range(len(in_seq1))])

    # Reformatear a columnas
    in_seq1 = in_seq1.reshape((len(in_seq1), 1))
    in_seq2 = in_seq2.reshape((len(in_seq2), 1))
    out_seq = out_seq.reshape((len(out_seq), 1))
    print(in_seq1)
    print(in_seq2)
    print(out_seq)

    # Unir columnas horizontalmente
    dataset = hstack((in_seq1, in_seq2, out_seq))
    print(dataset)

    # Dividir en muestras
    n_steps = 3
    X, y = split_sequences(dataset, n_steps)
    print(X)
    print(y)
    print(X.shape, y.shape)

    # Separar los datos de entrada
    X1 = X[:, :, 0]
    X2 = X[:, :, 1]
    print(X1)
    print(X2)
    print(X1.shape, X2.shape)

    # Definir los dos modelos
    visible1 = Input(shape=(n_steps,))
    dense1 = Dense(100, activation="relu")(visible1)

    visible2 = Input(shape=(n_steps,))
    dense2 = Dense(100, activation="relu")(visible2)

    # Combinar los modelos de entrada
    merge = Concatenate()([dense1, dense2])
    output = Dense(1)(merge)
    model = Model(inputs=[visible1, visible2], outputs=output)
    model.compile(optimizer="adam", loss="mse")

    # Entrenar el modelo
    model.fit([X1, X2], y, epochs=2000, verbose=0)

    # Demostración del pronóstico
    x_input = array([[80, 85], [90, 95], [100, 105]])
    x1 = x_input[:, 0].reshape((1, n_steps))
    x2 = x_input[:, 1].reshape((1, n_steps))
    print(x1)
    print(x2)
    print(x1.shape, x2.shape)
    yhat = model.predict([x1, x2], verbose=0)
    print(yhat)


def multivariate_output_example():
    # Función para dividir secuencias multivariantes en muestras
    def split_sequences(sequences, n_steps):
        X, y = list(), list()

        for i in range(len(sequences)):
            end_ix = i + n_steps
            if end_ix > len(sequences) - 1:
                break
            seq_x, seq_y = sequences[i:end_ix, :], sequences[end_ix, :]
            X.append(seq_x)
            y.append(seq_y)

        return array(X), array(y)

    # Definir series de entrada
    in_seq1 = array([10, 20, 30, 40, 50, 60, 70, 80, 90])
    in_seq2 = array([15, 25, 35, 45, 55, 65, 75, 85, 95])
    out_seq = array([in_seq1[i] + in_seq2[i] for i in range(len(in_seq1))])
    print(in_seq1)
    print(in_seq2)
    print(out_seq)

    # Convertir a la estructura [rows, columns]
    in_seq1 = in_seq1.reshape((len(in_seq1), 1))
    in_seq2 = in_seq2.reshape((len(in_seq2), 1))
    out_seq = out_seq.reshape((len(out_seq), 1))
    print(in_seq1)
    print(in_seq2)
    print(out_seq)

    # Unir columnas horizontalmente
    dataset = hstack((in_seq1, in_seq2, out_seq))
    print(dataset)

    # Dividir en muestras
    n_steps = 3
    X, y = split_sequences(dataset, n_steps)
    print(X)
    print(y)
    print(X.shape, y.shape)

    # Aplanar entrada para el modelo MLP
    n_input = X.shape[1] * X.shape[2]
    X = X.reshape((X.shape[0], n_input))
    n_output = y.shape[1]
    print(X)
    print(X.shape)

    # Definir el modelo
    model = Sequential()
    model.add(Input(shape=(n_input,)))
    model.add(Dense(100, activation="relu"))
    model.add(Dense(n_output))
    model.compile(optimizer="adam", loss="mse")

    # Entrenar el modelo
    model.fit(X, y, epochs=2000, verbose=0)

    # Demostración del pronóstico
    x_input = array([[70, 75, 145], [80, 85, 165], [90, 95, 185]])
    x_input = x_input.reshape((1, n_input))
    yhat = model.predict(x_input, verbose=0)
    print(yhat)

    # ------------------- Modelo MLP Multi-output -------------------
    X, y = split_sequences(dataset, n_steps)
    print(X)
    print(y)
    print(X.shape, y.shape)

    # Aplanar entrada para el modelo MLP
    n_input = X.shape[1] * X.shape[2]
    X = X.reshape((X.shape[0], n_input))

    # Separar las salidas
    y1 = y[:, 0].reshape((y.shape[0], 1))
    y2 = y[:, 1].reshape((y.shape[0], 1))
    y3 = y[:, 2].reshape((y.shape[0], 1))

    # Definir el modelo
    visible = Input(shape=(n_input,))
    dense = Dense(100, activation="relu")(visible)
    output1 = Dense(1)(dense)
    output2 = Dense(1)(dense)
    output3 = Dense(1)(dense)
    model = Model(inputs=visible, outputs=[output1, output2, output3])
    model.compile(optimizer="adam", loss="mse")

    # Entrenar el modelo
    model.fit(X, [y1, y2, y3], epochs=2000, verbose=0)

    # Demostración del pronóstico
    x_input = array([[70, 75, 145], [80, 85, 165], [90, 95, 185]])
    x_input = x_input.reshape((1, n_input))
    yhat = model.predict(x_input, verbose=0)
    print(yhat)


def univariate_multistep_vectoroutput_mlp_example():
    def split_sequences(sequences, n_steps_in, n_steps_out):
        X, y = [], []

        for i in range(len(sequences)):
            end_ix = i + n_steps_in
            out_end_ix = end_ix + n_steps_out
            if out_end_ix > len(sequences):
                break
            seq_x, seq_y = sequences[i:end_ix], sequences[end_ix:out_end_ix]
            X.append(seq_x)
            y.append(seq_y)

        return array(X), array(y)

    raw_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    n_steps_in, n_steps_out = 3, 2
    X, y = split_sequences(raw_seq, n_steps_in, n_steps_out)
    print(X)
    print(y)
    print(X.shape, y.shape)

    model = Sequential()
    model.add(Input(shape=(n_steps_in,)))
    model.add(Dense(100, activation="relu"))
    model.add(Dense(n_steps_out))
    model.compile(optimizer="adam", loss="mse")

    # Entrenar el modelo
    model.fit(X, y, epochs=2000, verbose=0)

    # Demostración del pronóstico
    x_input = array([70, 80, 90])
    x_input = x_input.reshape((1, n_steps_in))
    yhat = model.predict(x_input, verbose=0)
    print(yhat)


def multivariate_multistep_mlp_example():
    def split_sequences(sequences, n_steps_in, n_steps_out):
        X, y = list(), list()
        for i in range(len(sequences)):
            # find the end of this pattern
            end_ix = i + n_steps_in
            out_end_ix = end_ix + n_steps_out - 1
            # check if we are beyond the dataset
            if out_end_ix > len(sequences):
                break
            # gather input and output parts of the pattern
            seq_x, seq_y = (
                sequences[i:end_ix, :-1],
                sequences[end_ix - 1 : out_end_ix, -1],
            )
            X.append(seq_x)
            y.append(seq_y)
        return array(X), array(y)

    # define input sequence
    in_seq1 = array([10, 20, 30, 40, 50, 60, 70, 80, 90])
    in_seq2 = array([15, 25, 35, 45, 55, 65, 75, 85, 95])
    out_seq = array([in_seq1[i] + in_seq2[i] for i in range(len(in_seq1))])
    # convert to [rows, columns] structure
    in_seq1 = in_seq1.reshape((len(in_seq1), 1))
    in_seq2 = in_seq2.reshape((len(in_seq2), 1))
    out_seq = out_seq.reshape((len(out_seq), 1))
    # horizontally stack columns
    dataset = hstack((in_seq1, in_seq2, out_seq))
    # choose a number of time steps
    n_steps_in, n_steps_out = 3, 2
    # convert into input/output
    X, y = split_sequences(dataset, n_steps_in, n_steps_out)
    print(X.shape, y.shape)
    # flatten input
    n_input = X.shape[1] * X.shape[2]
    X = X.reshape((X.shape[0], n_input))
    # define model
    model = Sequential()
    model.add(Input(shape=(n_input,)))
    model.add(Dense(100, activation="relu"))
    model.add(Dense(n_steps_out))
    model.compile(optimizer="adam", loss="mse")
    # fit model
    model.fit(X, y, epochs=2000, verbose=0)
    # demonstrate prediction
    x_input = array([[70, 75], [80, 85], [90, 95]])
    x_input = x_input.reshape((1, n_input))
    yhat = model.predict(x_input, verbose=0)
    print(yhat)


# Función principal para ejecutar los ejemplos
def main():
    # univariate_mlp_example()
    # multivariate_mlp_example()
    # multiheaded_mlp_example()
    # multivariate_output_example()
    # univariate_multistep_vectoroutput_mlp_example()
    multivariate_multistep_mlp_example()


if __name__ == "__main__":
    main()
