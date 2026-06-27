#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  2 21:58:31 2026

@author: joan
"""

# %% Import libraries
import os  # noqa

os.environ["KERAS_BACKEND"] = "torch"  # noqa

from keras.layers import (
    LSTM,
    Dense,
    Input,
    Bidirectional,
    Flatten,
    TimeDistributed,
    Conv1D,
    MaxPooling1D,
    ConvLSTM2D,
)  # noqa
from keras.models import Sequential  # noqa
from numpy import array  # noqa


# %% Split a univariate sequence into samples


def split_sequence(sequence, n_steps):
    X, y = [], []
    for i in range(len(sequence)):
        end_ix = i + n_steps

        if end_ix > len(sequence) - 1:
            break

        seq_x, seq_y = sequence[i:end_ix], sequence[end_ix]
        X.append(seq_x)
        y.append(seq_y)

    return array(X), array(y)


# %%
raw_seq = [10, 20, 30, 40, 50, 60, 70, 80, 90]
n_steps = 3

X, y = split_sequence(raw_seq, n_steps)
for i in range(len(X)):
    print(X[i], y[i])

# %% Vanilla LSTM
n_features = 1
X = X.reshape(X.shape[0], X.shape[1], n_features)

model = Sequential()
model.add(Input(shape=(n_steps, n_features)))
model.add(LSTM(50, activation="relu"))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mse")

model.fit(X, y, epochs=200, verbose=0)

# %% Demonstrate prediction
x_input = array([70, 80, 90])
x_input = x_input.reshape((1, n_steps, n_features))
yhat = model.predict(x_input, verbose=0)
print(yhat)

# %% Stacked LSTM
model_stacked = Sequential()
model_stacked.add(Input(shape=(n_steps, n_features)))
model_stacked.add(LSTM(50, activation="relu", return_sequences=True))
model_stacked.add(LSTM(50, activation="relu"))
model_stacked.add(Dense(1))
model_stacked.compile(optimizer="adam", loss="mse")

# %% Fit model
model_stacked.fit(X, y, epochs=200, verbose=0)

# %% Demonstrate prediction
yhat = model_stacked.predict(x_input, verbose=0)
print(yhat)

# %% Bidirectional LSTM
model_bid = Sequential()
model_bid.add(Input(shape=(n_steps, n_features)))
model_bid.add(Bidirectional(LSTM(50, activation="relu")))
model_bid.add(Dense(1))
model_bid.compile(optimizer="adam", loss="mse")

# %% Fit the model
model_bid.fit(X, y, epochs=200, verbose=0)

# %% Demonstrate prediction
yhat = model_bid.predict(x_input, verbose=0)
print(yhat)

# %% CNN-LSTM
n_steps_cnn_lstm = 4

X_cnn_lstm, y_cnn_lstm = split_sequence(raw_seq, n_steps_cnn_lstm)

n_features = 1
n_seq = 2
n_steps_subs = 2

X_cnn_lstm = X_cnn_lstm.reshape(
    (X_cnn_lstm.shape[0], n_seq, n_steps_subs, n_features)
)

# %% Define model
model_cnn_lstm = Sequential()
model_cnn_lstm.add(Input(shape=(None, n_steps_subs, n_features)))
model_cnn_lstm.add(TimeDistributed(Conv1D(64, 1, activation="relu")))
model_cnn_lstm.add(TimeDistributed(MaxPooling1D()))
model_cnn_lstm.add(TimeDistributed(Flatten()))
model_cnn_lstm.add(LSTM(50, activation="relu"))
model_cnn_lstm.add(Dense(1))
model_cnn_lstm.compile(optimizer="adam", loss="mse")

# %% Fit model
model_cnn_lstm.fit(X_cnn_lstm, y_cnn_lstm, epochs=500, verbose=0)

# %% Demonstrate prediction
x_input_cnn_lstm = array([60, 70, 80, 90])
x_input_cnn_lstm = x_input_cnn_lstm.reshape(
    (1, n_seq, n_steps_subs, n_features)
)
yhat = model_cnn_lstm.predict(x_input_cnn_lstm)
print(yhat)

# %% Conv LSTM
n_steps = 4
X_conv_lstm, y_conv_lstm = split_sequence(raw_seq, n_steps)

n_features = 1
n_seq = 2
n_steps = 2
X_conv_lstm = X_conv_lstm.reshape(
    (X_conv_lstm.shape[0], n_seq, 1, n_steps, n_features)
)

# %% Define the model
model_conv_lstm = Sequential()
model_conv_lstm.add(Input(shape=(n_seq, 1, n_steps, n_features)))
model_conv_lstm.add(ConvLSTM2D(64, (1, 2), activation="relu"))
model_conv_lstm.add(Flatten())
model_conv_lstm.add(Dense(1))
model_conv_lstm.compile(optimizer="adam", loss="mse")

# %% Fit model
model_conv_lstm.fit(X_conv_lstm, y_conv_lstm, epochs=500, verbose=0)

# %% Demonstrate prediction
x_input = array([60, 70, 80, 90])
x_input = x_input.reshape((1, n_seq, 1, n_steps, n_features))
yhat = model_conv_lstm.predict(x_input, verbose=0)
print(yhat)
