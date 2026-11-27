"""Model definitions, with the hyperparameters used in the notebooks.

TensorFlow is imported lazily so the classical baselines run without it.
"""
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR


# ---- classical baselines (inputs: flattened windows) ---------------------------------

def knn(n_neighbors: int = 8):
    return KNeighborsRegressor(n_neighbors=n_neighbors)


def svr_rbf(C: float = 10.0, epsilon: float = 0.1):
    return SVR(kernel="rbf", C=C, epsilon=epsilon)


def mlp():
    return MLPRegressor(hidden_layer_sizes=(16, 8, 4), activation="relu", solver="adam",
                        alpha=0.01, learning_rate_init=0.01, max_iter=100, random_state=0)


# ---- recurrent / convolutional models (inputs: windows of shape (T, F)) ----------------

def stacked_lstm(n_features: int, window: int):
    from tensorflow.keras import Sequential, layers
    return Sequential([
        layers.Input((window, n_features)),
        layers.LSTM(100, return_sequences=True, activation="relu"),
        layers.Dropout(0.2),
        layers.LSTM(100, return_sequences=True, activation="relu"),
        layers.Dropout(0.2),
        layers.LSTM(50, activation="relu"),
        layers.Dense(20, activation="relu"),
        layers.Dense(1),
    ])


def cnn_lstm(n_features: int, window: int):
    """DeepLOB-style network (Zhang, Zohren & Roberts, 2019), adapted to this feature layout.

    conv blocks over (time, feature) -> inception module -> LSTM(64) -> linear output.
    """
    from tensorflow.keras import Model, layers

    def conv_block(x):
        x = layers.Conv2D(32, (1, 2), strides=(1, 2), padding="same", activation="relu")(x)
        return layers.Conv2D(32, (4, 1), padding="same", activation="relu")(x)

    inp = layers.Input((window, n_features, 1))
    x = conv_block(inp)                                     # pairs prices / volumes
    x = conv_block(x)                                       # mixes across levels
    x = layers.Conv2D(32, (10, 1), strides=(10, 1), padding="same", activation="relu")(x)

    b1 = layers.Conv2D(64, (1, 1), padding="same", activation="relu")(x)
    b1 = layers.Conv2D(64, (3, 1), padding="same", activation="relu")(b1)
    b2 = layers.Conv2D(64, (1, 1), padding="same", activation="relu")(x)
    b2 = layers.Conv2D(64, (5, 1), padding="same", activation="relu")(b2)
    b3 = layers.MaxPooling2D((1, 1), padding="same")(x)
    b3 = layers.Conv2D(64, (1, 1), padding="same", activation="relu")(b3)
    x = layers.Concatenate()([b1, b2, b3])
    x = layers.Reshape((-1, x.shape[-1]))(x)

    x = layers.LSTM(64, activation="tanh")(x)
    return Model(inp, layers.Dense(1)(x))


# ---- CNN-SVR ---------------------------------------------------------------------------

def conv1d_frozen_extractor(flat_dim: int, filters: int = 1):
    """v1 feature extractor: two linear Conv1D layers over the flattened window.

    Never trained - its weights are the random initialisation. Kept for reference
    because it explains the run-to-run variance seen in v1.
    """
    from tensorflow.keras import Model, layers
    inp = layers.Input((flat_dim, 1))
    x = layers.Conv1D(filters, 10, strides=10, activation="linear")(inp)
    x = layers.Conv1D(filters, 10, padding="same", activation="linear")(x)
    return Model(inp, layers.Flatten()(x))


def conv1d_trained_extractor(flat_dim: int, filters: int = 50):
    """v2 feature extractor: same conv stack with 50 filters plus a Dense(1) head, trained
    end-to-end with MSE before being used as a feature map."""
    from tensorflow.keras import Model, layers
    inp = layers.Input((flat_dim, 1))
    x = layers.Conv1D(filters, 10, strides=10, activation="linear")(inp)
    x = layers.Conv1D(filters, 10, padding="same", activation="linear")(x)
    out = layers.Dense(1, activation="linear")(layers.Flatten()(x))
    return Model(inp, out)


def svr_head(input_dim: int):
    """Linear SVR-style regressor trained by gradient descent on the direction-aware loss."""
    from tensorflow.keras import Model, layers
    inp = layers.Input((input_dim,))
    return Model(inp, layers.Dense(1, activation="linear")(inp))
