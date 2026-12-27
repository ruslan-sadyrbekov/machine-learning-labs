"""One-hidden-layer neural network and optimization exercises in NumPy."""
from pathlib import Path
import json

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def initialize_parameters(n_x, n_h, n_y=1, initializer='xavier', seed=3):
    rng = np.random.default_rng(seed)
    layers_dims = [n_x, n_h, n_y]
    parameters = {}
    for l in range(1, len(layers_dims)):
        shape = (layers_dims[l], layers_dims[l - 1])
        if initializer == 'random':
            W = rng.standard_normal(shape) * 0.1
        elif initializer == 'xavier':
            a = np.sqrt(6 / (layers_dims[l - 1] + layers_dims[l]))
            W = rng.uniform(-a, a, size=shape)
        elif initializer == 'he':
            W = rng.standard_normal(shape) * np.sqrt(2 / layers_dims[l - 1])
        else:
            raise ValueError('Unknown initializer.')
        parameters['W' + str(l)] = W
        parameters['b' + str(l)] = np.zeros((layers_dims[l], 1))
    return parameters


def forward_propagation(X, parameters):
    W1, b1 = parameters['W1'], parameters['b1']
    W2, b2 = parameters['W2'], parameters['b2']
    Z1 = W1 @ X + b1
    A1 = np.tanh(Z1)
    Z2 = W2 @ A1 + b2
    A2 = sigmoid(Z2)
    cache = {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
    return A2, cache


def compute_cost(Z2, Y):
    # Binary cross-entropy directly from the logits, avoiding log(0).
    return float(np.mean(np.logaddexp(0, Z2) - Y * Z2))


def backward_propagation(parameters, cache, X, Y):
    m = X.shape[1]
    W2 = parameters['W2']
    A1, A2 = cache['A1'], cache['A2']
    dZ2 = A2 - Y
    dW2 = dZ2 @ A1.T / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m
    dZ1 = (W2.T @ dZ2) * (1 - A1 ** 2)
    dW1 = dZ1 @ X.T / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m
    return {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}


def update_parameters_with_gd(parameters, grads, learning_rate):
    for name in parameters:
        parameters[name] = parameters[name] - learning_rate * grads['d' + name]
    return parameters


def initialize_velocity(parameters):
    return {'d' + name: np.zeros_like(value) for name, value in parameters.items()}


def update_parameters_with_momentum(parameters, grads, v, beta=0.9, learning_rate=0.1):
    for name in parameters:
        key = 'd' + name
        v[key] = beta * v[key] + (1 - beta) * grads[key]
        parameters[name] = parameters[name] - learning_rate * v[key]
    return parameters, v


def initialize_adam(parameters):
    return initialize_velocity(parameters), initialize_velocity(parameters)


def update_parameters_with_adam(parameters, grads, v, m, t, learning_rate=0.001,
                                beta1=0.9, beta2=0.999, epsilon=1e-8):
    # As in the exercise, v is the first moment and m the second moment.
    for name in parameters:
        key = 'd' + name
        v[key] = beta1 * v[key] + (1 - beta1) * grads[key]
        m[key] = beta2 * m[key] + (1 - beta2) * grads[key] ** 2
        v_corrected = v[key] / (1 - beta1 ** t)
        m_corrected = m[key] / (1 - beta2 ** t)
        parameters[name] = parameters[name] - learning_rate * v_corrected / (np.sqrt(m_corrected) + epsilon)
    return parameters, v, m


def nn_model(X, Y, n_h=4, num_iterations=3000, learning_rate=0.1, optimizer='gd', initializer='xavier', seed=3):
    if X.ndim != 2 or Y.shape != (1, X.shape[1]) or X.shape[1] == 0:
        raise ValueError('Expected X (features, examples) and Y (1, examples).')
    if not np.isfinite(X).all() or not np.isin(Y, [0, 1]).all():
        raise ValueError('Expected finite features and binary labels.')
    if n_h < 1 or num_iterations < 1 or learning_rate <= 0 or optimizer not in ('gd', 'momentum', 'adam'):
        raise ValueError('Invalid training configuration.')
    parameters = initialize_parameters(X.shape[0], n_h, initializer=initializer, seed=seed)
    if optimizer == 'momentum':
        v = initialize_velocity(parameters)
    elif optimizer == 'adam':
        v, m = initialize_adam(parameters)
    costs = []
    interval = max(1, num_iterations // 100)
    for i in range(num_iterations):
        A2, cache = forward_propagation(X, parameters)
        if i % interval == 0:
            costs.append([i, compute_cost(cache['Z2'], Y)])
        grads = backward_propagation(parameters, cache, X, Y)
        if optimizer == 'gd':
            parameters = update_parameters_with_gd(parameters, grads, learning_rate)
        elif optimizer == 'momentum':
            parameters, v = update_parameters_with_momentum(parameters, grads, v, learning_rate=learning_rate)
        else:
            parameters, v, m = update_parameters_with_adam(parameters, grads, v, m, i + 1, learning_rate=learning_rate)
    _, cache = forward_propagation(X, parameters)
    costs.append([num_iterations, compute_cost(cache['Z2'], Y)])
    if not np.isfinite([value for _, value in costs]).all():
        raise ValueError('Training produced a non-finite loss.')
    return parameters, costs


def predict(parameters, X):
    A2, _ = forward_propagation(X, parameters)
    return (A2 > 0.5).astype(int)


def load_planar_dataset():
    # Same 400-point synthetic flower example as the archived course notebook.
    rng = np.random.RandomState(1)
    m, N, D, a = 400, 200, 2, 4
    X = np.zeros((m, D))
    Y = np.zeros((m, 1), dtype=int)
    for j in range(2):
        ix = range(N * j, N * (j + 1))
        t = np.linspace(j * 3.12, (j + 1) * 3.12, N) + rng.randn(N) * 0.2
        r = a * np.sin(4 * t) + rng.randn(N) * 0.2
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        Y[ix] = j
    return X.T, Y.T


def split_planar(X, Y):
    rng = np.random.default_rng(42)
    test = []
    for label in (0, 1):
        indices = np.flatnonzero(Y.ravel() == label)
        test.extend(rng.permutation(indices)[:len(indices) // 5])
    test = np.array(sorted(test))
    train = np.setdiff1d(np.arange(X.shape[1]), test)
    return X[:, train], Y[:, train], X[:, test], Y[:, test]


def load_cat_dataset(base=BASE):
    data = []
    for split in ['train', 'test']:
        with h5py.File(base / 'data' / f'{split}_catvnoncat.h5', 'r') as source:
            X = source[f'{split}_set_x'][:]
            Y = source[f'{split}_set_y'][:].reshape(1, -1)
        if X.shape != (Y.shape[1], 64, 64, 3) or not np.isin(Y, [0, 1]).all():
            raise ValueError('Expected 64x64 RGB images and binary labels.')
        X = X.reshape(len(X), -1).T.astype(np.float64) / 255.0
        data.extend([X, Y])
    return tuple(data)


def score_model(parameters, costs, X_train, Y_train, X_test, Y_test):
    majority = int(Y_train.mean() > 0.5)
    return {'train_accuracy': float((predict(parameters, X_train) == Y_train).mean()),
            'test_accuracy': float((predict(parameters, X_test) == Y_test).mean()),
            'training_majority_class': majority,
            'majority_test_accuracy': float((Y_test == majority).mean()),
            'initial_training_loss': costs[0][1], 'final_training_loss': costs[-1][1]}


def main():
    X, Y = load_planar_dataset()
    X_train, Y_train, X_test, Y_test = split_planar(X, Y)
    out = BASE / 'outputs'
    out.mkdir(exist_ok=True)
    planar_report = {'train': X_train.shape[1], 'test': X_test.shape[1], 'hidden_units': 4, 'iterations': 3000,
                     'initializer': 'xavier', 'models': {}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for optimizer, learning_rate in [('gd', 0.1), ('momentum', 0.1), ('adam', 0.01)]:
        parameters, costs = nn_model(X_train, Y_train, n_h=4, num_iterations=3000,
                                     learning_rate=learning_rate, optimizer=optimizer)
        scores = score_model(parameters, costs, X_train, Y_train, X_test, Y_test)
        scores['learning_rate'] = learning_rate
        planar_report['models'][optimizer] = scores
        axes[0].plot(*np.array(costs).T, label=optimizer)
        if optimizer == 'adam':
            np.savez_compressed(out / 'planar_adam_weights.npz', **parameters)
            adam_parameters = parameters
    axes[0].set(title='Planar dataset', xlabel='Iteration', ylabel='Training binary cross-entropy')
    axes[0].legend()

    train_x, train_y, test_x, test_y = load_cat_dataset()
    parameters, cat_costs = nn_model(train_x, train_y, n_h=4, num_iterations=300,
                                     learning_rate=0.001, optimizer='adam')
    cat_report = score_model(parameters, cat_costs, train_x, train_y, test_x, test_y)
    cat_report.update({'train': train_x.shape[1], 'test': test_x.shape[1], 'hidden_units': 4,
                       'iterations': 300, 'learning_rate': 0.001, 'optimizer': 'adam', 'initializer': 'xavier'})
    np.savez_compressed(out / 'cat_hidden_weights.npz', **parameters)
    axes[1].plot(*np.array(cat_costs).T, color='#397f99')
    axes[1].set(title='Cat/non-cat dataset (Adam)', xlabel='Iteration', ylabel='Training binary cross-entropy')
    fig.tight_layout()
    fig.savefig(out / 'learning_curves.png', dpi=140)
    plt.close(fig)

    # Display the fixed Adam run on the independent synthetic holdout.
    xx, yy = np.meshgrid(np.linspace(-4.5, 4.5, 180), np.linspace(-4.5, 4.5, 180))
    grid = predict(adam_parameters, np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, grid, levels=[-0.5, 0.5, 1.5], cmap='coolwarm', alpha=0.25)
    ax.scatter(X_test[0], X_test[1], c=Y_test.ravel(), cmap='coolwarm', edgecolors='black', s=25)
    ax.set(title='One hidden layer: planar holdout (Adam)', xlabel='x1', ylabel='x2')
    fig.tight_layout()
    fig.savefig(out / 'planar_decision_boundary.png', dpi=140)
    plt.close(fig)

    report = {'planar_synthetic': planar_report, 'cat_noncat': cat_report}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
