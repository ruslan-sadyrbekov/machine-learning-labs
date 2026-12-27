import json
import unittest
import numpy as np
from run import (BASE, initialize_parameters, forward_propagation, compute_cost, backward_propagation,
                 initialize_velocity, initialize_adam, update_parameters_with_gd,
                 update_parameters_with_momentum, update_parameters_with_adam, nn_model, predict,
                 load_planar_dataset, split_planar, load_cat_dataset)


class NeuralNetworkChecks(unittest.TestCase):
    def test_initializers_and_shapes(self):
        for initializer in ['random', 'xavier', 'he']:
            params = initialize_parameters(2, 4, initializer=initializer)
            repeat = initialize_parameters(2, 4, initializer=initializer)
            self.assertEqual(params['W1'].shape, (4, 2))
            self.assertEqual(params['b1'].shape, (4, 1))
            self.assertEqual(params['W2'].shape, (1, 4))
            self.assertEqual(params['b2'].shape, (1, 1))
            self.assertTrue(all(np.array_equal(params[key], repeat[key]) for key in params))
            self.assertTrue(np.all(params['b1'] == 0))
        xavier = initialize_parameters(2, 4, initializer='xavier')
        self.assertTrue(np.max(np.abs(xavier['W1'])) <= np.sqrt(6 / 6))

    def test_gradients_by_finite_differences(self):
        X = np.array([[0.2, -0.5, 0.7], [0.8, 0.3, -0.2]])
        Y = np.array([[1, 0, 1]])
        parameters = initialize_parameters(2, 3)
        _, cache = forward_propagation(X, parameters)
        grads = backward_propagation(parameters, cache, X, Y)
        epsilon = 1e-6
        for name, value in parameters.items():
            self.assertEqual(grads['d' + name].shape, value.shape)
            for index in np.ndindex(value.shape):
                original = value[index]
                value[index] = original + epsilon
                plus = compute_cost(forward_propagation(X, parameters)[1]['Z2'], Y)
                value[index] = original - epsilon
                minus = compute_cost(forward_propagation(X, parameters)[1]['Z2'], Y)
                value[index] = original
                self.assertAlmostEqual(grads['d' + name][index], (plus - minus) / (2 * epsilon), delta=1e-6)
        self.assertTrue(np.isfinite(compute_cost(np.array([[1000, -1000]]), np.array([[0, 1]]))))

    def test_optimizer_updates(self):
        make_params = lambda: {'W1': np.array([[1.0]]), 'b1': np.array([[0.0]])}
        grads = {'dW1': np.array([[2.0]]), 'db1': np.array([[-1.0]])}
        p = update_parameters_with_gd(make_params(), grads, 0.1)
        self.assertAlmostEqual(p['W1'].item(), 0.8)
        self.assertAlmostEqual(p['b1'].item(), 0.1)
        p = make_params()
        p, v = update_parameters_with_momentum(p, grads, initialize_velocity(p), learning_rate=0.1)
        self.assertAlmostEqual(v['dW1'].item(), 0.2)
        self.assertAlmostEqual(p['W1'].item(), 0.98)
        self.assertAlmostEqual(p['b1'].item(), 0.01)
        p = make_params()
        v, m = initialize_adam(p)
        p, v, m = update_parameters_with_adam(p, grads, v, m, t=1, learning_rate=0.1)
        self.assertAlmostEqual(p['W1'].item(), 0.9)
        self.assertAlmostEqual(p['b1'].item(), 0.1)
        self.assertAlmostEqual(m['dW1'].item(), 0.004)

    def test_nonlinear_example_and_split(self):
        X = np.array([[0., 0., 1., 1.], [0., 1., 0., 1.]])
        Y = np.array([[0, 1, 1, 0]])
        p, costs = nn_model(X, Y, n_h=4, num_iterations=1000, learning_rate=0.02, optimizer='adam')
        self.assertLess(costs[-1][1], costs[0][1])
        self.assertTrue(np.array_equal(predict(p, X), Y))
        X, Y = load_planar_dataset()
        X_train, Y_train, X_test, Y_test = split_planar(X, Y)
        self.assertEqual((X_train.shape, X_test.shape), ((2, 320), (2, 80)))
        self.assertEqual((Y_train.sum(), Y_test.sum()), (160, 40))
        self.assertFalse(set(map(tuple, X_train.T)) & set(map(tuple, X_test.T)))

    def test_saved_experiments(self):
        report = json.loads((BASE / 'outputs' / 'metrics.json').read_text('utf-8'))
        X, Y = load_planar_dataset()
        X_train, Y_train, X_test, Y_test = split_planar(X, Y)
        for values in report['planar_synthetic']['models'].values():
            self.assertLess(values['final_training_loss'], values['initial_training_loss'])
        with np.load(BASE / 'outputs' / 'planar_adam_weights.npz', allow_pickle=False) as file:
            p = dict(file)
        self.assertAlmostEqual((predict(p, X_test) == Y_test).mean(),
                               report['planar_synthetic']['models']['adam']['test_accuracy'])
        train_x, train_y, test_x, test_y = load_cat_dataset()
        self.assertEqual((train_x.shape, test_x.shape), ((12288, 209), (12288, 50)))
        self.assertTrue(0 <= train_x.min() <= train_x.max() <= 1)
        with np.load(BASE / 'outputs' / 'cat_hidden_weights.npz', allow_pickle=False) as file:
            p = dict(file)
        values = report['cat_noncat']
        self.assertLess(values['final_training_loss'], values['initial_training_loss'])
        self.assertAlmostEqual((predict(p, test_x) == test_y).mean(), values['test_accuracy'])
        self.assertAlmostEqual((test_y == int(train_y.mean() > 0.5)).mean(), values['majority_test_accuracy'])


if __name__ == '__main__':
    unittest.main()
