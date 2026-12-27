import json
import unittest
import pandas as pd
from run import (BASE, TARGET, ATTRIBUTES, load_examples, plurality_val, entropy,
                 importance, dt_learning, predict, evaluate)


class DecisionTreeChecks(unittest.TestCase):
    def test_entropy_and_plurality(self):
        self.assertEqual(entropy(0, 0), 0)
        self.assertEqual(entropy(5, 0), 0)
        self.assertAlmostEqual(entropy(1, 1), 1)
        self.assertEqual(plurality_val(pd.DataFrame({TARGET: ['no', 'yes']})), 'no')
        self.assertEqual(plurality_val(pd.DataFrame({TARGET: ['yes', 'no', 'yes']})), 'yes')

    def test_original_tree(self):
        df = load_examples()
        gains = {attr: importance(attr, df) for attr in ATTRIBUTES}
        self.assertEqual(max(gains, key=gains.get), 'completed_coursework')
        tree = dt_learning(df, ATTRIBUTES, df)
        self.assertEqual(next(iter(tree)), 'completed_coursework')
        self.assertEqual([predict(tree, row) for _, row in df.iterrows()], df[TARGET].tolist())
        with self.assertRaises(ValueError):
            predict(tree, {'completed_coursework': 'maybe'})

    def test_empty_branch_and_zero_gain(self):
        df = pd.DataFrame({'x': ['yes', 'yes'], TARGET: ['yes', 'no']})
        tree = dt_learning(df, ['x'], df)
        self.assertEqual(predict(tree, {'x': 'no'}), 'yes')
        xor = pd.DataFrame({'x': ['yes', 'yes', 'no', 'no'], 'y': ['yes', 'no', 'yes', 'no'],
                            TARGET: ['no', 'yes', 'yes', 'no']})
        self.assertAlmostEqual(importance('x', xor), 0)
        tree = dt_learning(xor, ['x', 'y'], xor)
        self.assertEqual([predict(tree, row) for _, row in xor.iterrows()], xor[TARGET].tolist())

    def test_leave_one_out_results(self):
        df = load_examples()
        _, predictions, report = evaluate(df)
        self.assertEqual(report['custom_training_rows'], 14)
        self.assertEqual(report['training_correct'], 14)
        self.assertEqual(report['fixed_no_baseline_correct'], int((df[TARGET] == 'no').sum()))
        for i, row in df.iterrows():
            train = df.drop(index=i)
            self.assertEqual(predictions.loc[i, 'leave_one_out_prediction'],
                             predict(dt_learning(train, ATTRIBUTES, train), row))
        saved = json.loads((BASE / 'outputs' / 'metrics.json').read_text('utf-8'))
        self.assertEqual(saved, report)
        self.assertFalse(report['independent_test_available'])


if __name__ == '__main__':
    unittest.main()
