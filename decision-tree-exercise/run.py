"""Binary decision tree learning from a small synthetic example."""
from pathlib import Path
import json
import math

import pandas as pd

BASE = Path(__file__).resolve().parent
TARGET = 'pass_exam'
ATTRIBUTES = ['attended_lectures', 'completed_coursework', 'studied_before_exam',
              'understands_trees', 'slept_well']
VALUES = ('yes', 'no')


def load_examples(base=BASE):
    df = pd.read_csv(base / 'data' / 'decision_tree_training_data.csv')
    if list(df.columns) != ATTRIBUTES + [TARGET] or df.empty:
        raise ValueError('Expected the binary decision tree training table.')
    if not df.isin(VALUES).all().all():
        raise ValueError('Every attribute and target must be yes or no.')
    return df


def plurality_val(parent_examples):
    target = parent_examples[TARGET]
    if target.empty:
        raise ValueError('Plurality needs at least one example.')
    yes_count = len(target[target == 'yes'])
    no_count = len(target[target == 'no'])
    if yes_count > no_count:
        return 'yes'
    elif no_count > yes_count:
        return 'no'
    return target.iloc[0]  # The original tie-breaking rule.


def entropy(first_count, second_count):
    total = first_count + second_count
    if total == 0:
        return 0
    first_probability = first_count / total
    second_probability = second_count / total
    result = 0
    if first_probability > 0:
        result -= first_probability * math.log2(first_probability)
    if second_probability > 0:
        result -= second_probability * math.log2(second_probability)
    return result


def importance(attr, examples):
    target = examples[TARGET]
    entropy_before = entropy(len(target[target == 'yes']), len(target[target == 'no']))
    entropy_after = 0
    for value in VALUES:
        group = examples[examples[attr] == value]
        if len(group) == 0:
            continue
        group_target = group[TARGET]
        group_entropy = entropy(len(group_target[group_target == 'yes']), len(group_target[group_target == 'no']))
        entropy_after += (len(group) / len(examples)) * group_entropy
    return entropy_before - entropy_after


def argmax(attributes, examples):
    best_attr = None
    best_score = -1
    for attr in attributes:
        score = importance(attr, examples)
        if score > best_score:
            best_attr = attr
            best_score = score
    return best_attr


def dt_learning(examples, attributes, parent_examples):
    if len(examples) == 0:
        return plurality_val(parent_examples)
    target = examples[TARGET]
    if len(target.unique()) == 1:
        return target.iloc[0]
    if len(attributes) == 0:
        return plurality_val(examples)

    A = argmax(attributes, examples)
    tree = {A: {}}
    new_attributes = attributes.copy()
    new_attributes.remove(A)
    for value in VALUES:
        exs = examples[examples[A] == value]
        tree[A][value] = dt_learning(exs, new_attributes, examples)
    return tree


def predict(tree, example):
    while isinstance(tree, dict):
        attribute = next(iter(tree))
        value = example.get(attribute)
        if value not in VALUES:
            raise ValueError(f'Expected yes or no for {attribute}.')
        tree = tree[attribute][value]
    return tree


def tree_text(tree, indent=''):
    if not isinstance(tree, dict):
        return indent + 'predict: ' + tree
    attribute = next(iter(tree))
    lines = [indent + attribute]
    for value, child in tree[attribute].items():
        lines.append(indent + '  ' + value + ':')
        lines.append(tree_text(child, indent + '    '))
    return '\n'.join(lines)


def tree_dot(tree):
    # The original notebook used Graphviz. Export the graph definition directly.
    lines = ['digraph DecisionTree {', '  rankdir=TB;', '  node [fontname="Arial"];']
    node_count = 0

    def add_node(subtree):
        nonlocal node_count
        node_id = f'n{node_count}'
        node_count += 1
        if isinstance(subtree, dict):
            attribute = next(iter(subtree))
            lines.append(f'  {node_id} [label="{attribute}", shape=box, style="filled,rounded", fillcolor="#DCEBFA"];')
            for value, child in subtree[attribute].items():
                child_id = add_node(child)
                lines.append(f'  {node_id} -> {child_id} [label="{value}"];')
        else:
            color = '#CFECCF' if subtree == 'yes' else '#F6CACA'
            lines.append(f'  {node_id} [label="{subtree}", shape=ellipse, style=filled, fillcolor="{color}"];')
        return node_id

    add_node(tree)
    lines.append('}')
    return '\n'.join(lines)


def evaluate(df):
    tree = dt_learning(df, ATTRIBUTES, df)
    predictions = df[[TARGET]].copy()
    predictions['training_prediction'] = [predict(tree, row) for _, row in df.iterrows()]
    held_out = []
    for i, row in df.iterrows():
        train = df.drop(index=i)
        fold_tree = dt_learning(train, ATTRIBUTES, train)
        held_out.append(predict(fold_tree, row))
    predictions['leave_one_out_prediction'] = held_out
    # Fixed reference classifier: always predict no, without looking at the held-out label.
    predictions['fixed_no_baseline'] = 'no'
    train_correct = int((predictions[TARGET] == predictions['training_prediction']).sum())
    loo_correct = int((predictions[TARGET] == predictions['leave_one_out_prediction']).sum())
    baseline_correct = int((predictions[TARGET] == predictions['fixed_no_baseline']).sum())
    example = {'attended_lectures': 'no', 'completed_coursework': 'yes',
               'studied_before_exam': 'yes', 'understands_trees': 'yes', 'slept_well': 'no'}
    report = {
        'custom_training_rows': len(df),
        'root': next(iter(tree)) if isinstance(tree, dict) else None,
        'information_gain': {attr: importance(attr, df) for attr in ATTRIBUTES},
        'training_correct': train_correct, 'training_accuracy': train_correct / len(df),
        'leave_one_out_correct': loo_correct, 'leave_one_out_accuracy': loo_correct / len(df),
        'fixed_no_baseline_correct': baseline_correct, 'fixed_no_baseline_accuracy': baseline_correct / len(df),
        'independent_test_available': False,
        'fictional_example': example, 'example_prediction': predict(tree, example)
    }
    return tree, predictions, report


def main():
    df = load_examples()
    tree, predictions, report = evaluate(df)
    out = BASE / 'outputs'
    out.mkdir(exist_ok=True)
    (out / 'tree.json').write_text(json.dumps(tree, indent=2), encoding='utf-8')
    (out / 'tree.txt').write_text(tree_text(tree) + '\n', encoding='utf-8')
    (out / 'tree.dot').write_text(tree_dot(tree) + '\n', encoding='utf-8')
    predictions.to_csv(out / 'predictions.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(tree_text(tree))
    print(f"Training: {report['training_correct']}/{len(df)}; leave-one-out: {report['leave_one_out_correct']}/{len(df)}")
    print(f"Fixed baseline: {report['fixed_no_baseline_correct']}/{len(df)}")


if __name__ == '__main__':
    main()
