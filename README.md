# Machine learning labs

I compare models against simple baselines and keep the evaluation data separate from training. The examples below include negative results, scripts for reproducing the experiments and small exercises in Python.

## Two examples

[Hand sign recognition](hand-sign-cnn-0-to-5/) checks for the same photo in different splits. The CNN got 100 of 119 test images right. I can inspect the mistakes by class in the [interactive demo](https://ruslan-sadyrbekov.github.io/#signs).

[Apartment prices](house-price-prediction-kg/) compares the forest with a simple rule based on price per square metre. The 123 test listings all come from addresses outside the training set.

## Projects

| Project | What to try |
| --- | --- |
| [Hand sign recognition](hand-sign-cnn-0-to-5/) | Remove repeated images across splits and inspect errors for each of six signs. |
| [Apartment price regression](house-price-prediction-kg/) | Compare a random forest with the median on unseen addresses. Try the Flask demo with fictional listings. |
| [Titanic survival prediction](titanic-ml-survival-prediction/) | Compare three classifiers with a majority baseline on a held-out set. |
| [Binary classification and a baseline](heart-disease-prediction/) | Check how logistic regression performs against a constant baseline. |
| [Flask model playground](ml-flask-lab/) | Compare a flower classifier and an apartment regression in one Flask interface. |
| [Decision tree from scratch](decision-tree-exercise/) | Build a binary tree using entropy and information gain. |
| [Neural networks in NumPy](neural-network-exercises/) | Check backpropagation and compare gradient descent, momentum and Adam. |
| [Binary image classifier](cat-classifier-perceptron/) | Train logistic regression in NumPy on flattened RGB images. |
| [Checking a cat and dog classifier](cats-vs-dogs-cnn/) | Find duplicate images across splits before testing a binary CNN. |

## Getting started

Open a project folder for its inputs, run commands and checks. Start with the decision tree, Flask playground or apartment demo. These run without a separate dataset download. The other exercises describe the required inputs. I keep external datasets and trained models out of this repository. Use a separate virtual environment for each project because the TensorFlow and scikit-learn examples use different versions.
