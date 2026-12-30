# Recognising hand signs from 0 to 5

I used a small TensorFlow/Keras convolutional network to recognise six hand signs in 64 × 64 RGB images. My first check was whether a photo in the test set had already appeared during training.

## Where the duplicates went

I found 10 distinct test images in the training split and 2 more in validation. I compared the actual RGB values, so this check only catches exact copies. I kept one copy per image, giving priority to test, then validation, then training. If two identical images have different labels, the script stops.

| Split | Before | After | Removed |
| --- | ---: | ---: | ---: |
| Training | 864 | 813 | 51 |
| Validation | 216 | 212 | 4 |
| Test | 120 | 119 | 1 |
| Total | 1,200 | 1,144 | 56 |

I split off validation from the original training file by class before removing repeats. I selected the weights with the lowest validation loss, at epoch 34 of 35 in this run.

## What the model confused

![Counts by class after removing duplicate images](confusion.svg)

The CNN classified **100 of 119 images correctly (84.0%)**. Always predicting the most frequent training class would get 20 right (16.8%). Each row below shows one actual sign. The columns show the network's predictions.

| Actual / predicted | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 17 | 0 | 0 | 2 | 0 | 0 |
| 1 | 0 | 19 | 1 | 0 | 0 | 0 |
| 2 | 2 | 3 | 14 | 0 | 1 | 0 |
| 3 | 0 | 0 | 0 | 17 | 0 | 3 |
| 4 | 1 | 0 | 0 | 2 | 15 | 2 |
| 5 | 0 | 0 | 0 | 0 | 2 | 18 |

The model recognised 19 of 20 examples of sign 1, but only 14 of 20 for sign 2. Three of the missed twos were read as ones. I would start by reviewing those errors. Each class has only 19 or 20 test images, and this split does not establish how the model works on new people.

## Run locally

Use Python 3.11 in a fresh environment. The unit tests use tiny arrays and need no external images.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
~~~

For training, supply the two course files locally in a folder named `datasets`. I have left the images and model weights out of the repository.

| File | Keys | Images |
| --- | --- | ---: |
| train_signs.h5 | train_set_x, train_set_y | 1,080 |
| test_signs.h5 | test_set_x, test_set_y | 120 |

Use uint8 RGB inputs and integer labels from 0 to 5. The first command checks the splits and runs one batch. The second trains the network and saves `outputs/metrics.json`.

~~~sh
python run.py --check
python run.py
~~~

The [reference metrics](reference_metrics.json) come from one CPU run with seed 42 and TensorFlow 2.15.1.
