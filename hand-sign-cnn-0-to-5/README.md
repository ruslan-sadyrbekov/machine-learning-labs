# Hand sign recognition

Check a small six-class convolutional model and a stratified validation split.

Put train_signs.h5 and test_signs.h5 in datasets/. Use 1,080 training and 120 test images of size 64 × 64 × 3, labelled 0 to 5. HDF5 keys are train_set_x and train_set_y with matching test keys.

## Run

Use Python 3.11 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python run.py --check
~~~

The check uses 864 training and 216 validation images and runs a single batch plus inference. Run “python run.py” for full training. The batch check makes no claim about final accuracy.
