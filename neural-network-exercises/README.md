# Neural networks in NumPy

Check backpropagation and compare gradient descent, momentum and Adam.

For the image exercise supply train_catvnoncat.h5 and test_catvnoncat.h5 in data/. The expected split contains 209 and 50 RGB images of size 64 × 64 with binary labels. Each HDF5 file contains train_set_x and train_set_y or the corresponding test keys.

## Run

Use Python 3.11 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
~~~

The synthetic planar exercise and gradient checks use NumPy. These exercises build on class material by S. Atalov (TSI AUCA). The teaching notebooks and image files are omitted.
