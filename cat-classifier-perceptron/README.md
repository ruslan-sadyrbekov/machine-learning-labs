# Binary image classifier

Train logistic regression in NumPy on flattened RGB images.

Supply train_catvnoncat.h5 and test_catvnoncat.h5 under datasets/. Each file needs the image and binary label arrays, named train_set_x and train_set_y for training and test_set_x and test_set_y for testing. The script saves weights and a training curve.

## Run

Use Python 3.13 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python run.py
~~~

My local run reached 70% on 50 test images with a 66% majority baseline. A difference of two images is small. This is a linear classifier.
