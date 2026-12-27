# Checking a cat and dog classifier

Find duplicate images across splits before testing a binary CNN.

The tests generate tiny JPEG files locally. I also checked a separate course archive and found five duplicate groups, including two shared between splits. The one-batch check validates preprocessing and the decision threshold.

## Run

Use Python 3.11 in a fresh environment. Run these commands from this folder.

~~~
python -m pip install -r requirements.txt
python -m unittest -v
~~~

For a compatible archive run “python run.py --check --archive path/to/images.zip”. Expected entries follow 10_cats_vs_dogs/cats_and_dogs/train/cats/cat.1.jpg with train or validation and cats or dogs. Include at least four unique images per class and split. Based on a lesson by S. Atalov (TSI AUCA). The course archive and model are omitted.
