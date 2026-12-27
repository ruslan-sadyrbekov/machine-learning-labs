"""Train the six-class RGB gesture CNN with a train-only validation set."""
from pathlib import Path
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import argparse
import json
import h5py
import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent


def read(split):
    with h5py.File(HERE / 'datasets' / f'{split}_signs.h5', 'r') as source:
        x = source[f'{split}_set_x'][:]
        y = source[f'{split}_set_y'][:].reshape(-1)
    if x.shape != (len(y),64,64,3) or set(y) != set(range(6)):
        raise ValueError('Expected 64×64 RGB images and labels 0…5')
    return x.astype('float32') / 255, y


def split_labels(y):
    rng = np.random.default_rng(42)
    valid = []
    for label in range(6):
        group = np.flatnonzero(y == label)
        valid.extend(rng.permutation(group)[:len(group)//5])
    return np.setdiff1d(np.arange(len(y)),valid), np.array(valid)


def build_model():
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input(shape=(64,64,3)),
        L.Conv2D(8,4,padding='same',activation='relu'), L.MaxPooling2D(4),
        L.Conv2D(16,2,padding='same',activation='relu'), L.MaxPooling2D(2),
        L.Flatten(), L.Dense(6,activation='softmax')
    ])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return model


def check():
    x, y = read('train')
    xt, yt = read('test')
    train, val = split_labels(y)
    assert len(train) == 864 and len(val) == 216 and len(yt) == 120
    assert not np.intersect1d(train, val).size
    assert np.array_equal(np.sort(np.concatenate([train, val])), np.arange(len(y)))
    for indices in (train, val):
        assert set(y[indices]) == set(range(6))
    assert 0 <= x.min() <= x.max() <= 1 and 0 <= xt.min() <= xt.max() <= 1
    model = build_model()
    batch = train[:8]
    loss, accuracy = model.train_on_batch(x[batch], y[batch])
    pred = model(xt[:8], training=False).numpy()
    assert np.isfinite(loss) and np.isfinite(accuracy)
    assert pred.shape == (8, 6) and np.isfinite(pred).all()
    assert np.allclose(pred.sum(axis=1), 1)
    print(f'CNN check passed: {len(train)} train, {len(val)} validation, {len(yt)} test; one training batch and inference.')
    print(f'TensorFlow {tf.__version__}, NumPy {np.__version__}, h5py {h5py.__version__}')


def main():
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    x, y = read('train')
    train, val = split_labels(y)
    assert not np.intersect1d(train,val).size and len(train)+len(val)==len(y)
    model = build_model()
    stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)
    hist = model.fit(x[train],y[train],validation_data=(x[val],y[val]),epochs=35,
                     batch_size=32,callbacks=[stop],verbose=0).history
    # Explicitly restore best weights even if the epoch limit is reached.
    if stop.best_weights is not None:
        model.set_weights(stop.best_weights)
    xt,yt = read('test')
    pred = np.argmax(model(xt,training=False).numpy(),axis=1)
    cm = np.zeros((6,6),int)
    np.add.at(cm,(yt,pred),1)
    report = dict(train=len(train),validation=len(val),test=len(yt),seed=42,
                  best_epoch=int(np.argmin(hist['val_loss']))+1,epochs=len(hist['loss']),
                  validation_loss=float(min(hist['val_loss'])),test_accuracy=float((pred==yt).mean()),
                  majority_accuracy=float((yt==np.bincount(y[train]).argmax()).mean()),
                  matrix_true_by_predicted=cm.tolist(),tensorflow=tf.__version__)
    out = HERE/'outputs'
    out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check data, split and one training batch without changing metrics.')
    args = parser.parse_args()
    if args.check:
        check()
    else:
        main()
