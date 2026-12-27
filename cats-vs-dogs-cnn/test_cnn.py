import io
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from run import (DATA_PREFIX, binary_labels, convolutional_model, index_images,
                 inspect_archive, process, read_batch, sample_records)


def jpg(color):
    data = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(data, format="JPEG")
    return data.getvalue()


def demo_archive():
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for split, label, prefix, number, color in [
            ("train", "cats", "cat", 0, (255, 0, 0)),
            ("train", "cats", "cat", 1, (0, 0, 255)),
            ("validation", "cats", "cat", 2, (255, 0, 0)),
            ("validation", "cats", "cat", 3, (0, 255, 0)),
            ("train", "dogs", "dog", 0, (255, 255, 0)),
            ("train", "dogs", "dog", 1, (0, 255, 255)),
            ("validation", "dogs", "dog", 2, (255, 0, 255)),
            ("validation", "dogs", "dog", 3, (90, 90, 90)),
        ]:
            archive.writestr(f"{DATA_PREFIX}{split}/{label}/{prefix}.{number}.jpg", jpg(color))
        archive.writestr("10_cats_vs_dogs/test_cat_dog/myimg0.jpg", jpg((10, 20, 30)))
    data.seek(0)
    return data


class CNNChecks(unittest.TestCase):
    def test_exact_duplicate_exclusion_and_counts(self):
        with ZipFile(demo_archive()) as archive:
            records, summary = inspect_archive(archive)
            self.assertEqual(summary["indexed_images"], 8)
            self.assertEqual(summary["exact_duplicate_groups"], 1)
            self.assertEqual(summary["cross_split_exact_duplicate_groups"], 1)
            self.assertEqual(summary["excluded_images"], 2)
            self.assertEqual(summary["custom_images_not_used"], 1)
            self.assertEqual(summary["usable_counts"], {
                "train": {"cats": 1, "dogs": 2},
                "validation": {"cats": 1, "dogs": 2},
            })
            train = sample_records(records, "train", 1, 42)
            val = sample_records(records, "validation", 1, 43)
            self.assertEqual({r.label for r in train}, {0, 1})
            self.assertEqual({r.label for r in val}, {0, 1})
            self.assertEqual(train, sample_records(records, "train", 1, 42))

    def test_bad_image_path(self):
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(DATA_PREFIX + "train/cats/dog.0.jpg", jpg((0, 0, 0)))
        data.seek(0)
        with ZipFile(data) as archive:
            with self.assertRaises(ValueError):
                index_images(archive)

    def test_normalization_and_binary_batch(self):
        image = Image.new("L", (18, 12), 255)
        x = process(image)
        self.assertEqual(x.shape, (180, 180, 3))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(np.all(x == 1))
        with ZipFile(demo_archive()) as archive:
            records, _ = inspect_archive(archive)
            x, y = read_batch(archive, sample_records(records, "train", 1, 42))
            self.assertEqual(x.shape, (2, 180, 180, 3))
            self.assertEqual(y.shape, (2, 1))
            self.assertEqual(set(y.ravel()), {0, 1})
            self.assertGreaterEqual(x.min(), 0)
            self.assertLessEqual(x.max(), 1)

    def test_sigmoid_threshold(self):
        np.testing.assert_array_equal(binary_labels([[0.0], [0.499], [0.5], [0.99]]), [0, 0, 1, 1])
        for bad in ([[0.2, 0.8]], [[float("nan")]], [[1.1]]):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    binary_labels(bad)

    def test_original_model_structure(self):
        model = convolutional_model((180, 180, 3))
        self.assertEqual(model.count_params(), 14414657)
        x = np.zeros((1, 180, 180, 3), dtype=np.float32)
        probabilities = model(x, training=False).numpy()
        self.assertEqual(probabilities.shape, (1, 1))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertIn(binary_labels(probabilities)[0], (0, 1))


if __name__ == "__main__":
    unittest.main()
