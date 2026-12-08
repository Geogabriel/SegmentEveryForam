''' predict_image gives the same result for every tile batch size. '''
import unittest

import keras
import numpy as np

import segmenteveryforam as sef


def small_model():
    ''' A tiny fully convolutional model with three output classes. '''
    keras.utils.set_random_seed(0)
    inputs = keras.Input((None, None, 3))
    x = keras.layers.Conv2D(4, 3, padding='same', activation='relu')(inputs)
    outputs = keras.layers.Conv2D(3, 1)(x)
    return keras.Model(inputs, outputs)


class TestPredictImageBatching(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = small_model()
        cls.image = np.random.default_rng(0).integers(0, 255, (150, 210, 3)).astype(float)

    def test_batch_sizes_agree(self):
        reference = sef.predict_image(self.image, self.model, I=64, batch_size=1)
        self.assertEqual(reference.shape, (150, 210, 3))
        for batch_size in (2, 7, 16, 1000):
            result = sef.predict_image(self.image, self.model, I=64, batch_size=batch_size)
            np.testing.assert_allclose(result, reference, atol=1e-5)

    def test_grayscale_image(self):
        result = sef.predict_image(self.image[..., 0], self.model, I=64)
        self.assertEqual(result.shape, (150, 210, 3))

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            sef.predict_image(self.image, self.model, I=64, batch_size=0)


if __name__ == '__main__':
    unittest.main()
