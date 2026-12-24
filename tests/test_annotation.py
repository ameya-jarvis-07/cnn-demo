import unittest

import numpy as np

from detection.inference import annotate_frame


class AnnotationTests(unittest.TestCase):
    def test_face_overlay_renders_identity_age_and_expression(self):
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        results = [{
            "face": np.array([10, 20, 40, 40, 0.99], dtype=np.float32),
            "identity": "Ada",
            "similarity": 0.91,
            "age": 32.0,
            "expression": "Happy",
            "expression_confidence": 0.87,
        }]

        annotated = annotate_frame(image, results)

        self.assertEqual(annotated.shape, image.shape)
        self.assertFalse(np.array_equal(annotated, image))


if __name__ == "__main__":
    unittest.main()
