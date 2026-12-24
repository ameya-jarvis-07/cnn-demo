import tempfile
import unittest
from pathlib import Path

import numpy as np

from database.db_manager import Database
from models.face_recognition import FaceRecognitionModel


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp.name) / "test.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_registration_reuses_identity_and_delete_cascades_embeddings(self):
        embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.database.register_embedding("  Ada   Lovelace ", embedding)
        self.database.register_embedding("ada lovelace", embedding)

        identities = self.database.identities()
        self.assertEqual(len(identities), 1)
        self.assertEqual(identities[0]["samples"], 2)
        self.assertEqual(len(self.database.list_embeddings()), 1)

        self.database.delete_identity(identities[0]["id"])
        self.assertEqual(self.database.identities(), [])
        self.assertEqual(self.database.list_embeddings(), [])

    def test_history_stores_event_metadata_only(self):
        self.database.record_detection("Unknown", 0.2, None, "Happy", 0.8)
        events = self.database.detection_history()
        self.assertEqual(len(events), 1)
        self.assertNotIn("image", events[0])


class FaceMatchingTests(unittest.TestCase):
    def test_threshold_returns_unknown_for_a_nonmatch(self):
        query = np.array([1.0, 0.0], dtype=np.float32)
        identities = [("Enrolled", [np.array([0.0, 1.0], dtype=np.float32)])]

        name, similarity = FaceRecognitionModel.match(query, identities, threshold=0.36)

        self.assertEqual(name, "Unknown")
        self.assertAlmostEqual(similarity, 0.0)

    def test_matching_face_returns_best_enrolled_identity(self):
        query = np.array([1.0, 0.0], dtype=np.float32)
        identities = [("Enrolled", [np.array([0.99, 0.01], dtype=np.float32)])]

        name, similarity = FaceRecognitionModel.match(query, identities, threshold=0.36)

        self.assertEqual(name, "Enrolled")
        self.assertGreater(similarity, 0.99)


if __name__ == "__main__":
    unittest.main()
