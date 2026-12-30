"""These checks also run in a fresh copy without trained models."""

import unittest
from unittest.mock import patch

import app


class AvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    @patch.object(app, "DATASETS", {})
    def test_missing_data_shows_setup_steps(self):
        for method, route in [
            ("GET", "/"),
            ("POST", "/choose"),
            ("POST", "/axes"),
            ("POST", "/predict"),
        ]:
            with self.subTest(route=route):
                reply = self.client.open(route, method=method)
                self.assertEqual(reply.status_code, 503)
                self.assertIn(b"python make_demo.py", reply.data)
                self.assertNotIn(b"Traceback", reply.data)
        self.assertEqual(self.client.get("/not-a-page").status_code, 404)

    @patch.object(app, "MODELS", {})
    def test_valid_data_and_missing_model(self):
        if not app.DATASETS:
            self.skipTest("Run python make_demo.py to test the prediction form")
        reply = self.client.post("/predict", data={"problem": "Regression", "area": "65"})
        self.assertEqual(reply.status_code, 503)
        self.assertIn(b"python run.py", reply.data)
        bad = self.client.post("/predict", data={"problem": "Regression", "area": "-2"})
        self.assertEqual(bad.status_code, 400)
