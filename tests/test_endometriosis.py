"""Local integration smoke test; never opens the real femcare.db."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app as femcare
from endometriosis_model import FEATURE_NAMES, load_scores, score_endometriosis


class EndometriosisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db_path = Path(self.temp.name) / "test.db"

        def test_db():
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            return conn

        self.db_patch = patch.object(femcare, "get_db", test_db)
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)
        femcare.init_db()
        femcare.app.config.update(TESTING=True)
        self.client = femcare.app.test_client()
        with test_db() as conn:
            conn.execute("INSERT INTO users (id, username, password) VALUES (1, 'test', 'unused')")
        with self.client.session_transaction() as session:
            session["user_id"] = 1
            session["username"] = "test"
        self.basic = {"basic_age": "25", "height_cm": "160", "basic_weight": "56",
                      "basic_cycle_length": "28", "diet_preference": "Vegetarian"}
        self.endo = {"screening_endometriosis": "1", **{key: "1" for key in FEATURE_NAMES}}
        self.original = {
            "screening_diabetes": "1", "screening_pcos": "1",
            "screening_anemia": "1", "screening_thyroid": "1",
            "diabetes_high_glucose": "0", "diabetes_high_bp": "0",
            "diabetes_high_insulin": "0", "diabetes_pregnancy_history": "0",
            "hair_growth": "0", "skin_darkening": "0", "weight_gain": "0",
            "hemoglobin": "12", "fatigue": "0", "dizziness": "0", "pale_skin": "0",
            "thyroid_weight": "56", "thyroid_fatigue": "0",
            "hair_loss": "0", "mood_swings": "0",
        }

    def row(self, table):
        with femcare.get_db() as conn:
            return conn.execute(f"SELECT * FROM {table} WHERE user_id=1").fetchone()

    def test_all_five_and_skip(self):
        screen = self.client.get("/health-assessment")
        self.assertEqual(screen.status_code, 200)
        for key in FEATURE_NAMES:
            self.assertIn(key.encode(), screen.data)
        result = self.client.post("/predict", data={**self.basic, **self.original, **self.endo})
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"Endometriosis", result.data)
        score = score_endometriosis(dict.fromkeys(FEATURE_NAMES, 1), load_scores())
        self.assertIn(f"{score}% classifier score".encode(), result.data)
        prediction = self.row("health_predictions")
        self.assertEqual(prediction["endometriosis_percentage"], score)
        self.assertEqual(self.row("health_profiles")["screening_endometriosis"], 1)
        old_scores = tuple(prediction[k + "_percentage"] for k in ("diabetes", "pcos", "anemia", "thyroid"))
        for page in ("/dashboard", "/profile"):
            response = self.client.get(page)
            self.assertEqual(response.status_code, 200, page)
            self.assertIn(b"Endometriosis", response.data)
            self.assertIn(f"{score}%".encode(), response.data)
        result = self.client.post("/predict", data={**self.basic, **self.original})
        self.assertEqual(result.status_code, 200)
        prediction = self.row("health_predictions")
        self.assertIsNone(prediction["endometriosis_percentage"])
        self.assertEqual(tuple(prediction[k + "_percentage"] for k in ("diabetes", "pcos", "anemia", "thyroid")), old_scores)
        self.assertIn(b"Not assessed", self.client.get("/dashboard").data)

    def test_endo_only_and_invalid(self):
        response = self.client.post("/predict", data={**self.basic, **self.endo})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Endometriosis", response.data)
        saved = self.row("health_predictions")["endometriosis_percentage"]
        invalid = dict(self.endo)
        invalid.pop(FEATURE_NAMES[0])
        invalid_result = self.client.post("/predict", data={**self.basic, **invalid})
        self.assertEqual(invalid_result.status_code, 400)
        self.assertIn(b"please select Yes or No for Menstrual pain", invalid_result.data)
        self.assertIn(b'name="basic_weight" value="56"', invalid_result.data)
        self.assertIn(b'name="screening_endometriosis" value="1" data-screening="endometriosis" checked', invalid_result.data)
        self.assertEqual(self.client.post("/predict", data={**self.basic, **self.endo, FEATURE_NAMES[0]: "2"}).status_code, 400)
        self.assertEqual(self.client.post("/predict", data={**self.basic, **self.endo, "basic_age": "17"}).status_code, 400)
        self.assertEqual(self.row("health_predictions")["endometriosis_percentage"], saved)

    def test_decimal_weight_and_all_five_results(self):
        # HTML permits decimal kg; verify both the primary and thyroid model paths.
        for value in ("55.5", "55.0"):
            result = self.client.post("/predict", data={
                **self.basic, **self.original, **self.endo,
                "basic_weight": value, "thyroid_weight": value,
                "basic_age": "25.0", "basic_cycle_length": "28.0",
            })
            self.assertEqual(result.status_code, 200)
            self.assertIn(b"Health Risk Summary", result.data)
            self.assertIn(b"Go to Health Dashboard", result.data)
            self.assertEqual(self.row("health_profiles")["weight"], float(value))
            self.assertEqual(self.row("health_profiles")["thyroid_weight"], float(value))
            self.assertEqual(self.client.get("/dashboard").status_code, 200)
        invalid_result = self.client.post("/predict", data={**self.basic, **self.endo,"basic_weight":"nan"})
        self.assertEqual(invalid_result.status_code, 400)
        self.assertIn(b"Weight must be between", invalid_result.data)

    def test_migration_preserves_existing_row(self):
        with femcare.get_db() as conn:
            conn.execute("INSERT INTO health_predictions(user_id, diabetes_percentage) VALUES (1, 42)")
            for column in ("endometriosis_prediction", "endometriosis_percentage"):
                conn.execute(f"ALTER TABLE health_predictions DROP COLUMN {column}")
            for column in ("screening_endometriosis", "endometriosis_symptoms"):
                conn.execute(f"ALTER TABLE health_profiles DROP COLUMN {column}")
        femcare.init_db()
        femcare.init_db()
        row = self.row("health_predictions")
        self.assertEqual(row["diabetes_percentage"], 42)
        self.assertIsNone(row["endometriosis_percentage"])


if __name__ == "__main__":
    unittest.main()
