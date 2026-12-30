"""Unit and Flask route tests for personalized diet restrictions."""
import sys
from pathlib import Path
from datetime import date, timedelta
import unittest
from unittest.mock import patch
import sqlite3
import tempfile
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recommendation_engine import (
    recipe_allowed, build_personalized_meal_plan, DIET_PREFERENCES, ALLERGY_GROUPS
)
from recipe_data import RECIPE_BY_SLUG, RECIPE_LIBRARY
import app as femcare


class FilterTests(unittest.TestCase):
    def test_every_diet_category_and_meal_slot(self):
        for diet in DIET_PREFERENCES:
            for day in (date(2026, 12, 30), date(2026, 12, 31)):
                with self.subTest(diet=diet, day=day):
                    plan = build_personalized_meal_plan({"diet_preference": diet}, {}, day)
                    self.assertEqual(len(plan["meals"]), 5)
                    self.assertFalse(plan["unavailable_slots"])
                    expected = "Vegetarian" if diet == "Vegan" else diet
                    self.assertTrue(all(r["diet_type"] == expected for r in plan["meals"]))
                    self.assertTrue(all(r["diet_match"] == diet for r in plan["meals"]))

    def test_known_allergen_and_alias_examples(self):
        cases = [
            ("vegetable_oats_upma", "gluten", "Vegetarian"),
            ("chia_fruit_pudding", "gluten", "Vegan"),
            ("vegetable_dalia", "gluten", "Vegetarian"),
            ("whole_wheat_vegetable_chapati", "gluten", "Vegetarian"),
            ("fruit_oats_bowl", "seeds", "Vegetarian"),
            ("coconut_chia_pudding", "nuts", "Vegan"),
            ("fish_vegetable_bowl", "fish", "Non-vegetarian"),
            ("fish_spinach_plate", "other: seafood", "Non-vegetarian"),
            ("egg_chickpea_salad", "eggs", "Eggetarian"),
            ("egg_chickpea_salad", "other: chana", "Eggetarian"),
            ("guava_chana_bowl", "other: chickpeas", "Vegetarian"),
            ("carrot_hummus_plate", "other: garbanzo", "Vegetarian"),
            ("banana_chia_oats", "other: coconut, banana", "Vegetarian"),
            ("coconut_chia_pudding", "other: banana; coconut", "Vegan"),
            ("chicken_vegetable_wrap", "other: wheat", "Non-vegetarian"),
            ("moong_chilla", "other: mung", "Vegetarian"),
            ("curd_fruit_bowl", "dairy", "Vegetarian"),
            ("paneer_vegetable_rice", "other: milk", "Vegetarian"),
            ("peanut_cucumber_chaat", "peanuts", "Vegetarian"),
            ("tofu_sesame_rice_bowl", "soy", "Vegan"),
            ("tofu_sesame_rice_bowl", "sesame", "Vegan"),
            ("almond_papaya_bowl", "nuts", "Vegan"),
        ]
        for slug, allergies, diet in cases:
            with self.subTest(slug=slug, allergies=allergies):
                self.assertFalse(recipe_allowed(RECIPE_BY_SLUG[slug], diet, allergies))
        self.assertFalse(recipe_allowed(RECIPE_BY_SLUG["banana_chia_oats"], "Vegan", "", "banana"))
        self.assertTrue(recipe_allowed(RECIPE_BY_SLUG["coconut_chia_pudding"], "Vegan", "dairy"))
        self.assertTrue(recipe_allowed(RECIPE_BY_SLUG["chia_fruit_pudding"], "Vegan", "dairy"))
        self.assertTrue(recipe_allowed(RECIPE_BY_SLUG["vegetable_ragi_dosa"], "Vegetarian", "gluten"))

    def test_synthetic_allergen_cases(self):
        # Independent examples exercise groups absent or uncommon in the library.
        for group, ingredient in {
            "nuts":"cashew", "peanuts":"groundnuts", "dairy":"whey",
            "gluten":"barley", "soy":"tofu", "sesame":"tahini", "seeds":"flax",
        }.items():
            r = {"name":"Example", "ingredients":[ingredient], "diet_type":"Vegetarian"}
            self.assertFalse(recipe_allowed(r, "Vegetarian", group))
        meat = {"name":"Example", "ingredients":["prawn"], "diet_type":"Non-vegetarian"}
        self.assertFalse(recipe_allowed(meat, "Non-vegetarian", "shellfish"))
        dairy = {"name":"Example", "ingredients":["paneer"], "diet_type":"Vegetarian"}
        self.assertFalse(recipe_allowed(dairy, "Vegan"))
        self.assertTrue(recipe_allowed(dairy, "Vegetarian"))
        self.assertFalse(recipe_allowed(RECIPE_BY_SLUG["curd_fruit_bowl"], "Vegan"))
        self.assertFalse(recipe_allowed(RECIPE_BY_SLUG["paneer_vegetable_rice"], "Vegan"))
        self.assertTrue(recipe_allowed({"name":"Eggplant", "ingredients":["eggplant"], "diet_type":"Vegetarian"}, "Vegan", "eggs"))

    def test_all_groups_and_no_restricted_fallback_even_high_risk(self):
        high = dict.fromkeys([k + "_prediction" for k in ("diabetes","pcos","anemia","thyroid")], 1)
        for diet in DIET_PREFERENCES:
            for allergy in (*ALLERGY_GROUPS, ", ".join(ALLERGY_GROUPS), "other: chana, tomato, coconut"):
                with self.subTest(diet=diet, allergy=allergy):
                    profile = {"diet_preference":diet, "allergies":allergy}
                    plan = build_personalized_meal_plan(profile, high, date(2026,12,30))
                    self.assertEqual(len(plan["meals"]) + len(plan["unavailable_slots"]), 5)
                    self.assertTrue(all(recipe_allowed(r, diet, allergy) for r in plan["meals"]))
        blocked = build_personalized_meal_plan({"diet_preference":"Eggetarian","allergies":"eggs"}, high)
        self.assertEqual(blocked["meals"], [])
        self.assertEqual(len(blocked["unavailable_slots"]), 5)
        self.assertEqual(blocked["recipe_count"], 0)


class DietRouteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = Path(temp.name) / "test.db"
        def test_db():
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            return conn
        patcher = patch.object(femcare, "get_db", test_db)
        patcher.start()
        self.addCleanup(patcher.stop)
        femcare.init_db()
        femcare.app.config.update(TESTING=True)
        self.client = femcare.app.test_client()
        with test_db() as conn:
            conn.execute("INSERT INTO users (id, username, password) VALUES (1,'demo','unused')")
        with self.client.session_transaction() as session:
            session["user_id"] = 1
            session["username"] = "demo"
        self.basic = {"basic_age":"25", "height_cm":"160", "basic_weight":"55",
                      "basic_cycle_length":"28", "screening_pcos":"1"}
    
    def submit(self, preference, **kwargs):
        result = self.client.post("/predict", data={**self.basic,
             "diet_preference":preference, **kwargs})
        self.assertEqual(result.status_code, 200)
    
    def recipe_slugs(self, response):
        return re.findall(rb'href="/recipe/([^"]+)"',response.data)

    def test_persisted_restrictions_routes_and_preserved_preferences(self):
        self.submit("Vegan", allergies=["none","gluten","dairy"], allergy_other="chickpeas, coconut",
                    food_dislikes="banana")
        with femcare.get_db() as conn:
            profile = conn.execute("SELECT * FROM health_profiles WHERE user_id=1").fetchone()
        self.assertEqual(profile["diet_preference"],"Vegan")
        self.assertEqual(set(profile["allergies"].split(", ")),{"gluten","dairy","chickpeas","coconut"})
        response = self.client.get("/diet")
        self.assertEqual(response.status_code,200)
        slugs = self.recipe_slugs(response)
        self.assertTrue(slugs)
        for slug in slugs:
            recipe = RECIPE_BY_SLUG[slug.decode()]
            self.assertTrue(recipe_allowed(recipe,"Vegan",profile["allergies"],"banana"))
            self.assertEqual(self.client.get("/recipe/"+slug.decode()).status_code,200)
        for slug in ("vegetable_dalia","banana_chia_oats","coconut_chia_pudding","egg_chickpea_salad","chicken_spinach_bowl"):
            denied = self.client.get("/recipe/"+slug,follow_redirects=True)
            self.assertIn(b"This recipe does not match",denied.data)
        assessment = self.client.get("/health-assessment")
        self.assertIn(b'value="Vegan" selected',assessment.data)
        self.assertRegex(assessment.data,rb'value="gluten" id="allergyGluten" checked')
        self.assertIn(b'chickpeas, coconut',assessment.data)
        self.assertIn(b'value="banana"',assessment.data)
        sattvic = self.client.get("/sattvic")
        self.assertEqual(sattvic.status_code,200)
        for recipe in RECIPE_LIBRARY:
            if not recipe_allowed(recipe,"Vegan",profile["allergies"],"banana"):
                self.assertNotIn(recipe["name"].encode(),sattvic.data)

    def test_zero_matching_recipes_no_crash(self):
        self.submit("Eggetarian", allergies=["eggs"])
        response = self.client.get("/diet")
        self.assertIn(b"No matching recipe for:",response.data)
        self.assertEqual(self.recipe_slugs(response),[])
        self.assertEqual(self.client.get("/dashboard").status_code,200)
        self.assertEqual(self.client.post("/diet",data={"meal_breakfast":"1"}).status_code,302)
        self.assertEqual(self.client.get("/recipe/egg_vegetable_chilla").status_code,302)
        sattvic = self.client.get("/sattvic")
        self.assertIn(b"Use your personalized Diet page for this preference",sattvic.data)

    def test_switch_preference_replaces_saved_choice(self):
        self.submit("Non-vegetarian",allergies=["fish"])
        self.assertTrue(self.recipe_slugs(self.client.get("/diet")))
        self.submit("Vegetarian",allergies=["peanuts"])
        for slug in self.recipe_slugs(self.client.get("/diet")):
            self.assertEqual(RECIPE_BY_SLUG[slug.decode()]["diet_type"],"Vegetarian")


if __name__ == "__main__":
    unittest.main()
