"""
FemCare AI - Personalized Recommendation Engine

The engine combines the saved wellness profile, ML risk estimates,
dietary restrictions and a larger recipe library to select daily meals.

Recommendations are for general wellness support and are not medical
diagnosis or treatment.
"""

from datetime import date
import re
from recipe_data import RECIPE_LIBRARY


def _as_dict(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}


def _high_risk(predictions, name):
    prediction = predictions.get(f"{name}_prediction") or 0
    percentage = predictions.get(f"{name}_percentage") or 0
    return prediction == 1 or percentage >= 50


DIET_PREFERENCES = ("Vegetarian", "Vegan", "Eggetarian", "Non-vegetarian")

# Conservative ingredient-based rules for the current recipe library. Packaged
# ingredients and kitchen cross-contact cannot be verified by this application.
ALLERGY_GROUPS = {
    "nuts": ("almond", "walnut", "cashew", "pistachio", "hazelnut", "pecan",
             "macadamia", "brazil nut", "pine nut", "nut", "peanut", "groundnut", "coconut"),
    "peanuts": ("peanut", "groundnut", "moongphali"),
    "dairy": ("milk", "paneer", "curd", "yogurt", "yoghurt", "cheese", "ghee",
              "butter", "cream", "whey", "casein", "buttermilk", "khoya", "malai"),
    "gluten": ("wheat", "bread", "atta", "maida", "barley", "rye", "dalia",
               "spelt", "semolina", "suji", "sooji", "oat", "oats", "oat milk"),
    "soy": ("soy", "soya", "soybean", "tofu", "tempeh", "edamame"),
    "sesame": ("sesame", "til", "tahini", "gingelly"),
    "seeds": ("seed", "chia", "flax", "sunflower seed", "pumpkin seed", "sesame",
              "til", "tahini", "cumin", "jeera", "coriander", "fenugreek", "ajwain",
              "mustard", "spices"),
    "eggs": ("egg", "albumen", "mayonnaise"),
    "fish": ("fish", "salmon", "tuna", "cod", "sardine", "anchovy"),
    "shellfish": ("shellfish", "shrimp", "prawn", "crab", "lobster", "oyster", "mussel"),
}

FOOD_ALIASES = {
    "chickpea": ("chickpea", "chana", "garbanzo", "besan", "gram flour"),
    "moong dal": ("moong", "mung", "green gram"),
    "toor dal": ("toor dal", "tur dal", "arhar", "pigeon pea"),
    "rajma": ("rajma", "kidney bean"),
    "lentils": ("lentil", "dal", "dhal"),
    "rice": ("rice", "poha", "rice flour"),
    "ragi": ("ragi", "finger millet"),
    "coriander": ("coriander", "cilantro", "dhania"),
    "cumin": ("cumin", "jeera"),
    "coconut": ("coconut", "nariyal"),
    "egg": ("egg", "eggs", "albumen"),
    "chicken": ("chicken", "poultry"),
    "wheat": ("wheat", "atta", "maida", "dalia", "bread", "chapati", "roti", "semolina", "suji"),
    "peanut": ("peanut", "groundnut", "moongphali"),
}
GROUP_ALIASES = {
    "tree nut": "nuts", "tree nuts": "nuts", "nut": "nuts",
    "peanut": "peanuts", "groundnut": "peanuts",
    "milk": "dairy", "milk protein": "dairy", "dairy products": "dairy",
    "gluten free": "gluten", "wheat allergy": "gluten",
    "soybean": "soy", "soya": "soy", "seed": "seeds",
    "egg": "eggs", "fish allergy": "fish",
    "seafood": "seafood", "shell fish": "shellfish",
}
PLANT_MILK = (
    "oat milk", "coconut milk", "soy milk", "soya milk", "almond milk",
    "rice milk", "cashew milk", "plant milk",
)


def normalise_food(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _normalise_tokens(value):
    return {
        normalise_food(re.sub(r"^\s*other\s*:\s*", "", token, flags=re.I))
        for token in re.split(r"[,;\n/]|\s+and\s+", str(value or ""), flags=re.I)
        if normalise_food(re.sub(r"^\s*other\s*:\s*", "", token, flags=re.I))
    } - {"none", "no known allergies"}


def _contains(text, words):
    # Match complete terms with basic plural handling rather than arbitrary
    # substrings (e.g. "egg" must not match "eggplant").
    for word in words:
        word = normalise_food(word)
        if not word:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(word) + r"(?:s|es)?(?![a-z0-9])"
        if re.search(pattern, text):
            return True
    return False


def _recipe_text(recipe):
    # The name/steps may mention a food omitted from an ingredient list.
    return " ".join(normalise_food(value) for value in (
        [recipe.get("name", "")] + recipe.get("ingredients", []) + recipe.get("steps", [])
    ))


def _dairy_text(text):
    for phrase in PLANT_MILK:
        text = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", text)
    # Cooking descriptions such as "creamy" do not imply dairy.
    return text


def _restriction_matches(text, term):
    group = GROUP_ALIASES.get(term, term)
    if group == "seafood":
        return _contains(text, ALLERGY_GROUPS["fish"] + ALLERGY_GROUPS["shellfish"])
    if group in ALLERGY_GROUPS:
        return _contains(_dairy_text(text) if group == "dairy" else text, ALLERGY_GROUPS[group])
    for words in FOOD_ALIASES.values():
        if any(term in {normalise_food(alias), normalise_food(alias) + "s", normalise_food(alias) + "es"} for alias in words):
            return _contains(text, words)
    return _contains(text, (term,))


def recipe_allowed(recipe, preference, allergies="", dislikes=""):
    """One gate for every personalized meal and recipe detail route.

    Preference is a hard constraint, not a scoring preference. For exact
    Eggetarian/non-vegetarian requests use recipes in that category only.
    Vegan is the plant-based subset of the vegetarian recipe library.
    """
    preference = str(preference or "Vegetarian").strip().lower()
    category = str(recipe.get("diet_type", "")).strip().lower()
    text = _recipe_text(recipe)
    if preference == "vegan":
        if category not in {"vegetarian", "vegan"}:
            return False
        if _restriction_matches(text, "dairy") or _restriction_matches(text, "eggs") or _contains(text, ("honey", "gelatin", "chicken", "poultry", "meat", "beef", "pork", "mutton", "fish", "shellfish")) or _restriction_matches(text, "fish") or _restriction_matches(text, "shellfish"):
            return False
    elif preference == "vegetarian":
        if category not in {"vegetarian", "vegan"}:
            return False
        if _restriction_matches(text, "eggs") or _restriction_matches(text, "fish") or _restriction_matches(text, "shellfish") or _contains(text, ("chicken", "poultry", "meat", "beef", "pork", "mutton", "gelatin")):
            return False
    elif preference in {"eggetarian", "non-vegetarian"}:
        if category != preference:
            return False
    else:
        return False

    return not any(_restriction_matches(text, term) for term in
                   _normalise_tokens(allergies) | _normalise_tokens(dislikes))


def _food_is_blocked(recipe, preference, allergies, dislikes):
    return not recipe_allowed(recipe, preference, allergies, dislikes)


def _risk_flags(predictions):
    return {
        "diabetes": _high_risk(predictions, "diabetes"),
        "pcos": _high_risk(predictions, "pcos"),
        "anemia": _high_risk(predictions, "anemia"),
        "thyroid": _high_risk(predictions, "thyroid"),
    }


def _recipe_score(recipe, flags, preference="Vegetarian"):
    tags = set(recipe.get("tags", []))
    score = 0
    # Personalised health-goal matching.
    tag_map = {
        "anemia": {"anemia", "iron_rich"},
        "pcos": {"pcos", "high_fiber", "protein"},
        "diabetes": {"diabetes", "high_fiber", "protein"},
        "thyroid": {"thyroid", "balanced", "protein"},
    }

    for condition, active in flags.items():
        if active:
            score += 5 * len(tags.intersection(tag_map[condition]))

    # General nutrition quality helps break ties.
    score += min(float(recipe.get("protein", 0)) / 5, 4)
    score += min(float(recipe.get("fiber", 0)) / 5, 3)

    return score


def build_personalized_meal_plan(profile, predictions, recommendation_date=None):
    """
    Select one recipe per meal slot from the 50+ recipe library.

    The selection changes over time while remaining deterministic for the
    same user/day. Restrictions are applied first; health/wellness tags
    are then used to score the remaining recipes.
    """
    profile = _as_dict(profile)
    predictions = _as_dict(predictions)

    preference = profile.get("diet_preference") or "Vegetarian"
    allergies = profile.get("allergies") or ""
    dislikes = profile.get("food_dislikes") or ""
    flags = _risk_flags(predictions)

    meal_slots = [
        ("breakfast", "Breakfast", "MORNING", "🍳"),
        ("snack", "Mid-Morning", "MID-MORNING", "🍎"),
        ("lunch", "Lunch", "AFTERNOON", "🥗"),
        ("evening", "Evening Snack", "EVENING", "🍵"),
        ("dinner", "Dinner", "NIGHT", "🥘"),
    ]

    chosen = []
    unavailable = []
    eligible = [recipe for recipe in RECIPE_LIBRARY
                if recipe_allowed(recipe, preference, allergies, dislikes)]
    day_number = (
        recommendation_date.toordinal()
        if hasattr(recommendation_date, "toordinal")
        else date.today().toordinal()
    )

    for slot, label, time, icon in meal_slots:
        candidates = [
            recipe for recipe in eligible if recipe.get("meal_type") == slot
        ]

        # Never bypass allergy or dietary restrictions. If no safe recipe
        # exists for a meal slot, leave that slot empty rather than showing
        # a potentially unsuitable fallback.
        if not candidates:
            unavailable.append(label)
            continue

        scored = [
            (recipe, _recipe_score(recipe, flags, preference))
            for recipe in candidates
        ]

        scored.sort(
            key=lambda item: (
                -item[1],
                (item[0]["slug"] + str(day_number)) 
            )
        )

        # Rotate through similarly suitable recipes so the page does not
        # show the exact same meals every day.
        if scored:
            best_score = scored[0][1]
            top_pool = [item[0] for item in scored if item[1] >= best_score - 2.0]
            index = day_number % len(top_pool)
            recipe = top_pool[index]
        else:
            recipe = None

        if recipe:
            matched_reasons = []
            tags = set(recipe.get("tags", []))

            if flags["anemia"] and tags.intersection({"anemia", "iron_rich"}):
                matched_reasons.append("iron-focused")
            if flags["pcos"] and tags.intersection({"pcos", "high_fiber", "protein"}):
                matched_reasons.append("PCOS wellness")
            if flags["diabetes"] and tags.intersection({"diabetes", "high_fiber", "protein"}):
                matched_reasons.append("fibre/protein focused")
            if flags["thyroid"] and tags.intersection({"thyroid", "balanced", "protein"}):
                matched_reasons.append("balanced nutrition")

            if not matched_reasons:
                matched_reasons.append("balanced wellness")

            chosen.append({
                **recipe,
                "slot": slot,
                "label": label,
                "time": time,
                "icon": icon,
                "why": ", ".join(matched_reasons),
                "diet_match": preference,
            })

    focus = []
    if flags["anemia"]:
        focus.append(("🩸", "Iron Support", "Choose iron-rich foods and pair plant sources with vitamin-C-rich foods."))
    if flags["pcos"]:
        focus.append(("🌸", "Balanced PCOS Wellness", "Favor protein, vegetables and high-fibre carbohydrates."))
    if flags["diabetes"]:
        focus.append(("🩺", "Blood-Sugar Friendly", "Favor fibre-rich meals and limit added-sugar foods and drinks."))
    if flags["thyroid"]:
        focus.append(("🦋", "Balanced Nutrition", "Choose balanced meals with protein, vegetables and whole foods."))
    if not focus:
        focus.append(("🥗", "Balanced Wellness", "Choose varied vegetables, protein, whole grains and regular hydration."))

    return {
        "meals": chosen,
        "focus": focus,
        "preference": preference,
        "allergies": allergies,
        "dislikes": dislikes,
        "risk_flags": flags,
        "recipe_count": len(eligible),
        "library_count": len(RECIPE_LIBRARY),
        "unavailable_slots": unavailable,
    }


def build_wellness_plan(profile, predictions, meal_plan=None):
    profile = _as_dict(profile)
    predictions = _as_dict(predictions)

    flags = _risk_flags(predictions)

    bmi = float(profile.get("bmi") or 0)
    cycle = int(profile.get("cycle_length") or 28)

    stress_focus = []
    movement = []
    hydration = "Aim for regular water intake throughout the day."

    if bmi >= 25:
        movement.append("Take a 20–30 minute comfortable walk or other moderate movement.")
    else:
        movement.append("Aim for a short daily walk and gentle movement.")

    if flags["pcos"]:
        movement.append("Add gentle yoga or mobility work and keep movement consistent.")
        stress_focus.append("Try 5–10 minutes of breathing or meditation.")

    if flags["diabetes"]:
        movement.append("Break up long sitting periods with short movement breaks.")
        hydration = "Keep water nearby and choose water instead of sugary drinks."

    if flags["anemia"]:
        movement.append("Choose comfortable, low-to-moderate activity and rest if you feel unusually tired or dizzy.")

    if flags["thyroid"]:
        stress_focus.append("Keep a regular sleep and relaxation routine.")

    if not stress_focus:
        stress_focus.append("Try 5 minutes of breathing, meditation, or another calming activity.")

    cycle_note = ""
    if cycle >= 35:
        cycle_note = "Your cycle is longer than the typical 21–35 day range; continue tracking your cycle and symptoms."

    nutrition = []
    if flags["anemia"]:
        nutrition.append("Prioritize iron-rich foods and pair plant sources with vitamin-C-rich foods.")
    if flags["pcos"]:
        nutrition.append("Prefer balanced meals with protein, vegetables and high-fibre carbohydrates.")
    if flags["diabetes"]:
        nutrition.append("Prefer fibre-rich meals and limit added-sugar foods and drinks.")
    if flags["thyroid"]:
        nutrition.append("Keep meals balanced with protein, vegetables and whole foods.")
    if not nutrition:
        nutrition.append("Choose balanced meals with vegetables, protein, whole grains and regular hydration.")

    return {
        "flags": flags,
        "nutrition": nutrition,
        "movement": movement[:3],
        "stress": stress_focus[:2],
        "hydration": hydration,
        "cycle_note": cycle_note,
        "meal_plan": meal_plan or {},
    }
