# nutrition.py
# Estimated nutrition for ONE typical serving of each food.
# Values come from USDA nutrition data (FoodData Central / FNDDS).
# These are averages for a typical serving, NOT the actual portion in the photo.

NUTRITION = {
    "caesar_salad": {"serving": "1 cup, with dressing",        "calories": 184, "protein": 5.4,  "carbs": 7.0,  "fat": 15.3},
    "dumplings":    {"serving": "4 steamed meat dumplings",    "calories": 164, "protein": 17.1, "carbs": 14.2, "fat": 3.9},
    "fried_rice":   {"serving": "1 cup, no meat",              "calories": 238, "protein": 6.0,  "carbs": 45.0, "fat": 4.0},
    "hamburger":    {"serving": "1 single-patty burger, plain","calories": 275, "protein": 12.3, "carbs": 30.5, "fat": 11.8},
    "pad_thai":     {"serving": "1 cup, with chicken",         "calories": 304, "protein": 17.2, "carbs": 28.7, "fat": 14.0},
    "pizza":        {"serving": "1 slice cheese pizza (14 in)","calories": 272, "protein": 12.3, "carbs": 33.6, "fat": 9.8},
    "ramen":        {"serving": "1 package instant ramen",     "calories": 385, "protein": 7.9,  "carbs": 55.7, "fat": 14.5},
    "sushi":        {"serving": "6 pieces, fish + vegetables", "calories": 216, "protein": 8.4,  "carbs": 42.9, "fat": 0.7},
    "tacos":        {"serving": "1 hard-shell beef taco",      "calories": 156, "protein": 6.1,  "carbs": 13.7, "fat": 8.8},
    "waffles":      {"serving": "1 round waffle (7 in)",       "calories": 218, "protein": 5.9,  "carbs": 24.7, "fat": 10.6},
}


def get_nutrition(food):
    """Returns the nutrition dictionary for one food, e.g. get_nutrition("pizza")."""
    return NUTRITION[food]


def nutrition_text(food):
    """Returns a short, readable summary, e.g. for showing in the app."""
    n = NUTRITION[food]
    name = food.replace("_", " ").title()     # "caesar_salad" -> "Caesar Salad"
    return (f"{name} ({n['serving']}): "
            f"{n['calories']} calories, {n['protein']} g protein, "
            f"{n['carbs']} g carbs, {n['fat']} g fat")
