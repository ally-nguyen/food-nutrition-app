# app.py
# A simple web app: upload a meal photo -> the model guesses the food (top 3)
# -> the app shows the estimated nutrition for that food.
# Run it from the food-nutrition-app folder with:   python app.py

import gradio as gr
import torch
from torchvision import transforms

from src.data import MEAN, STD
from src.models import get_mobilenet
from src.nutrition import nutrition_text

# The 10 foods, in the same (alphabetical) order the model learned them.
CLASS_NAMES = ["caesar_salad", "dumplings", "fried_rice", "hamburger", "pad_thai",
               "pizza", "ramen", "sushi", "tacos", "waffles"]

# If the model's top guess is below 60% sure, we ask the user to pick instead.
CONFIDENCE_THRESHOLD = 0.60

# --- Load our best model (MobileNetV3, trained earlier in the notebook) ---------
model = get_mobilenet(num_classes=10)
model.load_state_dict(torch.load("models/mobilenet_frozen.pt", map_location="cpu"))
model.eval()   # we are only predicting, not training

# Prepare each photo exactly like the test images were prepared during training.
preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def pretty(food):
    """'caesar_salad' -> 'Caesar Salad'"""
    return food.replace("_", " ").title()


def predict(image):
    """Runs when the user clicks 'Identify food'."""
    if image is None:
        return {}, "Please upload a photo first.", gr.update(visible=False)

    # 1. Turn the photo into numbers the model understands (a batch of 1 image).
    x = preprocess(image.convert("RGB")).unsqueeze(0)

    # 2. Ask the model. softmax turns its raw scores into probabilities (0 to 1).
    with torch.no_grad():
        scores = model(x)
        probabilities = torch.softmax(scores, dim=1)[0]

    # 3. Keep the 3 most likely foods.
    top_probs, top_indexes = probabilities.topk(3)
    top_probs = top_probs.tolist()
    top_foods = [CLASS_NAMES[i] for i in top_indexes.tolist()]

    top3 = {}   # e.g. {"Pizza": 0.91, "Waffles": 0.05, "Tacos": 0.02}
    for food, prob in zip(top_foods, top_probs):
        top3[pretty(food)] = prob

    best_food = top_foods[0]
    best_prob = top_probs[0]

    # 4a. Confident: show the nutrition for the top guess.
    if best_prob >= CONFIDENCE_THRESHOLD:
        message = (f"### Prediction: {pretty(best_food)} ({best_prob:.0%} sure)\n\n"
                   f"{nutrition_text(best_food)}")
        return top3, message, gr.update(visible=False)

    # 4b. Not confident: show the top 3 as choices and let the user pick.
    message = (f"### Not sure about this one (best guess only {best_prob:.0%} sure).\n\n"
               "Which food is it? Pick one below.")
    choices = [pretty(food) for food in top_foods]
    return top3, message, gr.update(choices=choices, value=None, visible=True)


def confirm(choice):
    """Runs when the user picks a food from the choices."""
    if choice is None:
        return gr.update()          # nothing picked yet, change nothing
    food = choice.lower().replace(" ", "_")   # 'Caesar Salad' -> 'caesar_salad'
    return f"### You picked: {choice}\n\n{nutrition_text(food)}"


# --- The page layout ---------------------------------------------------------
with gr.Blocks(title="Food Photo to Nutrition") as demo:
    gr.Markdown("# Food Photo to Nutrition\n"
                "Upload a photo of a meal and the app will guess the dish and estimate its nutrition.")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Meal photo")
            predict_button = gr.Button("Identify food", variant="primary")

        with gr.Column():
            top3_output = gr.Label(num_top_classes=3, label="Top 3 guesses")
            result_output = gr.Markdown()
            confirm_choice = gr.Radio(choices=[], label="Choose the correct food", visible=False)

    gr.Markdown("*Nutrition is for one typical serving (USDA data), not the exact portion in your photo. "
                "The model knows 10 foods: caesar salad, dumplings, fried rice, hamburger, pad thai, "
                "pizza, ramen, sushi, tacos, and waffles.*")

    # Connect the buttons to the functions above.
    predict_button.click(predict, inputs=image_input,
                         outputs=[top3_output, result_output, confirm_choice])
    confirm_choice.change(confirm, inputs=confirm_choice, outputs=result_output)


demo.launch()
