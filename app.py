# app.py
# A simple web app: upload a meal photo -> the model guesses the food (top 3)
# -> the app shows the estimated nutrition for that food, plus a Grad-CAM
# heatmap of which part of the photo the model focused on.
# Run it from the food-nutrition-app folder with:   python app.py

import gradio as gr
import torch
import numpy as np
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data import MEAN, STD
from src.models import get_mobilenet
from src.nutrition import nutrition_text

# The 10 foods, in the same (alphabetical) order the model learned them.
CLASS_NAMES = ["caesar_salad", "dumplings", "fried_rice", "hamburger", "pad_thai",
               "pizza", "ramen", "sushi", "tacos", "waffles"]

# If the model's top guess is below 60% sure, we ask the user to pick instead.
CONFIDENCE_THRESHOLD = 0.60

# --- Load our best model (fine-tuned MobileNetV3, trained in the notebook) ---------
model = get_mobilenet(num_classes=10)
model.load_state_dict(torch.load("models/mobilenet_finetuned.pt", map_location="cpu"))
model.eval()

# Grad-CAM needs gradients to flow back through the model's layers.
# During training we froze those layers, so we switch gradients back on here.
# (This does NOT change the model; we never train in the app.)
for param in model.parameters():
    param.requires_grad = True

# Grad-CAM looks at the model's LAST convolution layer, which holds the
# most "food-like" patterns, and measures which spots in the photo pushed
# the prediction up. Bright red = the model looked there the most.
grad_cam = GradCAM(model=model, target_layers=[model.features[-1]])

# Prepare each photo exactly like the test images were prepared during training.
preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Same resize/crop but WITHOUT normalizing, so we can draw the heatmap on the real photo.
crop_only = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
])


def pretty(food):
    """'caesar_salad' -> 'Caesar Salad'"""
    return food.replace("_", " ").title()

def make_heatmap(image, food):
    """Returns the photo with a Grad-CAM heatmap drawn on top, for one food."""
    image = image.convert("RGB")
    x = preprocess(image).unsqueeze(0)
    target = [ClassifierOutputTarget(CLASS_NAMES.index(food))]

    heat = grad_cam(input_tensor=x, targets=target)[0]     # 224x224 values from 0 to 1

    photo = np.array(crop_only(image)).astype(np.float32) / 255   # photo as numbers from 0 to 1
    return show_cam_on_image(photo, heat, use_rgb=True)           # photo + colored heatmap

def predict(image):
    """Runs when the user clicks 'Identify food'."""
    if image is None:
        return {}, "Please upload a photo first.", gr.update(visible=False), None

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

    # 4. Heatmap: where in the photo did the model look to guess the top food?
    heatmap = make_heatmap(image, best_food)

    # 5a. Confident: show the nutrition for the top guess.
    if best_prob >= CONFIDENCE_THRESHOLD:
        message = (f"### Prediction: {pretty(best_food)} ({best_prob:.0%} sure)\n\n"
                   f"{nutrition_text(best_food)}")
        return top3, message, gr.update(visible=False), heatmap

    # 5b. Not confident: show the top 3 as choices and let the user pick.
    message = (f"### Not sure about this one (best guess only {best_prob:.0%} sure).\n\n"
               "Which food is it? Pick one below.")
    choices = [pretty(food) for food in top_foods]
    return top3, message, gr.update(choices=choices, value=None, visible=True), heatmap

def confirm(choice, image):
    """Runs when the user picks a food from the choices."""
    if choice is None or image is None:
        return gr.update(), gr.update()      # nothing picked yet, change nothing
    food = choice.lower().replace(" ", "_")   # 'Caesar Salad' -> 'caesar_salad'
    message = f"### You picked: {choice}\n\n{nutrition_text(food)}"
    return message, make_heatmap(image, food)  # heatmap for the food they picked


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
            heatmap_output = gr.Image(label="Where the model looked (red = most important)")

    gr.Markdown("*Nutrition is for one typical serving (USDA data), not the exact portion in your photo. "
                "The model knows 10 foods: caesar salad, dumplings, fried rice, hamburger, pad thai, "
                "pizza, ramen, sushi, tacos, and waffles.*")

    # Connect the buttons to the functions above.
    predict_button.click(predict, inputs=image_input,
                         outputs=[top3_output, result_output, confirm_choice, heatmap_output])
    confirm_choice.change(confirm, inputs=[confirm_choice, image_input],
                          outputs=[result_output, heatmap_output])

demo.launch()
