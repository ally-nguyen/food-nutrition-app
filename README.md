# Food Photo to Nutrition

Upload a photo of a meal and the app identifies the dish, shows its top 3 guesses with confidence, estimates the calories, protein, carbs, and fat for a typical serving, and draws a Grad-CAM heatmap of where the model looked.

The model recognizes 10 Food-101 foods: caesar salad, dumplings, fried rice, hamburger, pad thai, pizza, ramen, sushi, tacos, and waffles.

> **Note:** Run all commands from the project folder (the folder this README is in). If you downloaded the ZIP from GitHub, this folder is called `food-nutrition-app-main`. The app and notebook use file paths relative to this folder, so running them from somewhere else will cause "file not found" errors.

## Setup

Requires Python 3.11. Use either conda or Python's built-in venv (both shown below).

1. Get the code, using **either** option:
   - **Download ZIP:** on the GitHub page, click the green **Code** button → **Download ZIP**, unzip it, then open a terminal in the unzipped folder:
     ```bash
     cd path/to/food-nutrition-app-main
     ```
   - **Or clone with git:**
     ```bash
     git clone https://github.com/ally-nguyen/food-nutrition-app.git
     cd food-nutrition-app
     ```
2. Create an environment and install the packages, using **either** option:
   - **With conda:**
     ```bash
     conda create -n food-ml python=3.11 -y
     conda activate food-ml
     pip install -r requirements.txt
     ```
   - **Or with Python's built-in venv** (requires Python 3.11 installed):
     ```bash
     python3.11 -m venv .venv
     source .venv/bin/activate        # Windows: .venv\Scripts\activate
     pip install -r requirements.txt
     ```
3. Register the environment as a Jupyter kernel (needed for the notebook only):
   ```bash
   python -m ipykernel install --user --name food-ml --display-name "Python (food-ml)"
   ```
   In VS Code or Jupyter, open the notebook and choose the **Python (food-ml)** kernel.

## Required packages

All packages are listed in `requirements.txt`: torch, torchvision, numpy, pillow, scikit-learn, matplotlib, grad-cam, gradio, and ipykernel.

## How to run

### Run the demo app

The trained model (`models/mobilenet_finetuned.pt`, fine-tuned MobileNetV3, 93.3% test accuracy) is included, so no training is needed. From the project folder, with your environment activated:

```bash
python app.py
```

Open the link it prints (http://127.0.0.1:7860) and upload a photo. Sample photos are in `demo_images/` and `test_variations/`. Press `Ctrl + C` in the terminal to stop the app.

### Reproduce training and evaluation

1. Open `notebooks/01_data_and_baseline.ipynb` and select the **Python (food-ml)** kernel.
2. Run the cells from top to bottom. The first run downloads the 10 food classes from Food-101 (about 1 GB, saved to `data/food10/`). Later runs skip the download.
3. The notebook trains the scratch CNN, frozen MobileNetV3, and frozen EfficientNet-B0, then runs an augmentation on/off test and fine-tunes MobileNetV3. It prints test results and saves charts to `figures/`.
   Training runs on a Mac GPU (MPS) if available, otherwise the CPU.

## Where the code is

| File                                   | What it does                                                                                             |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `src/data.py`                          | Downloads the 10 food classes, splits them into train/val/test, and builds DataLoaders with augmentation |
| `src/models.py`                        | The from-scratch CNN, plus frozen MobileNetV3 and EfficientNet-B0 with new 10-food final layers          |
| `src/train.py`                         | **Training** loop (Adam, cross-entropy, early stopping), prediction, timing, and plotting                |
| `src/nutrition.py`                     | USDA nutrition values for one typical serving of each food                                               |
| `notebooks/01_data_and_baseline.ipynb` | Main **training and evaluation** notebook                                                                |
| `app.py`                               | **Demo and inference** app: top-3 predictions, nutrition, confirm step, and Grad-CAM heatmap             |
| `figures/`                             | Training curves, sample images, and confusion matrix                                                     |
