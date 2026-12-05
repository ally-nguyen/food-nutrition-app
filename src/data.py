# data.py
# Everything about getting the images ready for training:
#   1. download_food_images()  - downloads Food-101 and keeps only our 10 foods
#   2. make_loaders()          - turns the image folders into batches PyTorch can train on

import os
import random
import shutil
import tarfile
import urllib.request

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

FOOD101_URL = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"

# Pretrained models were trained on ImageNet photos that were scaled with these
# average colors (mean) and spreads (std). We scale our photos the same way.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def download_food_images(classes, data_folder):
    """
    Downloads Food-101 and saves ONLY the foods in `classes`, sorted into:
        data_folder/train/<food>/...jpg
        data_folder/val/<food>/...jpg     (10% of the training images)
        data_folder/test/<food>/...jpg
    If data_folder already exists, it does nothing.
    """
    if os.path.exists(data_folder):
        print("Images already downloaded. Skipping.")
        return

    raw_folder = data_folder + "_raw"   # temporary folder, deleted at the end

    # --- Step 1: download, keeping only our foods -------------------------
    # The full archive is ~5 GB. We read it piece by piece and only save the
    # files we want, so we never need 5+ GB of free disk space.
    print("Downloading Food-101 (~5 GB). This can take 20-60 minutes...")
    saved = 0
    with urllib.request.urlopen(FOOD101_URL) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for file in archive:
                # file.name looks like "food-101/images/pizza/12345.jpg"
                parts = file.name.split("/")
                is_our_image = len(parts) == 4 and parts[1] == "images" and parts[2] in classes
                is_split_list = file.name in ["food-101/meta/train.txt", "food-101/meta/test.txt"]

                if file.isfile() and (is_our_image or is_split_list):
                    archive.extract(file, raw_folder)
                    saved += 1
                    if saved % 1000 == 0:
                        print(f"  saved {saved} files")
    print(f"Download finished: {saved} files saved.")

    # --- Step 2: sort the images into train / val / test folders ----------
    # Food-101 comes with two lists that say which images are for training
    # and which are for testing. Each line looks like "pizza/12345".
    def read_list(split):
        names = []
        with open(f"{raw_folder}/food-101/meta/{split}.txt") as f:
            for line in f:
                line = line.strip()
                food = line.split("/")[0]
                if food in classes:
                    names.append(line)
        return names

    train_names = read_list("train")
    test_names = read_list("test")

    # Hold out 10% of the training images as a validation set.
    # (Validation = images we check on during training, to know when to stop.)
    random.seed(42)              # same split every time
    random.shuffle(train_names)
    n_val = len(train_names) // 10
    val_names = train_names[:n_val]
    train_names = train_names[n_val:]

    def move_images(names, split):
        for name in names:
            food = name.split("/")[0]
            destination = os.path.join(data_folder, split, food)
            os.makedirs(destination, exist_ok=True)
            source = os.path.join(raw_folder, "food-101", "images", name + ".jpg")
            shutil.move(source, destination)

    move_images(train_names, "train")
    move_images(val_names, "val")
    move_images(test_names, "test")
    shutil.rmtree(raw_folder)    # delete the temporary folder

    print(f"Done! train: {len(train_names)}, val: {len(val_names)}, test: {len(test_names)} images")


def make_loaders(data_folder, img_size, batch_size=32, augment=True):
    """
    Returns three DataLoaders (train, val, test).
    A DataLoader hands the model images in small groups ("batches") instead
    of all 10,000 at once.
    img_size: 128 for our small CNN, 224 for the pretrained models.
    augment: True = randomly change training photos; False = no changes (for the augmentation test).

    """
    # Training images get random changes (crop, flip, color) every time they
    # are loaded. This is "data augmentation": the model sees slightly
    # different versions of each photo, which helps it generalize.
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),             # image -> tensor of numbers between 0 and 1
        transforms.Normalize(MEAN, STD),
    ])

    # Validation and test images are NOT randomly changed, so results are fair.
    test_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Augmentation test: if augment=False, training photos are NOT randomly changed.
    if not augment:
        train_transform = test_transform

    # ImageFolder reads folders like train/pizza/*.jpg and uses the
    # folder name ("pizza") as the label.
    train_data = datasets.ImageFolder(os.path.join(data_folder, "train"), transform=train_transform)
    val_data = datasets.ImageFolder(os.path.join(data_folder, "val"), transform=test_transform)
    test_data = datasets.ImageFolder(os.path.join(data_folder, "test"), transform=test_transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    test_loader = DataLoader(test_data, batch_size=batch_size)

    return train_loader, val_loader, test_loader