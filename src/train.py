# train.py
# Training and testing code shared by ALL models, so the comparison is fair.

import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """One pass over every training image. The model's weights get updated."""
    model.train()                      # turn on training behavior (e.g. dropout)
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)            # 1. model makes predictions
        loss = loss_fn(outputs, labels)    # 2. measure how wrong they are

        optimizer.zero_grad()              # 3. clear old gradients
        loss.backward()                    # 4. figure out how to adjust each weight
        optimizer.step()                   # 5. adjust the weights a little

        total_loss += loss.item() * len(labels)
        predictions = outputs.argmax(dim=1)          # highest score = predicted food
        correct += (predictions == labels).sum().item()
        total += len(labels)

    return total_loss / total, correct / total


def evaluate(model, loader, loss_fn, device):
    """Measure loss and accuracy WITHOUT changing the model."""
    model.eval()                       # turn off training behavior
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():              # no learning here, so skip gradient math
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item() * len(labels)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += len(labels)

    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, device, save_path,
                max_epochs=20, learning_rate=0.001, patience=3):
    """
    Trains the model and stops early when validation accuracy stops improving.
    An "epoch" = one full pass over the training images.
    patience = how many epochs in a row without improvement before stopping.
    Saves the best version of the model to save_path.
    Returns a dictionary of the loss/accuracy for each epoch (for plotting).
    """
    loss_fn = nn.CrossEntropyLoss()     # standard loss for picking 1 of N classes
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        seconds = time.time() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch}: train acc {train_acc:.3f}, val acc {val_acc:.3f}, "
              f"train loss {train_loss:.3f}, val loss {val_loss:.3f} ({seconds:.0f}s)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save(model.state_dict(), save_path)    # save the best version
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Validation accuracy stopped improving, stopping early.")
                break

    # Load the best version back (not the last one).
    model.load_state_dict(torch.load(save_path))
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    return history


def get_predictions(model, loader, device):
    """
    Runs the model on every image in loader.
    Returns the true labels, the predicted labels, and milliseconds per image.
    """
    model.eval()
    true_labels = []
    predicted_labels = []
    start = time.time()

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)
            predicted_labels += predictions.cpu().tolist()
            true_labels += labels.tolist()

    ms_per_image = (time.time() - start) / len(true_labels) * 1000
    return true_labels, predicted_labels, ms_per_image


def plot_history(history, title, save_path=None):
    """Plots loss and accuracy over epochs for training vs validation."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="val")
    ax1.set_title(f"{title}: loss")
    ax1.set_xlabel("epoch")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="val")
    ax2.set_title(f"{title}: accuracy")
    ax2.set_xlabel("epoch")
    ax2.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()