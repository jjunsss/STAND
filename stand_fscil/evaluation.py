"""Accuracy of a base model in session 0, and scores for the predictions of all sessions."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .modeling import PrototypeHead


def evaluate(predictions, index, average="batch100"):
    """Score the predictions of all sessions. Every number is in percent.

    predictions: one sequence of labels per session, session 0 included. predictions[i] follows the order of
    index.session(i).test, and a label is a position in index.classes.

    average: how one session is scored.
      "batch100"  mean accuracy of consecutive groups of 100 test photos. The last group may be shorter and counts
                  as much as the others, so the order of the test photos matters.
      "image"     correct / total.

    Returns a dict:
      sessions    accuracy after each session, on the test photos of all classes seen so far
      AA          mean of sessions
      Last        accuracy after the last session
      Base, Inc   accuracy after the last session on the test photos of the base classes and of the new classes,
                  predicted among all classes; always correct / total
    """
    if average not in ("batch100", "image"):
        raise ValueError(f'average must be "batch100" or "image", not {average!r}')
    if len(predictions) != len(index):
        raise ValueError(f"{index.name} has {len(index)} sessions, but predictions has {len(predictions)}")

    accuracies = []
    for session, predicted in zip(index, predictions):
        labels = np.array([label for _, label in session.test_items])
        predicted = np.asarray(predicted)
        if predicted.shape != labels.shape:
            raise ValueError(f"session {session.number} has {len(labels)} test photos, not {predicted.shape}")
        hit = predicted == labels
        accuracies.append(_accuracy(hit, 100 if average == "batch100" else len(hit)))

    # labels and hit now belong to the last session
    is_base = labels < index.base_classes
    return {
        "Base": float(hit[is_base].mean() * 100),
        "Inc": float(hit[~is_base].mean() * 100),
        "Last": accuracies[-1],
        "AA": float(np.mean(accuracies)),
        "sessions": accuracies,
    }


def fit_base_head(model, index, batch_size=128, num_workers=0):
    """Build the session 0 classifier on the CPU from base training images. The checkpoint head stays intact."""
    if index.name != model.config["benchmark"]:
        raise ValueError(f"{model.config['name']} belongs to {model.config['benchmark']}, not to {index.name}; "
                         "it may have been trained on photos that are test photos there")
    model.eval()
    features, labels = extract_features(model, index.session(0).train, batch_size, num_workers)
    head = PrototypeHead(model.feature_dim, index.base_classes).to(features)
    head.fit_whitening(features, labels)
    return head.eval()


def base_accuracy(model, index, batch_size=128, num_workers=0):
    """Fit on the base training split and report session 0 test accuracy (%) in groups of 100 images."""
    head = fit_base_head(model, index, batch_size, num_workers)
    features, labels = extract_features(model, index.session(0).test, batch_size, num_workers)
    predicted = head(features).argmax(1)
    return _accuracy((predicted == labels).numpy())


def _accuracy(hit, size=100):
    """Mean accuracy in percent of consecutive groups of size photos; the last group may be smaller."""
    return float(np.mean([hit[i:i + size].mean() * 100 for i in range(0, len(hit), size)]))


@torch.no_grad()
def extract_features(model, photos, batch_size=128, num_workers=4):
    """Features and labels of all photos of session.train or session.test, as two CPU tensors.

    The photos go through model.transform, and model stays in the mode (train or eval) it is in.
    """
    photos = photos.with_transform(model.transform)
    parameter = next(model.parameters())
    if len(photos) <= batch_size:
        num_workers = 0  # a single batch
    features, labels = [], []
    # deterministic convolutions in full float32 precision, as for the listed accuracies
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        for images, targets in DataLoader(photos, batch_size=batch_size, num_workers=num_workers):
            features.append(model(images.to(parameter)).float().cpu())  # to its device and precision
            labels.append(targets)
    return torch.cat(features), torch.cat(labels)
