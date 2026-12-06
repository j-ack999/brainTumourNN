# subsequent testing has been on the validation set, this will be on the test set. 

import torch
from torch import nn
import matplotlib.pyplot as plt 
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from main import BrainTumourDataset, transform
from model_architecture import NeuralNetwork
from evaluation import evaluate


def test(): 
    test_set = BrainTumourDataset("cleaned", "Testing", transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=32, shuffle=False, num_workers=4, persistent_workers=True)

    classes = list(test_set.class_to_idx)

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    test_network = NeuralNetwork().to(device)
    print(f"Using {device} device")

    test_network.load_state_dict(torch.load("run_010_40_epochs_best.pth", weights_only=True))

    loss_fn = nn.CrossEntropyLoss()

    _, _, ground_truth, predicted_outcome = evaluate(test_loader, test_network, loss_fn, device)

    print(classification_report(ground_truth, predicted_outcome, target_names=classes, digits=3))
    ConfusionMatrixDisplay.from_predictions(ground_truth, predicted_outcome, display_labels=classes)

if __name__ == "__main__":
    test()