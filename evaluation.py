import torch

def evaluate(loader, net, loss_fn, device):
    net.eval()
    size = len(loader.dataset)
    num_batches = len(loader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for (images, labels) in loader: 
            images, labels = images.to(device), labels.to(device)
            pred = net(images)
            test_loss += loss_fn(pred, labels).item()
            correct += (pred.argmax(1) == labels).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Validation: \n Accuracy: {(100*correct):>0.1f}%, \n Avg loss: {test_loss:>8f} \n")

    return test_loss, correct