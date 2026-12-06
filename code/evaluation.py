import torch

def evaluate(loader, net, loss_fn, device):
    net.eval()
    size = len(loader.dataset)
    num_batches = len(loader)
    test_loss, correct = 0, 0

    all_preds, all_labels = [], []



    with torch.no_grad():
        for (images, labels) in loader: 
            images, labels = images.to(device), labels.to(device)
            pred = net(images)
            test_loss += loss_fn(pred, labels).item()
            correct += (pred.argmax(1) == labels).type(torch.float).sum().item()

            all_labels.extend(labels.tolist()) # put all the labels in one large list, this is the ground truth
            all_preds.extend(pred.argmax(1).tolist())
        # print(all_labels)
        # print(all_preds)
        # all_labels acts as the ground truth for the confusion matrix

    test_loss /= num_batches
    correct /= size
    print(f"Evaluation: \n Accuracy: {(100*correct):>0.1f}%, \n Avg loss: {test_loss:>8f} \n")
    # print(all_labels)



    return test_loss, correct, all_labels, all_preds