# This file is dedicated to the training loop function.
import torch

def train(loader, net, loss_fn, optimiser, device, batch_size):
    size = len(loader.dataset)
    net.train()

    running_loss, correct = 0, 0

    for batch, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        pred = net(images)
        loss = loss_fn(pred, labels)

        running_loss += loss.item()
        correct += (pred.argmax(1) == labels).type(torch.float).sum().item()

        
        

        # Backpropagation

        loss.backward()
        optimiser.step()
        optimiser.zero_grad()

        if batch % 20 == 0:
            loss, current = loss.item(), batch*batch_size + len(images)
            print(f"Loss: {loss:>7f}     Progress: [{current:>5d}/{size:>5d}]")

    correct /= size
    running_loss /= len(loader)

    return running_loss, correct