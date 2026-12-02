# check of the network before the training and backprop to ensure code is running as it should now rather than trying to spot a bug later on 

import torch
from torch import nn

def sanity_check(net, images, labels, device):
    images, labels = images.to(device), labels.to(device)
    
    loss_fn = nn.CrossEntropyLoss()

    # determine the loss at initialisation, verifies that the model, data pipeline and loss fn are behaving correctly from the get go 

    
    with torch.no_grad():
        pred = net(images)
        test_loss = loss_fn(pred, labels).item()
        correct = (pred.argmax(1) == labels).type(torch.float).sum().item()
        print(f"Test loss is {test_loss}")
        print(f"Amount of correct guesses is {correct}")

    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()

    for step in range(200):
        pred = net(images)
        loss = loss_fn(pred, labels)
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()

        if step % 20 == 0: # report statistics every 20th step
            print(f"Loss at step {step} is {loss.item():>7f}")
            correct = (pred.argmax(1) == labels).type(torch.float).sum().item()

            print(f"Amount of correct guesses is {correct}")

