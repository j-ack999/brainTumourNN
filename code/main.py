#           imports             #
import torchvision
from torch.utils.data import Subset
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from torchvision.transforms import v2
import torch
import os 
from collections import Counter
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import time 
import json

# Imports from other python files
from model_architecture import *
from sanity_check import sanity_check
from train import train
from evaluation import evaluate


#   #   #   #   #   #   #   #   #
SEED = 1
# access data about the training and test sets 
ROOT = "cleaned"
def data_inspection():
    for split in ("Training", "Testing"): # access the split (training and testing) and then go deeper to the files. so we have split - tumour class - file 
        print(split)
        for class_name in os.listdir(os.path.join(ROOT, split)):
            class_dir = os.path.join(ROOT, split, class_name)
            sizes, modes = Counter(), Counter()

            for fname in os.listdir(class_dir):
                img = Image.open(os.path.join(class_dir, fname))
                sizes[img.size] += 1 
                modes[img.mode] += 1 

            print(class_name, sum(sizes.values()), dict(sizes), dict(modes)) # this tells us each set for training has 1400 images and that of testing batch is 400 images
            # image sizes are 256 x 256, with 1400 of each type in the training set and 400 in the test set
            # note also that we are using RGB 
            # print(img.mode) # ^ validated by this line!



image_rotation = 10 # rotate each image 
flip_probability = 0.5 # what is the probability that each image gets flipped horizontally 
# more processing of the data

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # mean and std = 0.5. 

    # xnormalised = (x - 0.5) / 0.5 . 
    # imagine black, its original (x) intensity is 0.0 - we normalise it,  0 - 0.5 / 0.5 = -1. 
    # imaging white, its original (x) intensity is 1.0 - we normalise it, 1 - 0.5 / 0.5 = 1
    # therefore now our pixel intensities have been transformed from [0,1], to [-1,1]
])

transform_with_augmentation = v2.Compose([

    v2.ToImage(),
    v2.RandomHorizontalFlip(p=flip_probability),
    v2.RandomRotation(image_rotation),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # mean and std = 0.5.    
])
class BrainTumourDataset(Dataset): # inherit from the dataset class which was imported, then override the methods
        def __init__(self, root, split, transform=None): # prepares something that can be indexed over containing (path,label) for each image
            self.transform = transform
            split_dir = os.path.join(root,split) # e.g pass in 'cleaned','training' will access the cleaned folder, and then the training folder
            class_names = sorted(os.listdir(split_dir)) # access sorted contents of ROOT -> SPLIT (it accesses the names of folders containing the images)
            self.class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)} # dictionary comprehension

            self.samples = []
            for class_name, idx in self.class_to_idx.items():
                class_dir = os.path.join(split_dir ,class_name)
                for fname in sorted(os.listdir(class_dir)):
                    path = os.path.join(class_dir, fname)
                    self.samples.append((path, idx))

                    # samples is now a list of tuples which contains [path, label]
                    # e.g dataset.samples[0] = 'cleaned\\Training\\Glioma\\Tr-gl_1.jpg', 0
        

        def __len__(self):
             return len(self.samples)

        def __getitem__(self, idx):
             path, label = self.samples[idx]
             image = Image.open(path) # get the image at the current path, from classdir and fname 
             if self.transform is not None:
                  image = self.transform(image) # THIS is us tensor-ising our images. needed for gradients later on 

             return image, label
        
                 




def main():
    # data_inspection() # **UNCOMMENT AND RUN AT EACH SESSION**

    torch.manual_seed(SEED)

    full_train = BrainTumourDataset("cleaned", "Training", transform=transform)

    augmentation_train = BrainTumourDataset("cleaned", "Training", transform=transform_with_augmentation)

    indices = list(range(len(full_train)))
    # list of labels
    labels = [label for path, label in full_train.samples] # for path, label in fulltrainsamples: labels.append(label)
    # print(labels[1])
    # print(dataset.samples[1])
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=SEED, stratify=labels) # validation set sized at 20% 
    # stratisfy simply ensures each class has the same proportion in train as it does in the validation set
    
    # print(len(train_idx))
    # print(len(val_idx))
    # print(len(dataset.samples)) # how many samples do we have in our cleaned training data? 
    # print(dataset.samples[4444]) # what is the label of x sample? format of path, label, where path is the path in memory 
    

    batch_size = 32



    use_augmentation = True

    train_source = augmentation_train if use_augmentation else full_train # if use_augmentation is true then use the dataset that has been augmented

    train_set = Subset(train_source, train_idx) # use train_source but only in the positions specified by train_idx 
    val_set = Subset(full_train, val_idx)

    # use of a validation set and a training set here is not trivial 
    # this is the standard of NN's since we want to test the network to tweak the architecture on a completely different set so the model does not learn from this data


    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4, persistent_workers=True)
    # no need to shuffle the validation set 
    # note that running trainset[i] gives us (image_tensor, label)

    # list of every class we have (all four)
    classes = []
    for i in full_train.class_to_idx:
        classes.append(i)

        

    
    # Code from pytorch cifar tutorial to visualise the batches 

    def imshow(img):
        img = img / 2 + 0.5     
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()


    # get some random training images
    dataiter = iter(train_loader)
    images, batch_labels = next(dataiter)

    # show images
    # imshow(torchvision.utils.make_grid(images))
    # print labels for the batch
    # print(' '.join(f'{classes[batch_labels[j]]:5s}' for j in range(batch_size)))


    # pull in the defined network from the other file 

    
    

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    net = NeuralNetwork().to(device)
    print(f"Using {device} device")

    # for X, y in val_loader: # X = images, y = labels!
    #     print(f"Shape of X [N, C, H, W]: {X.shape}") # output is Shape of X [N, C, H, W]: torch.Size([32, 3, 256, 256])
    #                                              # what this really means is we have a batch of 32, with 3 colour channels (RGB)
    #                                              # and the image is 256 x 256 pixels 
    #     print(f"Shape of y: {y.shape} {y.dtype}") 
    #     break

    
    # sanity_check(net,images,batch_labels, device)
    # sanity check passed 
    

    ## Training of the Network ##
    

    # Define Hyperparameters: 
    lr = 1e-3
    epochs = 40
    run_name = "run_010_40_epochs"


    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)


    # set empty arrays for now so we can store the results, otherwise they'll just get replaced on each iteration
    train_loss_running = []
    train_accuracy_running = []

    validation_loss_running = []
    validation_accuracy_running = []

    # constantly want to update these to get the best possible outcome saved 
    best_val_acc = 0.0
    best_val_epoch = 0


    for i in range (epochs): 
        start = time.perf_counter()
        print(f"Epoch Number: {i+1} of {epochs}")

        # get values from the functions
        train_loss, train_accuracy = train(train_loader, net, loss_fn, optimiser, device, batch_size=batch_size) # this on its own trains one epoch, so loop it to run multiple 
        val_loss, val_accuracy, _, _ = evaluate(val_loader, net, loss_fn, device)

        # store values in lists so they are not thrown away
        validation_loss_running.append(val_loss)
        validation_accuracy_running.append(val_accuracy)

        train_loss_running.append(train_loss)
        train_accuracy_running.append(train_accuracy)

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            best_val_epoch = i+1 
            torch.save(net.state_dict(), f"{run_name}_best.pth") # hold the weights of the best epoch 

        
        with open(f"{run_name}_history.json", "w") as f:
            json.dump({"train_loss": train_loss_running, "train_acc": train_accuracy_running, "val_loss": validation_loss_running, "val_acc": validation_accuracy_running, "best_epoch": best_val_epoch}, f)



        epoch_time = time.perf_counter() - start
        print(f"Epoch time: {epoch_time:.1f} s")


    
    epoch_range = range(1, epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5)) # the way this works is just like matlab 

    # plot the data overlayed
    axes[0].plot(epoch_range, train_loss_running, label="Train")
    axes[0].plot(epoch_range, validation_loss_running, label="Validation")
    axes[0].axvline(best_val_epoch, linestyle="--", color="grey", label="Best epoch")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch Number")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epoch_range, train_accuracy_running, label="Train")
    axes[1].plot(epoch_range, validation_accuracy_running, label="Validation")
    axes[1].axvline(best_val_epoch, linestyle="--", color="grey", label="Best epoch")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch Number")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()


    plt.tight_layout()
    



    # Confusion Matrix
    net.load_state_dict(torch.load(f"{run_name}_best.pth", weights_only=True)) # load the best epoch of the current run to compute the confusion matrix of 
    _, _, ground_truth, predicted_outcome = evaluate(val_loader, net, loss_fn, device)



    # net.load_state_dict(torch.load("run_006_best.pth", weights_only=True))
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report
    ConfusionMatrixDisplay.from_predictions(ground_truth, predicted_outcome, display_labels=classes)
    plt.show()

    print(classification_report(ground_truth, predicted_outcome, target_names=classes, digits=3))

    

if __name__ == "__main__":
    main()


