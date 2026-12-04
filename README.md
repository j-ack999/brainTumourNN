# brainTumourNN
Development of a convolutional neural network capable of the classification (detection) of brain tumours from medical images



![Training and validation curves](docs/image-1.png)

This shows the loss and accuracy graphs between my train and validation sets, also showing the best overall epoch (epoch 12).
- The best validation accuracy is about 93.2% at epoch 12 
- Variation loss stops at epoch 4 at around 0.35 and rises to around 0.55 by the final epoch
- Overfitting can be seen (particularly after epoch 4) since the model keeps improving on the training data and stops improving on the unseen validation set. 

This graph was generated using the following hyperparameters: 
- lr = 1e-3
- epochs = 15 
- batch_size = 32
 
 In an attempt to decrease the overfitting I implemented augmentation of the images. 

 ![Training and validation curves](image.png)
 
 This was generated with the following differences: 

 - A new transform with augmentation sequence which involves a random horizontal flip and a random rotation, with a chance of 50% and an angle of 10 degrees respectively.
 - Number of workers increased from 0 - 4. This resulted in an increase in training time from around 20.2 seconds per epoch to 9.8 seconds per epoch, which is a decrease of around 51.5%.
 - Number of epochs has increased from 15 to 25

 The next fix for overfitting will be applying dropout 
