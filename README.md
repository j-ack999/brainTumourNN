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