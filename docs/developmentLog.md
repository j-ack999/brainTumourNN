Development log

Dated notes and reasoning behind the project, moved here from the README so the README can stay short.

30/09/26: Choosing a dataset

The first step of this project is going to be picking an appropriate dataset. I will be choosing a classification dataset, meaning that I am not concerned with the location of the brain tumour (a segmentation problem). Instead, I am purely interested in whether there is a brain tumour or not, and the type of tumour if it exists.

The first dataset that I have looked at is https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset, however, it contains a mix of different anatomical planes which might result in bias from the network. Also, the data has the large majority of the no tumour dataset in the axial view, whereas the other sets, like the meningioma folder in the testing set, contains largely sagittal plane images. The readme section of this conveniently contains a python script that is used in the preprocessing of the data to crop the images so they are all the same, which I will be using since this will save me a lot of time 
Data reference

The Training folder has 5,600 images, split between 4 classes, giving 1,400 images in each class. It is split by index (not into separate folders) into training and validation subsets of 4,480 and 1,120 images respectively.

Transformation of Data
 - Pixel intensities have been shifted from ranging from [0,1] now to [-1,1]
 - This has been done to help the optimisation step later on. It may give better accuracy in the weight update steps since we are centered around zero.

*Architecture Inspiration*
An image from https://literaryno4.github.io/cs231n-assignments-note5-Convolutional-neural-network.html/ outlining a suitable architecture for this sort of problem, which I will adapt. This documentation talks about the FC layer containing ten different scores, each relating to a different class. For this application I will only have 4 different classes for the network to guess from: glioma, meningioma, notumour and pituitary.

CS231n architecture

02/12/26: Sanity check

The sanity check has passed and this can be confirmed using the function. The initial starting loss is 1.373 (approximately equal to ln(4)) which means the untrained network spreads its guesses for the type of tumour evenly across the four classes. Additionally, the starting accuracy is equal to that of pure chance. In the tested batch, I used 32 images, therefore spread across the four classes I was expecting approximately 32/4 = 8 images belonging to each class as a guess. My result was 7 and then 12 when I ran this the second time. Also, as the loss falls, the accuracy increases.

03/12/26: Look into the overfitting problem
Large amounts of overfitting can be seen from the output graphs. The loss drops consistently decreasing after around epoch 4 but the accuracy increases to 100% which is a clear sign of overfitting. The first thing I'm looking into is data augmentation to see if this can stop the model from overfitting. I intend to flip the images and rotate them through a small angle. This is to ensure the model is genuinely learning how each type of tumour looks and not just picking up on general features of the brain to make decisions.

05/12/26 overfitting still
- data augmentation and dropout are now applied 

![alt text](image-2.png)
- 25 epochs with a dropout probability of p=0.50


The final parameters have now been decided to prevent overfitting, this has been decided using confusion matrices and comparing the data distributions. 

40 Epochs with a dropout probability of 0.3: 
![alt text](40_epochs_confusion_p0.3.png)

40 Epochs with a dropout probability of 0.5: 
![alt text](confusion_matrix_40_epochs.png)

Interestingly it can be seen that with a dropout probability of 0.3, the amount false negatives for no tumour decresed from 18 to 9. This is a 50% reduction in the amount of brain tumours that were classed as no tumour, but were actually a tumour. The obvious choice here given the nature of the application of this neural network is to set p=0.3 to decrease the amount of false negatives as possible. 

The following data was also recorded about the two runs: 
**Run 009: dropout p = 0.5** (best epoch 37)

| Class      | Precision | Recall | F1-score | Support |
|------------|:---------:|:------:|:--------:|:-------:|
| Glioma     | 0.958 | 0.975 | 0.966 | 280 |
| Meningioma | 0.973 | 0.889 | 0.929 | 280 |
| No tumour  | 0.938 | 0.979 | 0.958 | 280 |
| Pituitary  | 0.958 | 0.982 | 0.970 | 280 |
| **Accuracy**     |  |  | **0.956** | 1120 |
| Macro avg    | 0.957 | 0.956 | 0.956 | 1120 |
| Weighted avg | 0.957 | 0.956 | 0.956 | 1120 |

**Run 010: dropout p = 0.3** (best epoch 23)

| Class      | Precision | Recall | F1-score | Support |
|------------|:---------:|:------:|:--------:|:-------:|
| Glioma     | 0.967 | 0.943 | 0.955 | 280 |
| Meningioma | 0.946 | 0.932 | 0.939 | 280 |
| No tumour  | 0.968 | 0.971 | 0.970 | 280 |
| Pituitary  | 0.952 | 0.986 | 0.968 | 280 |
| **Accuracy**     |  |  | **0.958** | 1120 |
| Macro avg    | 0.958 | 0.958 | 0.958 | 1120 |
| Weighted avg | 0.958 | 0.958 | 0.958 | 1120 |

Test Set Evaluation - 400 images per class 

- **Accuracy:** 90.8%
- **Average loss:** 0.834

| Class      | Precision | Recall | F1-score | Support |
|------------|:---------:|:------:|:--------:|:-------:|
| Glioma     | 0.965 | 0.750 | 0.844 | 400 |
| Meningioma | 0.877 | 0.910 | 0.893 | 400 |
| No tumour  | 0.863 | 0.993 | 0.923 | 400 |
| Pituitary  | 0.947 | 0.980 | 0.963 | 400 |
| **Accuracy**     |  |  | **0.908** | 1600 |
| Macro avg    | 0.913 | 0.908 | 0.906 | 1600 |
| Weighted avg | 0.913 | 0.908 | 0.906 | 1600 |


Other resources used
https://docs.pytorch.org/vision/main/generated/torchvision.datasets.ImageFolder.html
https://github.com/mpirrall/pytorch-neural-network-tutorial-using-MNIST
https://www.geeksforgeeks.org/python/python-dictionary-comprehension/
https://pillow.readthedocs.io/en/stable/reference/Image.html
https://docs.pytorch.org/docs/2.15/data.html
https://vinesmsuic.github.io/cnn2/
https://www.geeksforgeeks.org/python/division-operators-in-python/
https://aws.amazon.com/what-is/overfitting/?googsrc=ai-uk <- Great resource to help diagnose overfitting and understand methods of decreasing it