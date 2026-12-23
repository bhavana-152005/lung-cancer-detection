Lung Cancer Detection

A transfer-learning image classifier that separates two types of lung cancer from normal tissue in histopathological images.

Results

98.50% accuracy on 3,000 test images.

Class	Precision	Recall	F1
Lung adenocarcinoma	0.99	0.96	0.98
Normal lung tissue	1.00	1.00	1.00
Lung squamous cell carcinoma	0.96	0.99	0.98
Approach
Data: 15,000 lung images from the LC25000 dataset on Kaggle, resized to 224x224 and split 80/20. The colon images are not used.
Model: VGG16 pretrained on ImageNet with frozen convolution layers, then global average pooling and dense layers (1024, 512, 3).
Training: Adam optimizer, 5 epochs.
Run it

Open Lung_Cancer_Detection_Using_CNN2.ipynb in Google Colab with a GPU, add your Kaggle API key, and run the cells in order.

This is a learning project and is not for medical use.
