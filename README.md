# Implementation-for-SigNet-CNN
### Implementation for SigNet Convolutional Siamese Network for Writer Independent Offline Signature paper


Dataset available at http://www.cedar.buffalo.edu/NIJ/data/signatures.rar



#### training:

python train.py --batch 1 --epoch 30 --Data_dir  "dataset_.csv"

siganet_trained_state_dic.pth will be saved in root directory after training 

#### prediction new images:

python prediction.py --Model siganet_trained_state_dic.pth --image1 "test\img1.png" --image2 "test\img2.png"
