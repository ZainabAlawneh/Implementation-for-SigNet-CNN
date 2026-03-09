import torch.nn as nn
import torch.nn.functional as F
import torch
import cv2
import numpy as np
import torch
import pandas as pd 
from torch.utils.data import Dataset, DataLoader
from image_processing import preprocessing_images, calculate_std, calculate_mean
from pathlib import Path
from sklearn.metrics import roc_curve
import pandas as pd 


class SigNet(nn.Module):
    def __init__(self):
        super(SigNet, self).__init__()
        self.conv1 = nn.Conv2d(1,96,11,1,0)
        self.LRN1 = nn.LocalResponseNorm(size=5,alpha=1e-4, beta=0.75, k=2)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv2 = nn.Conv2d(96,256,5,1,2) #Padding=2 keeps spatial size stable.
        self.LRN2 = nn.LocalResponseNorm(5,1e-4,0.75,2)
        self.pool2 = nn.MaxPool2d(kernel_size=3,stride=2)
        self.drop2 = nn.Dropout(p=0.1)

        self.conv3 = nn.Conv2d(256,384,3,1,1)

        self.conv4 = nn.Conv2d(384,256,3,1,1)

        self.pool3 = nn.MaxPool2d(kernel_size=3,stride=2)
        self.drop3 = nn.Dropout(p=0.1)
        
        
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 155, 220) 
            out = F.relu(self.conv1(dummy))
            out = self.LRN1(out)
            out = self.pool1(out)

            out = F.relu(self.conv2(out))
            out = self.LRN2(out)
            out = self.pool2(out)
            out = self.drop2(out)

            out = F.relu(self.conv3(out))
            out = F.relu(self.conv4(out))
            out = self.pool3(out)
            out = self.drop3(out)

            self.flattened_size = out.numel()
            print("Flattened size:", self.flattened_size)

        """
        we must compute features size , (155,220) after all layers --> (256,17,25)
        so falttened size = 256 * 17 * 25 = 108800
        """

        self.FC1 = nn.Linear(self.flattened_size, 1024)
        self.dropFC = nn.Dropout(0.1)

        self.FC2 = nn.Linear(1024, 128)


    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.LRN1(x)
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.LRN2(x)
        x = self.pool2(x)
        x = self.drop2(x)

        x = F.relu(self.conv3(x))

        x = F.relu(self.conv4(x))

        x = self.pool3(x)
        x = self.drop3(x)

        x = x.view(x.size(0), -1)

        x = F.relu(self.FC1(x))
        x = self.dropFC(x)

        x = self.FC2(x)

        x = F.normalize(x, p=2, dim=1)

        return x
    

class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.embedding_net = SigNet()

    def forward(self, x1, x2):
      emb1 = self.embedding_net(x1)
      emb2 = self.embedding_net(x2)
   
      return emb1, emb2
    

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0, alpha=1.0, beta=1.0):
        super(ContrastiveLoss, self).__init__()  
        self.margin = margin
        self.alpha = alpha
        self.beta = beta

    def forward(self, emb1, emb2, y):
        
        distance = F.pairwise_distance(emb1, emb2)

        loss = self.alpha*(1-y)*torch.pow(distance,2) + self.beta*y *torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)

        return loss.mean()
    

    
class Signature_dataset(Dataset):
    def __init__(self, pairs_list, dataset_std, mean):
        self.pairs_list = pairs_list
        self.dataset_std = dataset_std
        self.mean = mean

    def __len__(self):
        return len(self.pairs_list)
    
    def __getitem__(self, idx):
        path1, path2, label = self.pairs_list[idx]

        img1 = preprocessing_images(path1, self.dataset_std, self.mean)
        img2 = preprocessing_images(path2, self.dataset_std, self.mean)

        label = torch.tensor(label, dtype=torch.float32)

        return img1, img2, label




def train(model, dataloader, device, epochs=20):
    model.to(device)

    criterion = ContrastiveLoss(margin=1.5)
    # optimizer = torch.optim.RMSprop(
    #     model.parameters(),
    #     lr=1e-4,
    #     alpha=0.9,
    #     eps=1e-8,
    #     weight_decay=0.0005,
    #     momentum=0.9 
    # )

    optimizer = torch.optim.Adam(
        filter(lambda p:p.requires_grad, model.parameters()),
        lr=1e-5
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0

            
        all_distances = []
        all_labels = []
        for batch_idx, (img1, img2, label )in enumerate(dataloader):
            img1 = img1.to(device)
            img2 = img2.to(device)
            label = label.to(device)

            optimizer.zero_grad()

            emb1, emb2 = model(img1, img2)

            loss = criterion(emb1, emb2, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            print(f"Epoch [{epoch+1}/{epochs}], Batch [{batch_idx+1}/{len(dataloader)}]", end='\r')

           
            distance = torch.nn.functional.pairwise_distance(emb1, emb2)
                
            all_distances.append(distance.detach().cpu())
            all_labels.append(label.detach().cpu())




        all_distances = torch.cat(all_distances).numpy()
        all_labels = torch.cat(all_labels).numpy()
        labels_flipped = 1 - all_labels 
        fpr, tpr, thresholds = roc_curve(labels_flipped, -all_distances)

        fnr = 1 - tpr
        eer_threshold = thresholds[np.nanargmin(np.absolute((fnr-fpr)))]
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        print(f"Epoch [{epoch+1}/{epochs}], EER: {eer*100:2f}%, threshold: {eer_threshold:.4f}")
    

'''
Argumnets:

'''
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Training Scripts")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--Data_dir", type=str)
    args = parser.parse_args()



    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    data_path = Path(args.Data_dir)
    data = pd.read_csv(data_path)
    std = calculate_std(data.values)
    mean = calculate_mean(data.values)
    print(f"Standard Deviation  is {std}")
    print(f"Datasets Path is {data_path}, batch_size is {args.batch}, Epochs is {args.epoch}")

    dataset = Signature_dataset(data.values, std, mean)

    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True)

    model = SiameseNetwork()
    train(model, dataloader, device, epochs=args.epoch)

    saved_model = "siganet_trained_state_dic.pth"
    torch.save(model.state_dict(),saved_model)

    print(f"Model saved with name {saved_model}")


if __name__ == "__main__":
    main()
# # # """
# # # prediction
# # # """
# # # model.eval()
# # # evaluation_data = pd.read_csv(r"dataset_val_.csv")
# # # index = 11
# # # img1, img2, label = evaluation_data.values[index]

# # # print(img2, img1, label)

# # # import matplotlib.pyplot as plt 

# # # xx, a = plt.subplots(1,2, figsize=(10,5))
# # # a[0].imshow(plt.imread(img2))
# # # a[1].imshow(plt.imread(img1))

# # # std = calculate_std([evaluation_data.values[index]])
# # # print(std)

# # # with torch.no_grad():
# # #     img1_processed = preprocessing_images_for_prediction(img1, std)
# # #     img2_processed = preprocessing_images_for_prediction(img2, std)

# # #     img1_processed = img1_processed.to(device)
# # #     img2_processed = img2_processed.to(device)
    
# # #     emb1, emb2 = model(img1_processed,img2_processed)
# # #     distane = F.pairwise_distance(emb1,emb2)
# # #     print(distane)

# # # if distane > 0.27:
# # #     print("mismatch")
# # # else:
# # #     print("Matched")
