from fastapi import FastAPI, UploadFile, File
import torch
from PIL import Image
import io
import torch.nn.functional as F
import cv2
import numpy as np
import argparse

from train import SiameseNetwork
from image_processing import preprocessing_images_for_prediction, calculate_std_images

'''
Argumnets:

'''

parser2 = argparse.ArgumentParser(description="Prediction")
parser2.add_argument("--Model", type=str)
parser2.add_argument("--image1", type=str)
parser2.add_argument("--image2", type=str)
args2 = parser2.parse_args()

model = SiameseNetwork()
model.load_state_dict(torch.load(args2.Model))
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)





def predict(img1, img2):

    std = calculate_std_images([img1, img2])
    
    with torch.no_grad():
        img1_processed = preprocessing_images_for_prediction(img1, std)
        img2_processed = preprocessing_images_for_prediction(img2, std)

        img1_processed = img1_processed.to(device)
        img2_processed = img2_processed.to(device)
        
        emb1, emb2 = model(img1_processed,img2_processed)
        distane = F.pairwise_distance(emb1,emb2)
        print(distane)
    result=""
    if distane > 0.27:
        result = {f"mismatch , distance is {distane}"}
    else:
        result = {f"Match , distance is {distane}"}

    print(result)

predict(args2.image1, args2.image2)