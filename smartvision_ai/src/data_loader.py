import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class ImageDataset(Dataset):
    def __init__(self, root):
        self.paths=[]
        self.labels=[]
        self.classes=sorted(os.listdir(root))
        for i,c in enumerate(self.classes):
            p=os.path.join(root,c)
            for f in os.listdir(p):
                self.paths.append(os.path.join(p,f))
                self.labels.append(i)
        self.t=transforms.Compose([transforms.ToPILImage(),transforms.Resize((224,224)),transforms.ToTensor()])
    def __len__(self):
        return len(self.paths)
    def __getitem__(self,i):
        img=cv2.imread(self.paths[i])
        img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        img=self.t(img)
        return img,self.labels[i]