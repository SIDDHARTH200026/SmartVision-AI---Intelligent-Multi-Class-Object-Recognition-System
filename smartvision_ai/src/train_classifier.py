import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data_loader import ImageDataset
from models import vgg16,resnet50,mobilenet,efficientnet

def train(model,data,epochs=5):
    loader=DataLoader(data,batch_size=32,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=0.0001)
    lossf=nn.CrossEntropyLoss()
    for e in range(epochs):
        for x,y in loader:
            opt.zero_grad()
            p=model(x)
            loss=lossf(p,y)
            loss.backward()
            opt.step()
    return model

if __name__=="__main__":
    d=ImageDataset("data/train")
    m=vgg16(25)
    m=train(m,d)
    torch.save(m.state_dict(),"models/vgg16.pt")