import torch.nn as nn
import torchvision.models as models

def vgg16(num):
    m=models.vgg16(weights="IMAGENET1K_V1")
    m.classifier[6]=nn.Linear(4096,num)
    return m

def resnet50(num):
    m=models.resnet50(weights="IMAGENET1K_V1")
    m.fc=nn.Linear(m.fc.in_features,num)
    return m

def mobilenet(num):
    m=models.mobilenet_v2(weights="IMAGENET1K_V1")
    m.classifier[1]=nn.Linear(m.last_channel,num)
    return m

def efficientnet(num):
    m=models.efficientnet_b0(weights="IMAGENET1K_V1")
    m.classifier[1]=nn.Linear(m.classifier[1].in_features,num)
    return m