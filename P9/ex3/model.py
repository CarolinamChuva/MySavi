#!/usr/bin/env python3
# Sistemas Avançados de Visão Industrial (SAVI 26-27)
# Miguel Riem Oliveira, DEM, UA
import torch.nn as nn
import torch.nn.functional as F

class ModelFullyConected(nn.Module):
    "__int__: modelo de arquitetura"
    "foward: função que corre a imagem do modelo e mostra os resultados"

    def __init__(self):
        super(ModelFullyConected, self).__init__()  # call constructor of the superclass

        # -----------------------------------------
        # Model architecture
        # -----------------------------------------
        num_channels = 3
        image_height = 64
        image_width = 64
        num_outputs = 5  # 5 are the logits of the 5 classes

        self.fc1 = nn.Linear(num_channels * image_height * image_width, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_outputs)  # output layer

        print('Model initialized with ' + str(self.getNumberOfParameters() / 1000000) + ' million params')

    def getNumberOfParameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, image_tensor, debug=True):

        print('Forward called ...') if debug else None

        print('Input tensor size ' + str(image_tensor.size())) if debug else None

        x = image_tensor.view(image_tensor.size(0), -1)  # changes from 3x64x64 to 12288

        print('After view tensor size ' + str(x.size())) if debug else None

        x = F.relu(self.fc1(x))
        print('After fc1 tensor size ' + str(x.size())) if debug else None

        x = F.relu(self.fc2(x))
        print('After fc2 tensor size ' + str(x.size())) if debug else None

        x = self.fc3(x)  # output layer, sem ReLU: são os logits das 5 classes
        print('After fc3 tensor size ' + str(x.size())) if debug else None

        return x