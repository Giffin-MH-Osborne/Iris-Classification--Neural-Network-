import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

class Model(nn.Module):
    #Input layer (4 features)
    #Hidden layer(s) (number of neurons)
    #Output layer
    def __init__(self, input=4, h1=8, h2=9, output=3):
        super().__init__()
        self.fc1 = nn.Linear(input, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, output)
    
    def propagate(self, x):
        #Rectified Linear Unit Function (Common Activiation Function)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        x = 1/(1+np.e**(-x))

        return x