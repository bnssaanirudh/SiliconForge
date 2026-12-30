import torch

class Exit(torch.nn.Module):
    def __init__(self,model,mode):
        super().__init__();self.model=model;self.mode=mode
    def forward(self,x):
        m=self.model;h=torch.relu(m.conv1((x-m.mean)/m.scale))
        if self.mode=="shallow":return m.shallow(h.mean(2))
        return m.deep(torch.relu(m.conv2(h)).mean(2))

