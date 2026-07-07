import torch
import torch.nn as nn
from torch.utils.data import Dataset

class GRF3DDataset(Dataset):
    def __init__(self, X, static, y=None):
        self.X=torch.tensor(X,dtype=torch.float32).permute(0,2,1)
        self.static=torch.tensor(static,dtype=torch.float32)
        self.y=torch.tensor(y if y is not None else [[0.0]*303]*X.shape[0], dtype=torch.float32)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self,i): return self.X[i], self.static[i], self.y[i]

class ResidualCNN3D(nn.Module):
    def __init__(self,n_input_channels,n_static_features,filters=(32,64,32),dropout=0.20,output_dim=303):
        super().__init__(); f1,f2,f3=filters
        self.conv=nn.Sequential(nn.Conv1d(n_input_channels,f1,7,padding=3),nn.ReLU(),nn.Dropout(dropout),nn.Conv1d(f1,f2,5,padding=2),nn.ReLU(),nn.Dropout(dropout),nn.Conv1d(f2,f3,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        self.head=nn.Sequential(nn.Linear(f3+n_static_features,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,output_dim))
    def forward(self,x,static):
        z=self.conv(x).squeeze(-1); return self.head(torch.cat([z,static],dim=1))
