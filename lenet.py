import torch
from torch import nn
import torch.nn.functional as F

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv_1 = nn.Conv2d (
            in_channels = 1,
            out_channels = 6,
            kernel_size = (5, 5),
            stride = 1, # độ trượt 
            padding = (2, 2)
        )
        self.pooling_1 = nn.AvgPool2d (
            kernel_size = (2, 2),
            stride = (2, 2),
            padding = (0, 0),
        )
        
        self.conv_2 = nn.Conv2d (
            in_channels = 6,
            out_channels = 16,
            kernel_size = (5, 5),
            stride = 1,
            padding = (0, 0)
        )
        self.pooling_2 = nn.AvgPool2d (
            kernel_size = (2, 2),
            stride = (2, 2),
            padding = (0, 0),
        )
        # khi apply kernel size (5,5) trùng với kích thước ảnh (5,5) thì ta sẽ được ảnh đầu ra có kích thước (1,1) 
        # ~ thao tác flatten
        # self.conv_3 = nn.Conv2d (
        #     in_channels = 16,
        #     out_channels = 120,
        #     kernel_size = (5, 5),
        #     stride = 1,
        #     padding = (0, 0)
        # )
        self.fc_1 = nn.Linear (
            in_features = 16*5*5,
            out_features = 120
        )
        self.fc_2 = nn.Linear (
            in_features = 120,
            out_features = 84
        )
        self.output = nn.Linear (
            in_features = 84,
            out_features = 10
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # x = x.unsqueeze(1)  # từ (bs, 28, 28) -> (bs, 1, 28, 28)

        x = F.sigmoid(self.conv_1(x))
        x = self.pooling_1(x)

        x = F.sigmoid(self.conv_2(x))
        x = self.pooling_2(x)

        x = torch.flatten(x, start_dim=1)
        x= F.sigmoid(self.fc_1(x))
        x= F.sigmoid(self.fc_2(x))
        x= self.output(x)

        return x