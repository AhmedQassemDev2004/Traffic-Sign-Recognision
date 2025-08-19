import torch.nn as nn
import torch.nn.functional as F

class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5),     # input: (3, 64, 64), output: (32, 60, 60)
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=5),    # output: (32, 56, 56)
            nn.ReLU(),
            nn.MaxPool2d(2),                     # output: (32, 28, 28)
            nn.Dropout(0.2),

            nn.Conv2d(32, 64, kernel_size=3),    # output: (64, 26, 26)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3),    # output: (64, 24, 24)
            nn.ReLU(),
            nn.MaxPool2d(2),                     # output: (64, 12, 12)
            nn.Dropout(0.2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12 * 12, 256),       # updated for 64x64 input
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)