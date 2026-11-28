
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GINConv, global_mean_pool


class GINClassifier(nn.Module):

    def __init__(self, hidden_dim=64, num_classes=10):
        super().__init__()

        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))

        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))

        self.conv3 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):

        x = torch.cat([data.x, data.pos / 28.0], dim=1)

        x = F.relu(self.bn1(self.conv1(x, data.edge_index)))
        x = F.relu(self.bn2(self.conv2(x, data.edge_index)))
        x = F.relu(self.bn3(self.conv3(x, data.edge_index)))

        x = global_mean_pool(x, data.batch)

        x = F.dropout(x, p=0.2, training=self.training)

        return self.classifier(x)
