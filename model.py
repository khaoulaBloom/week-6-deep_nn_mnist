
import torch
import torch.nn as nn


class DeepNN(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size, dropout_rate):
        super(DeepNN, self).__init__()

        self.layers = nn.ModuleList()

        self.batch_norms = nn.ModuleList()

        previous_size = input_size

        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(previous_size, hidden_size))

            self.batch_norms.append(nn.BatchNorm1d(hidden_size))

            previous_size = hidden_size

        self.output_layer = nn.Linear(previous_size, output_size)

        self.dropout = nn.Dropout(dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = x.view(x.size(0), -1)

        for layer, bn in zip(self.layers, self.batch_norms):

            x = layer(x)

            x = bn(x)

            x = self.relu(x)

            x = self.dropout(x)

        x = self.output_layer(x)

        return x
