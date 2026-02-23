
import torch.nn as nn


def initialize_weights(model, method="xavier"):
 
    for module in model.modules():

        if isinstance(module, nn.Linear):

            if method == "same":
                nn.init.constant_(module.weight, 0.5)

            elif method == "xavier":
                nn.init.xavier_uniform_(module.weight)

            elif method == "he":
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')

            nn.init.zeros_(module.bias)
