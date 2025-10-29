import torch

from descent import ParameterSpace
def gradient(theta):
    return torch.tensor([
        2*theta[0] - 4,
        2*theta[1] + 6,
        2*theta[2] - 2
    ])
pspace = ParameterSpace(gradient,torch.zeros(3))

from descent import adagrad
print(adagrad(pspace, initial_learning_rate=0.5))