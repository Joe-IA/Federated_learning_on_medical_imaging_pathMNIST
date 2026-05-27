import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Normalize, ToTensor
from medmnist import PathMNIST



pytorch_transforms = Compose([ToTensor(), 
                              Normalize((0.5, 0.5, 0.5), 
                                        (0.5, 0.5, 0.5))])

fds = None  

def load_data(partition_id: int, num_partitions: int, batch_size: int):
    global fds

    if fds is None:
        full_train = PathMNIST(split="train", transform=pytorch_transforms, download=True)
        fds = full_train

    total = len(fds)
    indices = list(range(total))
    np.random.seed(42)
    np.random.shuffle(indices)

    partition_size = total // num_partitions
    start = partition_id * partition_size
    end = start + partition_size
    partition_indices = indices[start:end]

    split = int(0.8 * len(partition_indices))
    train_indices = partition_indices[:split]
    val_indices = partition_indices[split:]
    
    trainloader = DataLoader(Subset(fds, train_indices), batch_size=batch_size, shuffle=True)
    valloader = DataLoader(Subset(fds, val_indices), batch_size=batch_size)

    return trainloader, valloader

def load_centralized_dataset():
    test_dataset = PathMNIST(split="test", transform=pytorch_transforms, download=True)
    return DataLoader(test_dataset, batch_size=128)