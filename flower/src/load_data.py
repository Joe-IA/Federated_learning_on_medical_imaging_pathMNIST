import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Normalize, ToTensor
from medmnist import PathMNIST



pytorch_transforms = Compose([ToTensor(), 
                              Normalize((0.5, 0.5, 0.5), 
                                        (0.5, 0.5, 0.5))])

fds = None  
partition_indices = {}

def load_data(partition_id: int, num_partitions: int, batch_size: int):
    global fds

    if fds is None:
        full_train = PathMNIST(split="train", transform=pytorch_transforms, download=True)
        fds = full_train

        np.random.seed(42)

        labels = np.array([int(np.asarray(y).squeeze()) for _, y in fds])
        num_classes = len(np.unique(labels))
        
        idx_batch = [[] for _ in range(num_partitions)]
        
        for k in range(num_classes):
            idx_k = np.where(labels == k)[0]
            np.random.shuffle(idx_k)
            

            proportions = np.random.dirichlet(np.repeat(0.5, num_partitions))

            proportions = np.array([p * (len(idx_j) < len(labels) / num_partitions) for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / proportions.sum()
            proportions = (proportions * len(idx_k)).astype(int)
            proportions[-1] = len(idx_k) - proportions[:-1].sum()
            
            start = 0
            for j in range(num_partitions):
                end = start + proportions[j]
                idx_batch[j].extend(idx_k[start:end])
                start = end
                
        for j in range(num_partitions):
            np.random.shuffle(idx_batch[j])
            partition_indices[j] = idx_batch[j]


    client_indices = partition_indices[partition_id]

    split = int(0.8 * len(client_indices))
    train_indices = client_indices[:split]
    val_indices = client_indices[split:]
    
    trainloader = DataLoader(Subset(fds, train_indices), batch_size=batch_size, shuffle=True)
    valloader = DataLoader(Subset(fds, val_indices), batch_size=batch_size)

    return trainloader, valloader

def load_centralized_dataset():
    test_dataset = PathMNIST(split="test", transform=pytorch_transforms, download=True)
    return DataLoader(test_dataset, batch_size=128)