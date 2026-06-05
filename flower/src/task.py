import torch
import time
from torch.nn import CrossEntropyLoss

from flower.src.loss_function import f1_per_class

NUM_CLASSES = 9
LAMBDA_L1 = 0.001

def train(net, trainloader, epochs, lr, device):
    net.to(device)
    criterion = CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss, correct = 0.0, 0
  
    all_outputs = []
    all_labels = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    for _ in range(epochs):
        for batch in trainloader:
            images, labels = batch
            images = images.to(device)
            
            labels = labels.squeeze(-1).long().to(device)

            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            l1_norm = sum(p.abs().sum() for p in net.parameters())
            loss = loss + LAMBDA_L1 * l1_norm
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            all_outputs.append(outputs.detach())
            all_labels.append(labels.detach())
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()

    epochs_time = time.time() - start_time
    gpu_stats = {}

    if torch.cuda.is_available():
        gpu_stats = {
            "gpu_memory_allocated_mb": torch.cuda.memory_allocated(device) / 1024**2,
            "gpu_memory_reserved_mb":  torch.cuda.memory_reserved(device)  / 1024**2,
            "gpu_peak_memory_mb":      torch.cuda.max_memory_allocated(device) / 1024**2,
        }

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    f1_scores = f1_per_class(all_outputs, all_labels, NUM_CLASSES)
    accuracy = correct / (len(trainloader.dataset) * epochs)
    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss, f1_scores, epochs_time, gpu_stats, accuracy


def test(net, testloader, device):
    net.to(device)
    criterion = CrossEntropyLoss().to(device)
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images, labels = batch
            images = images.to(device)
            labels = labels.squeeze(-1).long().to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
            
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy