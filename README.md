# Federated Learning on Medical Imaging with PathMNIST

This project implements a federated learning framework for medical image classification using the PathMNIST dataset. The repository includes different data distribution strategies to evaluate the performance of federated learning algorithms under both IID and non-IID settings.

## Features

- Federated learning simulation using Flower
- PathMNIST medical imaging dataset
- IID data partitioning
- Non-IID partitioning using Dirichlet distribution
- Support for experimentation with different federated learning strategies

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Joe-IA/Federated_learning_on_medical_imaging_pathMNIST.git
cd Federated_learning_on_medical_imaging_pathMNIST
```

### 2. Select the Desired Data Distribution

Choose the branch corresponding to the data distribution you want to use:

#### IID Distribution

```bash
git checkout net-18
```

#### Dirichlet Distribution (Non-IID)

```bash
git checkout dirichlet
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -e .
pip install -r requirements.txt
```

### 6. Run the Federated Learning Simulation

```bash
flwr run . --stream
```

## Dataset

This project uses the PathMNIST dataset from the MedMNIST collection, a benchmark dataset for medical image classification.

## Project Goal

The objective of this project is to compare federated learning performance under different client data distributions, particularly:

- Independent and Identically Distributed (IID) data
- Non-IID data generated using a Dirichlet distribution

These experiments help evaluate the robustness of federated learning algorithms in realistic medical imaging scenarios where data heterogeneity is common.

## License

This project is distributed under the terms of the LICENSE file included in the repository.