"""
Dataset loading for MNIST and CIFAR-10 experiments.
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import numpy as np
from torchvision import datasets, transforms
from lib import config


def create_memories(which_dataset, number_of_memories, train=True):
    # Берём первые примеры в порядке набора данных. Когда скрипт повторно
    # читает метки, строка с номером i должна попасть к той же картинке.
    if which_dataset == "mnist":
        mnist_data = datasets.MNIST(
            root=str(config.DATA_DIR), download=True, train=train, transform=transforms.ToTensor()
        )
        memories = np.stack([
            # Развернув картинку в строку, на каждую цифру приходится 784 числа.
            mnist_data[i][0].numpy().squeeze(0).reshape(-1)
            for i in range(number_of_memories)
        ])
        labels = np.array([mnist_data[i][1] for i in range(number_of_memories)])

    elif which_dataset == "cifar10":
        transform = transforms.Compose([transforms.ToTensor()])
        # ToTensor раскладывает цвета по каналам. В строке сначала идут все
        # красные пиксели, затем зелёные и только потом синие.
        cifar10_data = datasets.CIFAR10(
            root=str(config.DATA_DIR), download=True, train=train, transform=transform
        )
        memories = np.stack([
            cifar10_data[i][0].numpy().reshape(-1)
            for i in range(number_of_memories)
        ])
        labels = np.array([cifar10_data[i][1] for i in range(number_of_memories)])

    else:
        raise ValueError("which_dataset must be 'mnist' or 'cifar10'")

    # При обучении памяти цель — сама картинка. Метки пригодятся позже классификатору.
    return memories, labels
