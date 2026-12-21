"""
Nonlinear classifiers used in the classification experiments (Table 1).
CNNClassifier: for image-shaped inputs (MNIST 784, CIFAR-10 3072)
- MLPClassifier: for arbitrary vectors (recalled hidden patterns)
- train_nonlinear_classifier: trains CNN or MLP based on input dimensionality
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# На картинке один и тот же штрих может оказаться где угодно.
# Свёртка ищет его одним и тем же фильтром во всех участках изображения.
class CNNClassifier(nn.Module):
    def __init__(self, input_channels=3, num_classes=10, input_size=32):
        super(CNNClassifier, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        # После трёх делений пополам от 28 пикселей остаётся 3, а от 32 — 4.
        # Пробный проход даёт точный размер входа первого линейного слоя.
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_size, input_size)
            x = self.conv1(dummy)
            x = self.conv2(x)
            x = self.conv3(x)
            flat_dim = x.view(1, -1).size(1)

        self.fc1 = nn.Linear(flat_dim, 128)
        self.dropout = nn.Dropout(0.25)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# Два соседних бита кода могут отвечать за совсем разные части картинки.
# Подаём весь вектор сразу на полносвязный слой.
class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MLPClassifier, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.layers(x)


# Сравниваем, насколько легко узнать класс по исходной картинке,
# по восстановленной картинке и по одному только скрытому коду.
def train_nonlinear_classifier(X_train, Y_train, X_test, Y_test, representation,
                               epochs=10, lr=0.001):
    """
    Architecture:
      - input_dim == 3072 -> CNN (CIFAR-10, 3x32x32)
      - input_dim == 784  -> CNN (MNIST, 1x28x28)
      - otherwise         -> MLP on flat vectors
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = X_train.shape[1]

    # Ветку выбирает длина строки. Аргумент representation попадает только в отчёт.
    if input_dim == 3072:
        input_channels, img_size, use_cnn = 3, 32, True
    elif input_dim == 784:
        input_channels, img_size, use_cnn = 1, 28, True
    else:
        use_cnn = False  # arbitrary feature vectors (e.g. hidden codes)

    # Для CrossEntropyLoss метка — целый номер класса.
    X_train = torch.tensor(X_train, dtype=torch.float32)
    Y_train = torch.tensor(Y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    Y_test = torch.tensor(Y_test, dtype=torch.long)

    if use_cnn:
        X_train = X_train.reshape(-1, input_channels, img_size, img_size)
        X_test = X_test.reshape(-1, input_channels, img_size, img_size)

    train_dataset = torch.utils.data.TensorDataset(X_train, Y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, Y_test)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

    # Каждый вызов обучает новый классификатор на уже подготовленных данных.
    num_classes = len(torch.unique(Y_train))
    if use_cnn:
        model = CNNClassifier(input_channels, num_classes, img_size).to(device)
    else:
        model = MLPClassifier(input_dim, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    training_loss, test_loss = [], []

    # Веса меняем только на обучающей выборке. Тестовую проверяем после каждой эпохи.
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        training_loss.append(epoch_train_loss)

        # Выключаем dropout. BatchNorm у свёрточной сети берёт статистику с обучения.
        model.eval()
        running_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        epoch_test_loss = running_loss / len(test_loader.dataset)
        test_loss.append(epoch_test_loss)
        acc = correct / total
        # Счётчик идёт с нуля, поэтому первая строка отчёта появится сразу после первой эпохи.
        if epoch % 200 == 0:
            print(
                f"Epoch [{epoch+1}/{epochs}] | Train Loss: {epoch_train_loss:.4f} | "
                f"Test Loss: {epoch_test_loss:.4f} | Test Acc {representation}: {acc:.4f}"
            )

    # Даже обучающие примеры прогоняем в режиме оценки, чтобы сравнить точность на равных.
    def compute_acc(loader):
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return correct / total

    train_acc = compute_acc(train_loader)
    test_acc = compute_acc(test_loader)

    print("\n==============================")
    print(f"Final Training Accuracy {representation}: {train_acc * 100:.2f}%")
    print(f"Final Test Accuracy {representation}: {test_acc * 100:.2f}%")
    print("==============================\n")

    # У тестовой выборки shuffle выключен. Предсказания лягут в порядке исходных картинок.
    preds = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, batch_preds = torch.max(outputs, 1)
            preds.extend(batch_preds.cpu().numpy())

    return training_loss, test_loss, np.array(preds), model, train_acc, test_acc
