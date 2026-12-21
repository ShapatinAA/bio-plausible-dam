"""
Weight optimization for symmetric and asymmetric dense AM models.
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from lib.dynamics import device, recall_factors


def _set_seeds(seed):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)


def _run_training_epochs(V, optimizer, scheduler, num_epochs, batch_size, loss_fn,
                         verbose, log_epoch, finish_msg, flush_finish=False):
    M = V.shape[0]
    dataloader = DataLoader(
        TensorDataset(V), batch_size=batch_size, shuffle=True, drop_last=False
    )
    time_start = time.time()
    epoch_loss = 0.0

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for (V_batch,) in dataloader:
            optimizer.zero_grad()
            loss = loss_fn(V_batch)
            loss.backward()
            optimizer.step()
            # Последняя пачка бывает короче. Взвешиваем среднюю ошибку
            # по числу примеров, чтобы у каждой картинки был одинаковый вес.
            epoch_loss += loss.item() * V_batch.size(0)

        scheduler.step()
        epoch_loss /= M

        if verbose and (epoch % 100 == 0 or epoch == num_epochs - 1):
            log_epoch(epoch, epoch_loss)

    time_end = time.time()
    print(finish_msg.format((time_end - time_start) / num_epochs), flush=flush_finish)
    return epoch_loss


def optimize_weights_sigmoid(dataset, memories, N_h, num_epochs=1000, lr=1e-3,
                             verbose=False, seed=None, device=device, batch_size=512):
    
    _set_seeds(seed)

    V = torch.tensor(memories, dtype=torch.float32, device=device)
    N_v = V.shape[1]

    xi = torch.empty(N_v, N_h, device=device)
    torch.nn.init.xavier_uniform_(xi)
    # При случайных весах из статьи оптимальный порог равен 0.5. Здесь это только старт.
    # Дальше Adam подбирает один общий порог вместе с весами.
    threshold = torch.tensor(0.5, device=device)

    threshold.requires_grad_()
    xi.requires_grad_()

    optimizer = torch.optim.Adam([
        {'params': xi, 'lr': lr * np.sqrt(N_h)},
        {'params': threshold, 'lr': lr},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    factor_h, factor_v = recall_factors(N_h, N_v)

    def loss_fn(V_batch):
        # В формуле (17) образ должен после кодирования и сборки совпасть
        # с самим собой. Достаточно одного прохода туда и обратно.
        # У ступеньки почти везде нулевой градиент, поэтому на время
        # обучения сглаживаем её крутой сигмоидой.
        S = torch.sigmoid(10.0 * (factor_h * V_batch @ xi - threshold))
        # Через xi и xi.t() градиенты приходят в одну и ту же матрицу.
        V_hat = factor_v * S @ xi.t()
        return torch.mean((V_batch - V_hat) ** 2)

    def log_epoch(epoch, epoch_loss):
        print(
            f"Epoch {epoch+1:6d} | Loss: {epoch_loss:.6e} | Threshold: {threshold.item():.6f}",
            flush=True,
        )

    epoch_loss = _run_training_epochs(
        V, optimizer, scheduler, num_epochs, batch_size, loss_fn, verbose, log_epoch,
        "Training finished. Avg time per epoch {:.4f} s", flush_finish=True,
    )
    return xi.detach(), threshold.detach(), epoch_loss


def asymmetric_optimize_weights_sigmoid(dataset,
    memories, N_h, num_epochs=1000, lr=1e-3,
    verbose=False, seed=None, device=device, batch_size=512):
    # dataset оставлен для совместимости со скриптами. Размер входа берём из данных.
    _set_seeds(seed)

    V = torch.tensor(memories, dtype=torch.float32, device=device)
    N_v = V.shape[1]

    # Теперь нейрон может искать в картинке одну деталь, а дорисовывать другую.
    # За первое отвечает столбец W_vh, за второе — соответствующая строка W_hv.
    W_vh = torch.empty(N_v, N_h, device=device)
    W_hv = torch.empty(N_h, N_v, device=device)
    torch.nn.init.xavier_uniform_(W_vh)
    torch.nn.init.xavier_uniform_(W_hv)

    # У каждого скрытого нейрона свой порог, общий для всех примеров в пачке.
    threshold = torch.zeros(N_h, device=device)

    W_vh.requires_grad_()
    W_hv.requires_grad_()
    threshold.requires_grad_()

    optimizer = torch.optim.Adam([
        {'params': W_vh, 'lr': lr * np.sqrt(N_h)},
        {'params': W_hv, 'lr': lr * np.sqrt(N_h)},
        {'params': threshold, 'lr': lr},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    factor_h, factor_v = recall_factors(N_h, N_v)

    def loss_fn(V_batch):
        h_pre = factor_h * V_batch @ W_vh - threshold
        S = torch.sigmoid(10.0 * h_pre)
        V_hat = factor_v * S @ W_hv
        return torch.mean((V_batch - V_hat) ** 2)

    def log_epoch(epoch, epoch_loss):
        print(
            f"Epoch {epoch+1:5d} | Loss: {epoch_loss:.6e} | mean(θ): {threshold.mean().item():.5f}"
        )

    epoch_loss = _run_training_epochs(
        V, optimizer, scheduler, num_epochs, batch_size, loss_fn, verbose, log_epoch,
        "Training finished. Avg time per epoch: {:.4f}s",
    )
    return W_vh.detach(), W_hv.detach(), threshold.detach(), epoch_loss
