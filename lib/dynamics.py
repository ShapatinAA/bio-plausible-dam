"""
recall dynamics 
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_torch(x, device):
    if isinstance(x, np.ndarray):
        return torch.tensor(x, dtype=torch.float32, device=device)
    if isinstance(x, torch.Tensor):
        return x.to(device).float()
    raise ValueError("expected numpy array or torch tensor")


def recall_factors(N_h, N_v):
    # Коэффициенты из уравнений (1а) и (1б). При проходе туда и обратно
    # множители с корнем сокращаются. Для симметричных весов получаем xi.T @ xi / N_v.
    factor_h = np.sqrt(N_h) / N_v
    factor_v = 1.0 / np.sqrt(N_h)
    return factor_h, factor_v


def integration_steps(runtime, dt, max_steps=None):
    steps = int(runtime / dt)
    if max_steps is not None:
        steps = min(steps, max_steps)
    return steps


def hard_threshold(h, theta):
    # Ровно на пороге нейрон ещё молчит. Выше порога могут быть хоть все сразу.
    return (h > theta).to(dtype=torch.float32)


def recall_single(V0, N_h, N_v, tau_h, tau_v, device, runtime, dt, max_steps,
                  xi_v_to_h, xi_h_to_v, f_h_fn):
    """Single-pattern recall (symmetric / asymmetric trained models)."""
    v = _to_torch(V0, device)
    # Подсказку даём только видимому слою. Скрытый код сеть собирает с нуля.
    h = torch.zeros(N_h, device=device)
    v = v.clone()

    steps = integration_steps(runtime, dt, max_steps)
    factor_h, factor_v = recall_factors(N_h, N_v)

    for _ in range(steps):
        # При tau_h << tau_v скрытый слой успевает откликнуться на подсказку,
        # пока сама она ещё почти цела. Дальше активные нейроны поддерживают образ.
        dh_dt = (-h + factor_h * (xi_v_to_h @ v)) / tau_h
        dv_dt = (-v + factor_v * (xi_h_to_v @ f_h_fn(h))) / tau_v

        # Шаг Эйлера. Обе производные берём по старым h и v, иначе один
        # из слоёв заглянет на шаг вперёд и динамика получится другой.
        h_new = h + dt * dh_dt
        v_new = v + dt * dv_dt
        h, v = h_new, v_new

    # На выходе нужны биты и восстановленный образ. Само h в общем случае дробное.
    return f_h_fn(h).detach(), v.detach()


def prepare_batch_v0(V0, device):
    v = _to_torch(V0, device)
    if v.ndim == 1:
        v = v.unsqueeze(0)
    return v


def batch_recall_integrate(v, h, xi, f_h_fn, factor_h, factor_v, tau_h, tau_v, steps, dt):
    for _ in range(steps):
        # В пачке каждый пример лежит в отдельной строке. Поэтому вместо
        # xi.T @ v из recall_single пишем v @ xi сразу для всех примеров.
        dh_dt = (-h + (v @ xi) * factor_h) / tau_h
        dv_dt = (-v + (f_h_fn(h) @ xi.t()) * factor_v) / tau_v
        h = h + dt * dh_dt
        v = v + dt * dv_dt
    return h, v


# Столбец xi играет две роли. По нему узнаём деталь во входном образе
# и его же прибавляем к реконструкции, если нейрон сработал.
class DENSE_AM:
    def __init__(self, N_h, N_v, xi, theta, device=device, tau_h=1.0, tau_v=20.0):
        self.device = device
        self.N_h = N_h
        self.N_v = N_v
        self.tau_h = tau_h
        self.tau_v = tau_v

        if isinstance(xi, np.ndarray):
            self.xi = torch.tensor(xi, dtype=torch.float32, device=device)
        elif isinstance(xi, torch.Tensor):
            self.xi = xi.to(device)
        else:
            raise ValueError("xi must be numpy or torch tensor")

        self.theta = float(theta)

    def f_h(self, h):
        return hard_threshold(h, self.theta)

    def recall(self, V0, runtime=1000, dt=0.1, max_steps=None):
        return recall_single(
            V0, self.N_h, self.N_v, self.tau_h, self.tau_v, self.device,
            runtime, dt, max_steps, self.xi.t(), self.xi, self.f_h,
        )


# Две матрицы учились независимо на строках. В recall_single векторы
# идут столбцами, поэтому транспонировать приходится обе матрицы.
class Assym_DENSE_AM:
    def __init__(self, N_h, N_v, xi_vh, xi_hv, theta, device=device, tau_h=1.0, tau_v=20.0):
        self.device = device
        self.N_h = N_h
        self.N_v = N_v
        self.tau_h = tau_h
        self.tau_v = tau_v

        if isinstance(xi_vh, np.ndarray):
            self.xi_vh = torch.tensor(xi_vh, dtype=torch.float32, device=device)
        elif isinstance(xi_vh, torch.Tensor):
            self.xi_vh = xi_vh.to(device)
        else:
            raise ValueError("xi must be numpy or torch tensor")

        if isinstance(xi_hv, np.ndarray):
            self.xi_hv = torch.tensor(xi_hv, dtype=torch.float32, device=device)
        elif isinstance(xi_hv, torch.Tensor):
            self.xi_hv = xi_hv.to(device)
        else:
            raise ValueError("xi must be numpy or torch tensor")

        self.theta = theta

    def f_h(self, h):
        return hard_threshold(h, self.theta)

    def recall(self, V0, runtime=1000, dt=0.1, max_steps=None):
        return recall_single(
            V0, self.N_h, self.N_v, self.tau_h, self.tau_v, self.device,
            runtime, dt, max_steps, self.xi_vh.t(), self.xi_hv.t(), self.f_h,
        )
