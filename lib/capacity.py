import itertools
import numpy as np
import torch

from lib.dynamics import (
    batch_recall_integrate,
    hard_threshold,
    integration_steps,
    prepare_batch_v0,
)


def log2_capacity_stats(mean_vals, std_vals):
    """log2(mean) with delta-method std for error bars."""
    # Разброс переносим на логарифмическую шкалу по наклону log2 в точке среднего.
    mean_vals_log = np.log2(mean_vals)
    std_vals_log = std_vals / (mean_vals * np.log(2))
    return mean_vals_log, std_vals_log


def _all_binary_patterns(N_h, device):
    # Даже у нулевого кода есть место в подсчёте. Всего строк 2**N_h,
    # так что каждый дополнительный нейрон удваивает размер перебора.
    return torch.tensor(
        list(itertools.product([0, 1], repeat=N_h)),
        dtype=torch.float32,
        device=device,
    )


class DENSE_AM_CAPACITY:
    """Hard-threshold AM model (Figures 1a, 6, 11)."""

    def __init__(self, N_h, xi, theta, device="cpu", tau_h=0.1, tau_v=2.0):
        self.device = torch.device(device)
        self.N_h = N_h
        self.tau_h = tau_h
        self.tau_v = tau_v

        if isinstance(xi, np.ndarray):
            self.xi = torch.tensor(xi, dtype=torch.float32, device=self.device)
        elif isinstance(xi, torch.Tensor):
            self.xi = xi.to(self.device)
        else:
            raise ValueError("xi must be numpy or torch tensor")

        self.N_v = self.xi.shape[0]
        self.theta = float(theta)

        self.sqrt_Nh = torch.sqrt(torch.tensor(self.N_h, dtype=torch.float32, device=self.device))
        self.factor_h = self.sqrt_Nh / self.N_v
        self.factor_v = 1.0 / self.sqrt_Nh

    def f_h(self, h):
        return hard_threshold(h, self.theta)

    def recall(self, V0, runtime=1000, dt=0.1, max_steps=None):
        v = prepare_batch_v0(V0, self.device)
        h = torch.zeros((v.shape[0], self.N_h), device=self.device)
        steps = integration_steps(runtime, dt, max_steps)

        h, v = batch_recall_integrate(
            v, h, self.xi, self.f_h, self.factor_h, self.factor_v,
            self.tau_h, self.tau_v, steps, dt,
        )
        return self.f_h(h).detach(), v.detach()


class DENSE_AM_CAPACITY_TAU(DENSE_AM_CAPACITY):
    """Capacity model with configurable tau_v / tau_h ratio (Figure 11)."""

    def __init__(self, N_h, xi, theta, device="cpu", tau_h=0.1, tau_rartio=20):
        super().__init__(N_h, xi, theta, device=device, tau_h=tau_h, tau_v=tau_h * tau_rartio)


class DENSE_AM_NOISE(DENSE_AM_CAPACITY):
    """Hard-threshold capacity model with noisy cues (Figure 1b)."""

    def __init__(self, N_h, xi, theta=0.5, device="cpu", tau_h=0.1, tau_v=2.0):
        super().__init__(N_h, xi, theta, device=device, tau_h=tau_h, tau_v=tau_v)


class DENSE_AM_SIGMOID(DENSE_AM_CAPACITY):
    """Soft sigmoid hidden nonlinearity for capacity (Figure 10)."""

    def __init__(self, N_h, xi, theta, sharpness, device="cpu", tau_h=0.1, tau_v=2.0):
        self.sharpness = float(sharpness)
        super().__init__(N_h, xi, theta, device=device, tau_h=tau_h, tau_v=tau_v)

    def f_h(self, h):
        return torch.sigmoid(self.sharpness * (h - self.theta))


class CapacityExperiment:
    """Shared setup / counting logic for theory capacity experiments."""

    def __init__(
        self,
        N_h,
        theta,
        device="cpu",
        *,
        ratio=None,
        N_v=None,
        seed=None,
        sigma_W=1.0,
        model_cls=DENSE_AM_CAPACITY,
        model_kwargs=None,
        binarize_soft=False,
        use_int_n_v=False,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.N_h = N_h
        self.theta = theta
        self.device = device
        self.sigma_W = sigma_W
        self.binarize_soft = binarize_soft

        if N_v is not None:
            self.N_v = N_v
            self.Ratio = None
        else:
            self.Ratio = ratio if ratio is not None else 100
            self.N_v = int(self.Ratio * self.N_h) if use_int_n_v else self.Ratio * self.N_h

        # В опытах на ёмкость веса случайны и общие для всех проверяемых кодов.
        # При N_v >> N_h столбцы Xi обычно почти ортогональны.
        Xi = np.random.normal(0, self.sigma_W, size=(self.N_v, self.N_h))
        model_kwargs = dict(model_kwargs or {})
        self.model = model_cls(N_h, Xi, theta, device=device, **model_kwargs)

    def recall_all_coding_level(self, runtime=1000, sigma=0.0):
        patterns = _all_binary_patterns(self.N_h, self.device)
        # Знаем ответ заранее. По единичным битам выбираем столбцы xi,
        # складываем их по формуле (16) и даём сети только видимый образ.
        V0 = (1 / np.sqrt(self.N_h)) * patterns @ self.model.xi.t()
        if sigma > 0:
            V0 = V0 + torch.normal(0, sigma, size=V0.shape, device=self.device)

        f_h, _ = self.model.recall(V0, runtime=runtime)
        if self.binarize_soft:
            # На всех шагах ответ был плавным. В биты переводим только итог.
            f_h = (f_h > 0.5).to(dtype=torch.float32)

        # Один неверный бит бракует всю строку. Ёмкость здесь измеряем
        # числом кодов, которые сеть в точности воспроизвела к концу расчёта.
        errors = torch.abs(f_h - patterns).sum(dim=1)
        return torch.sum(errors == 0).item()


class CapacityExperimentThreshold(CapacityExperiment):
    def __init__(self, N_h, theta, device="cpu", ratio=100, seed=None):
        super().__init__(
            N_h, theta, device, ratio=ratio, seed=seed,
            model_kwargs={"tau_h": 0.1, "tau_v": 2.0},
        )


class CapacityExperimentNoise(CapacityExperiment):
    def __init__(self, N_h, theta=0.5, device="cpu", ratio=100, seed=None):
        super().__init__(
            N_h, theta, device, ratio=ratio, seed=seed, model_cls=DENSE_AM_NOISE,
        )


class CapacityExperimentRatio(CapacityExperiment):
    def __init__(self, N_h, theta, ratio, device="cpu", seed=None):
        super().__init__(
            N_h, theta, device, ratio=ratio, seed=seed, use_int_n_v=True,
            model_kwargs={"tau_h": 0.1, "tau_v": 2.0},
        )


class CapacityExperimentSigmoid(CapacityExperiment):
    def __init__(self, N_h, theta, sharpness, device="cpu", ratio=100, seed=None):
        super().__init__(
            N_h, theta, device, ratio=ratio, seed=seed,
            model_cls=DENSE_AM_SIGMOID,
            model_kwargs={"sharpness": sharpness, "tau_h": 0.1, "tau_v": 2.0},
            binarize_soft=True,
        )
        self.sharpness = sharpness


class CapacityExperimentTauRatio(CapacityExperiment):
    def __init__(self, N_h, theta, tau_rartio, device="cpu", seed=None):
        super().__init__(
            N_h, theta, device, N_v=100 * N_h, seed=seed,
            model_cls=DENSE_AM_CAPACITY_TAU,
            model_kwargs={"tau_h": 0.1, "tau_rartio": tau_rartio},
        )
