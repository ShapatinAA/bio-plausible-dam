"""Modern Hopfield / dense AM baselines (Krotov & Hopfield, 2021)."""

import numpy as np

# Каждая строка задаёт пару преобразований из таблицы 4.
# f определяет, что скрытый слой посылает видимому, g — что получает обратно.
TABLE4_MODELS = {
    "A_i": {"label": "A (i)", "f": "power", "power": 5, "g": "sign"},
    "A_ii": {"label": "A (ii)", "f": "power", "power": 10, "g": "sign"},
    "B": {"label": "B", "f": "softmax", "power": None, "g": "identity"},
    "C": {"label": "C", "f": "power", "power": 5, "g": "l2"},
}


class MHN:
    """Continuous two-layer Dense Associative Memory (Modern Hopfield Network)."""

    def __init__(self, N_h, N_v, xi, model="A_i", tau_h=1.0, tau_v=20.0):
        if model not in TABLE4_MODELS:
            raise ValueError(
                f"Unknown model {model!r}. Choose one of {list(TABLE4_MODELS)}"
            )
        self.model = model
        self.cfg = TABLE4_MODELS[model]
        self.N_h = N_h
        self.N_v = N_v
        self.tau_h = tau_h
        self.tau_v = tau_v

        if isinstance(xi, np.ndarray):
            self.xi = xi.astype(np.float32)
        else:
            raise ValueError("xi must be numpy array")

        if self.xi.shape != (N_v, N_h):
            raise ValueError(
                f"xi shape {self.xi.shape} must be (N_v, N_h)=({N_v}, {N_h})"
            )

    def f(self, h):
        kind = self.cfg["f"]
        if kind == "power":
            return np.power(h, self.cfg["power"]).astype(np.float32)
        if kind == "softmax":
            # Общий сдвиг сокращается при делении. Самая большая экспонента
            # теперь равна единице, даже если исходные h были огромными.
            z = h - np.max(h)
            e = np.exp(z)
            return (e / np.sum(e)).astype(np.float32)
        raise ValueError(f"Unknown f type: {kind}")

    def g(self, v):
        kind = self.cfg["g"]
        if kind == "sign":
            return np.sign(v).astype(np.float32)
        if kind == "identity":
            return v.astype(np.float32)
        if kind == "l2":
            norm = np.sqrt(np.sum(v ** 2))
            # У почти нулевого вектора направление ненадёжно. Деление на крошечную
            # норму растянуло бы численный шум до единичной длины.
            if norm < 1e-12:
                return np.zeros_like(v, dtype=np.float32)
            return (v / norm).astype(np.float32)
        raise ValueError(f"Unknown g type: {kind}")

    def recall(self, V0, runtime=1000, dt=0.1):
        V = V0.astype(np.float32).copy()
        h = np.zeros(self.N_h, dtype=np.float32)
        steps = int(runtime / dt)

        for _ in range(steps):
            # В таблице 4 каждый столбец xi — целый образ. На пути к h измеряем
            # сходство с каждым из них, на обратном пути складываем их с весами f(h).
            dh_dt = (-h + (self.xi.T @ self.g(V))) / self.tau_h
            dv_dt = (-V + (self.xi @ self.f(h))) / self.tau_v
            h = h + dt * dh_dt
            V = V + dt * dv_dt

        return self.f(h), self.g(V)
