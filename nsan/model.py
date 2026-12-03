"""Finite-grid RSNN and its explicit, trial-local learning rule."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    """Network and field constants. Time constants and probe length are in ms."""

    grid_shape: tuple[int, int] = (16, 16)
    n_inputs: int = 32
    dt_ms: float = 5.0
    update_steps: int = 32
    probe_ms: float = 50.0
    in_density: float = 0.10
    rec_density: float = 0.10
    out_density: float = 0.10
    sigma_w: float = 3.0
    input_gain: float = 1.0
    rec_gain: float = 0.5
    out_gain: float = 0.2
    alif_fraction: float = 0.5
    kappa_alif: float = 0.1
    theta_b: float = 1.0
    tau_v: float = 20.0
    tau_a: float = 500.0
    tau_o: float = 50.0
    tau_e: float = 200.0
    tau_c: float = 200.0
    tau_r: float = 100.0
    lambda_m: float = 0.75
    alpha: float = 0.1
    k: float = 1.0
    mu_c: float = 0.5
    beta: float = 0.10
    gamma: float = math.log(1.5)

    def __post_init__(self) -> None:
        h, w = self.grid_shape
        if min(h, w, self.n_inputs, self.update_steps) <= 0:
            raise ValueError("grid dimensions, n_inputs and update_steps must be positive")
        for name in ("dt_ms", "probe_ms", "sigma_w", "theta_b", "tau_v", "tau_a",
                     "tau_o", "tau_e", "tau_c", "tau_r", "k"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("in_density", "rec_density", "out_density", "alif_fraction", "lambda_m", "mu_c"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("input_gain", "rec_gain", "out_gain", "kappa_alif", "alpha"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not (math.isfinite(self.beta) and math.isfinite(self.gamma)):
            raise ValueError("beta and gamma must be finite")

    @property
    def n_neurons(self) -> int:
        return math.prod(self.grid_shape)

    @property
    def lambda_v(self) -> float:
        return math.exp(-self.dt_ms / self.tau_v)

    @property
    def lambda_a(self) -> float:
        return math.exp(-self.dt_ms / self.tau_a)

    @property
    def lambda_o(self) -> float:
        return math.exp(-self.dt_ms / self.tau_o)

    @property
    def lambda_e(self) -> float:
        return math.exp(-self.dt_ms / self.tau_e)

    @property
    def lambda_c(self) -> float:
        return math.exp(-self.dt_ms / self.tau_c)

    @property
    def rho(self) -> float:
        return -math.expm1(-self.dt_ms / self.tau_r)


@dataclass(frozen=True)
class Condition:
    """Interventions on one fixed network. None for beta/gamma enables the configured value."""

    teaching: str = "diffuse"
    beta: float | None = 0.0
    gamma: float | None = 0.0
    receptor: str = "local"
    mu_c: float | None = None
    lambda_m: float | None = None
    constant_gate: float | None = None
    shuffle_gate: bool = False
    teaching_scale: float = 1.0
    feedback: str = "sparse"
    threshold_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.teaching not in {"direct", "diffuse", "retain", "off"}:
            raise ValueError("teaching must be direct, diffuse, retain or off")
        if self.receptor not in {"local", "shared"}:
            raise ValueError("receptor must be local or shared")
        if self.feedback not in {"sparse", "dense", "off"}:
            raise ValueError("feedback must be sparse, dense or off")
        for name in ("beta", "gamma"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not math.isfinite(self.threshold_offset):
            raise ValueError("threshold_offset must be finite")
        for name in ("mu_c", "lambda_m"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not math.isfinite(self.teaching_scale) or self.teaching_scale < 0:
            raise ValueError("teaching_scale must be nonnegative and finite")
        if self.constant_gate is not None:
            if not math.isfinite(self.constant_gate) or self.constant_gate <= 0:
                raise ValueError("constant_gate must be positive and finite")
            if self.shuffle_gate:
                raise ValueError("constant and shuffled gating are separate controls")

    @classmethod
    def for_group(cls, name: str, **overrides) -> Condition:
        groups = {
            "A0": cls(teaching="direct"),
            "A1": cls(),
            "A-RET": cls(teaching="retain"),
            "A-SCALE": cls(teaching="direct"),
            "A-DENSE": cls(teaching="direct", feedback="dense"),
            "B00": cls(),
            "B1": cls(beta=None),
            "B10": cls(beta=None),
            "B2": cls(gamma=None),
            "B01": cls(gamma=None),
            "B3": cls(beta=None, gamma=None),
            "B11": cls(beta=None, gamma=None),
            "C-L": cls(beta=None, gamma=None),
            "C-S": cls(beta=None, gamma=None, receptor="shared"),
            "C-I": cls(beta=None, gamma=None, mu_c=0.0),
        }
        try:
            group = groups[name.upper()]
        except KeyError:
            raise ValueError(f"unknown experimental group: {name!r}") from None
        return replace(group, **overrides)


@dataclass(frozen=True)
class Diagnostics:
    """Batch-first trajectories at the states read on each 0-based step.

    Teaching and gate are window-relative; their first point is injection_idx.
    The trial trace at any window step is decision_trace times trace_decay.
    The teaching support map is structural (nonzero feedback rows); actual
    injection is teaching[:, 0], whose cancellations can differ by example.
    """

    spikes: Tensor
    concentration: Tensor
    receptor: Tensor
    threshold: Tensor
    voltage: Tensor
    decision_spike_counts: Tensor
    decision_q: Tensor
    epsilon: Tensor | None
    decision_trace: Tensor | None
    teaching: Tensor | None
    gate: Tensor | None
    trace_decay: Tensor | None
    feedback_support: Tensor | None
    decision_idx: int
    injection_idx: int | None
    condition: Condition

    @property
    def direct_injection(self) -> Tensor | None:
        return None if self.teaching is None else self.teaching[:, 0]


@dataclass(frozen=True)
class SimulationResult:
    logits: Tensor
    g_rec: Tensor | None  # [B,E], aligned with RSNN.rec_dst/rec_src
    g_out: Tensor | None  # [B,2,N], masked
    diagnostics: Diagnostics | None = None


def moore_matrix(grid_shape: tuple[int, int], *, device: str | torch.device = "cpu",
                 dtype: torch.dtype = torch.float32) -> Tensor:
    """Mass-preserving, nonperiodic Moore operator [destination, source]."""
    h, w = grid_shape
    if min(h, w) <= 0:
        raise ValueError("grid dimensions must be positive")
    ids = torch.arange(h * w, device=device)
    rows, cols = ids // w, ids % w
    neighbor = ((rows[:, None] - rows).abs() <= 1) & ((cols[:, None] - cols).abs() <= 1)
    matrix = neighbor.to(dtype=dtype) / 9
    matrix.diagonal().add_((9 - neighbor.sum(dim=0)).to(dtype=dtype) / 9)
    return matrix


def surrogate_derivative(margin: Tensor, theta_b: float) -> Tensor:
    return (0.3 / theta_b) * (1 - (margin / theta_b).abs()).clamp_min(0)


class _SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, margin: Tensor, theta_b: float) -> Tensor:
        ctx.save_for_backward(margin)
        ctx.theta_b = theta_b
        return (margin >= 0).to(margin.dtype)

    @staticmethod
    def backward(ctx, upstream: Tensor) -> tuple[Tensor, None]:
        (margin,) = ctx.saved_tensors
        return upstream * surrogate_derivative(margin, ctx.theta_b), None


class RSNN(nn.Module):
    """Masked recurrent SNN. simulate is read-only; only step applies an update.

    The explicit learning rule updates the w_rec/w_out buffers rather than using
    autograd parameters. Buffers support state_dict, deepcopy and .to(). The
    reference bptt_logits method takes optional differentiable weight arguments.
    """

    def __init__(self, config: ModelConfig = ModelConfig(), seed: int = 0,
                 device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32):
        super().__init__()
        if not dtype.is_floating_point:
            raise TypeError("model dtype must be floating point")
        self.config = config
        self.seed = seed
        n = config.n_neurons
        rng = torch.Generator(device="cpu").manual_seed(seed)

        def uniform_mask(rows: int, cols: int, density: float) -> Tensor:
            num = rows * cols
            out = torch.zeros(num, dtype=torch.bool)
            out[torch.randperm(num, generator=rng)[:round(num * density)]] = True
            return out.view(rows, cols)

        m_in = uniform_mask(n, config.n_inputs, config.in_density)
        m_out = uniform_mask(2, n, config.out_density)
        rec_candidates = ~torch.eye(n, dtype=torch.bool)
        m_rec = torch.zeros_like(rec_candidates)
        edge_count = round(n * (n - 1) * config.rec_density)
        if config.rec_density == 1:
            m_rec = rec_candidates
        elif edge_count:
            dst, src = torch.where(rec_candidates)
            w = config.grid_shape[1]
            distance_sq = ((dst // w - src // w).square() + (dst % w - src % w).square())
            # Gumbel top-k samples a weighted ordering without replacement; log
            # weights avoid underflow even for a narrow distance kernel.
            u = torch.rand(distance_sq.shape, generator=rng, dtype=torch.float64)
            scores = -distance_sq.to(torch.float64) / (2 * config.sigma_w**2) - (-u.log()).log()
            chosen = scores.topk(edge_count, sorted=False).indices
            m_rec[dst[chosen], src[chosen]] = True
        rec_dst, rec_src = torch.where(m_rec)

        def weights(mask: Tensor, gain: float) -> Tensor:
            draw = torch.randn(mask.shape, generator=rng, dtype=torch.float64)
            scale = gain / mask.sum(dim=1, keepdim=True).to(draw.dtype).clamp_min(1).sqrt()
            return (draw * scale).masked_fill(~mask, 0)

        w_in = weights(m_in, config.input_gain)
        w_rec = weights(m_rec, config.rec_gain)
        w_out = weights(m_out, config.out_gain)
        b = w_out.T.contiguous().clone()
        b_dense = torch.randn(b.shape, generator=rng, dtype=torch.float64)
        b_dense = b_dense / torch.linalg.vector_norm(b_dense, dim=0) * torch.linalg.vector_norm(b, dim=0)
        kappa = torch.zeros(n, dtype=torch.float64)
        kappa[torch.randperm(n, generator=rng)[:round(n * config.alif_fraction)]] = config.kappa_alif
        # One random cycle has no fixed points for N>1; draw it after all shared initial weights.
        cycle = torch.randperm(n, generator=rng)
        gate_permutation = torch.empty_like(cycle)
        gate_permutation[cycle] = cycle.roll(1)

        for name, value in {
            "m_in": m_in, "m_rec": m_rec, "m_out": m_out, "rec_dst": rec_dst, "rec_src": rec_src,
            "w_in": w_in, "w_rec": w_rec, "w_out": w_out, "b": b, "b_dense": b_dense,
            "kappa": kappa, "moore": moore_matrix(config.grid_shape, dtype=torch.float64),
            "gate_permutation": gate_permutation,
        }.items():
            self.register_buffer(name, value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype))
        self._lambda_v, self._lambda_a = config.lambda_v, config.lambda_a
        self._lambda_o, self._lambda_c, self._rho = config.lambda_o, config.lambda_c, config.rho
        self._lambda_e = config.lambda_e
        self._probe_steps = math.ceil(config.probe_ms / config.dt_ms)

    @property
    def device(self) -> torch.device:
        return self.w_rec.device

    @property
    def dtype(self) -> torch.dtype:
        return self.w_rec.dtype

    def _validate_input(self, spikes: Tensor, decision_idx: int) -> None:
        if spikes.ndim != 3 or spikes.shape[2] != self.config.n_inputs or spikes.shape[0] == 0:
            raise ValueError(f"spikes must have shape [nonempty batch,time,{self.config.n_inputs}]")
        if not isinstance(decision_idx, int) or not 0 <= decision_idx < spikes.shape[1]:
            raise ValueError("decision_idx must be a valid 0-based step")

    def _drive(self, spikes: Tensor, w_in: Tensor) -> Tensor:
        return spikes.to(device=self.device, dtype=self.dtype).contiguous() @ w_in.T

    def _controls(self, condition: Condition) -> tuple[float, float, float, float]:
        cfg = self.config
        if condition.shuffle_gate and cfg.n_neurons < 2:
            raise ValueError("shuffled gating needs at least two neurons")
        beta = cfg.beta if condition.beta is None else condition.beta
        gamma = cfg.gamma if condition.gamma is None else condition.gamma
        mu_c = cfg.mu_c if condition.mu_c is None else condition.mu_c
        lambda_m = cfg.lambda_m if condition.lambda_m is None else condition.lambda_m
        return beta, gamma, mu_c, lambda_m

    def _neuron_step(self, v: Tensor, a: Tensor, z: Tensor, drive: Tensor,
                     r: Tensor, w_rec: Tensor, beta: float, offset: float,
                     *, autograd: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        base = self.config.theta_b
        a = self._lambda_a * a + z
        v = self._lambda_v * v + z @ w_rec.T + drive - base * z
        theta = base + offset + self.kappa * a
        if beta:
            theta = theta + beta * r
        margin = v - theta
        z = _SurrogateSpike.apply(margin, base) if autograd else (margin >= 0).to(v.dtype)
        return v, a, z, theta, margin

    def _field_step(self, c: Tensor, r: Tensor, z: Tensor, mu_c: float, receptor: str) -> tuple[Tensor, Tensor]:
        if mu_c:
            propagated = c @ self.moore.T
            if mu_c != 1:
                propagated = torch.lerp(c, propagated, mu_c)
        else:
            propagated = c
        c = self._lambda_c * propagated + self.config.alpha * z
        s = c if receptor == "local" else c.mean(dim=1, keepdim=True)
        r = (1 - self._rho) * r + self._rho * (s / (self.config.k + s))
        return c, r

    def _gate(self, r: Tensor, gamma: float, condition: Condition) -> Tensor:
        if condition.constant_gate is not None:
            return torch.full_like(r, condition.constant_gate)
        if not gamma:
            return torch.ones_like(r)
        g = (gamma * r).exp()
        if condition.shuffle_gate:
            return g.index_select(1, self.gate_permutation)
        return g

    def _feedback(self, condition: Condition) -> Tensor:
        if condition.feedback == "off":
            return torch.zeros_like(self.b)
        return self.b if condition.feedback == "sparse" else self.b_dense

    @torch.no_grad()
    def simulate(self, spikes: Tensor, labels: Tensor | None = None, *, decision_idx: int,
                 injection_idx: int | None = None, condition: Condition = Condition(),
                 diagnostics: bool = False) -> SimulationResult:
        """Score at decision_idx; supervised trials must include the full update window.

        Without labels no error, eligibility, teaching or update is computed.
        Diagnostics record every supplied input step; otherwise unused forward
        work after the decision is elided, without changing the update window.
        """
        self._validate_input(spikes, decision_idx)
        batch_size, steps, _ = spikes.shape
        cfg = self.config
        learning = labels is not None
        beta, gamma, mu_c, lambda_m = self._controls(condition)
        if learning:
            if labels.shape != (batch_size,) or labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool):
                raise ValueError("labels must be an integer class tensor with shape [batch]")
            labels = labels.to(device=self.device, dtype=torch.long)
            if injection_idx is None:
                injection_idx = decision_idx
            if (not isinstance(injection_idx, int) or injection_idx < decision_idx
                    or injection_idx + cfg.update_steps > steps):
                raise ValueError("the injection must follow or coincide with the decision and its full window must fit")
            window_end = injection_idx + cfg.update_steps
        else:
            injection_idx = None
            window_end = decision_idx + 1

        active_teaching = (learning and condition.teaching != "off" and condition.feedback != "off"
                           and condition.teaching_scale != 0)
        single_delivery = not active_teaching or condition.teaching == "direct" or lambda_m == 0
        dynamic_gate = active_teaching and gamma != 0 and condition.constant_gate is None
        field_needed = diagnostics or beta != 0 or dynamic_gate
        # Validate the full window above even when most steps contribute zero.
        learning_end = injection_idx + 1 if learning and single_delivery and not diagnostics else window_end
        forward_end = steps if diagnostics else (learning_end if dynamic_gate else decision_idx + 1)
        full_end = max(learning_end, forward_end)
        decision_end = decision_idx + 1
        w_in = self.w_in.masked_fill(~self.m_in, 0)
        # Keep the projection before scoring numerically independent of the
        # supplied tail length (including any matmul kernel selection).
        drive = self._drive(spikes[:, :decision_end], w_in)
        future_drive = self._drive(spikes[:, decision_end:forward_end], w_in) if forward_end > decision_end else None
        w_rec = self.w_rec.masked_fill(~self.m_rec, 0)
        w_out = self.w_out.masked_fill(~self.m_out, 0)
        z = drive.new_zeros((batch_size, cfg.n_neurons))
        v = a = q = c = r = z
        o = drive.new_zeros((batch_size, 2))
        edge_kappa = self.kappa.index_select(0, self.rec_dst) if learning else None
        if learning:
            trace = e = pv = pa = drive.new_zeros((batch_size, self.rec_dst.numel()))
            sum_signal = drive.new_zeros((batch_size, cfg.n_neurons))
            decay_values = [self._lambda_e ** (injection_idx + k - decision_idx) for k in range(cfg.update_steps)]
        logits = epsilon = g_out = decision_trace = decision_q = None
        hist_z, hist_c, hist_r, hist_theta, hist_v = [], [], [], [], []
        hist_m, hist_g = [], []

        for t in range(full_end):
            if t < forward_end:
                prev_z = z
                drive_t = drive[:, t] if t < decision_end else future_drive[:, t - decision_end]
                v, a, z, theta, margin = self._neuron_step(v, a, z, drive_t, r, w_rec, beta, condition.threshold_offset)
                if t <= decision_idx:
                    o = self._lambda_o * o + z @ w_out.T
                    if learning or diagnostics:
                        q = self._lambda_o * q + z
                    if learning:
                        pv = self._lambda_v * pv + prev_z.index_select(1, self.rec_src) - cfg.theta_b * e
                        pa = self._lambda_a * pa + e
                        psi = surrogate_derivative(margin, cfg.theta_b).index_select(1, self.rec_dst)
                        e = psi * (pv - edge_kappa * pa)
                        trace = self._lambda_o * trace + e
                if diagnostics:
                    hist_z.append(z)
                    hist_c.append(c)
                    hist_r.append(r)
                    hist_theta.append(theta)
                    hist_v.append(v)

            if t == decision_idx:
                logits, decision_q = o, q
                if learning:
                    one_hot = torch.zeros_like(logits).scatter_(1, labels[:, None], 1)
                    epsilon = logits.softmax(dim=-1) - one_hot
                    decision_trace = trace
                    g_out = (epsilon[:, :, None] * q[:, None, :]).masked_fill(~self.m_out, 0)
                    if diagnostics or active_teaching:
                        feedback = self._feedback(condition)
                    u = (epsilon @ feedback.T) * condition.teaching_scale if active_teaching else torch.zeros_like(z)

            if learning and injection_idx <= t < learning_end:
                k = t - injection_idx
                if k == 0:
                    m = u
                elif single_delivery:
                    m = torch.zeros_like(u)
                else:
                    m = lambda_m * (m @ self.moore.T if condition.teaching == "diffuse" else m)
                if diagnostics or dynamic_gate:
                    gate = self._gate(r, gamma, condition)
                    sum_signal = sum_signal + (decay_values[k] * m) * gate
                    if diagnostics:
                        hist_m.append(m)
                        hist_g.append(gate)
                else:
                    constant = 1.0 if condition.constant_gate is None else condition.constant_gate
                    sum_signal = sum_signal + (decay_values[k] * constant) * m

            if field_needed and t + 1 < forward_end:
                c, r = self._field_step(c, r, z, mu_c, condition.receptor)

        g_rec = decision_trace * sum_signal.index_select(1, self.rec_dst) if learning else None
        report = None
        if diagnostics:
            z_history = torch.stack(hist_z, dim=1)
            probe = z_history[:, max(0, decision_idx + 1 - self._probe_steps):decision_idx + 1].sum(dim=1)
            report = Diagnostics(
                z_history, torch.stack(hist_c, dim=1), torch.stack(hist_r, dim=1),
                torch.stack(hist_theta, dim=1), torch.stack(hist_v, dim=1), probe, decision_q,
                epsilon, decision_trace, torch.stack(hist_m, dim=1) if learning else None,
                torch.stack(hist_g, dim=1) if learning else None,
                drive.new_tensor(decay_values) if learning else None,
                feedback.ne(0).any(dim=1) if learning else None,
                decision_idx, injection_idx, condition,
            )
        return SimulationResult(logits, g_rec, g_out, report)

    @torch.no_grad()
    def replay_gate(self, result: SimulationResult, condition: Condition | None = None, *,
                    gate: Tensor | None = None) -> Tensor:
        """Replace only the learning gate, holding spikes, teaching, and trace fixed.

        Pass a condition to rebuild endogenous fields from the saved spikes, or
        pass a positive, window-relative gate tensor [B,update_steps,N] directly.
        Neither this method nor simulate changes model weights.
        """
        d = result.diagnostics
        if d is None or d.teaching is None:
            raise ValueError("gate replay requires supervised simulation with diagnostics=True")
        if gate is not None and condition is not None:
            raise ValueError("specify a replay condition or a gate, not both")
        if gate is None and condition is None:
            gate = d.gate
        elif gate is None:
            _, gamma, mu_c, _ = self._controls(condition)
            if condition.constant_gate is not None or not gamma:
                gate = self._gate(d.teaching[:, 0], gamma, condition).unsqueeze(1).expand_as(d.teaching)
            else:
                c = r = torch.zeros_like(d.spikes[:, 0])
                window = []
                for t in range(d.injection_idx + self.config.update_steps):
                    if t >= d.injection_idx:
                        window.append(self._gate(r, gamma, condition))
                    c, r = self._field_step(c, r, d.spikes[:, t], mu_c, condition.receptor)
                gate = torch.stack(window, dim=1)
        if gate.shape != d.teaching.shape:
            raise ValueError("replay gate must have the same shape as the recorded teaching window")
        gate = gate.to(device=self.device, dtype=self.dtype)
        total = (d.teaching * d.trace_decay[None, :, None] * gate).sum(dim=1)
        return d.decision_trace * total.index_select(1, self.rec_dst)

    @torch.no_grad()
    def step(self, result: SimulationResult, lr_rec: float, lr_out: float) -> None:
        """Apply mean trial gradients once, in place; keep feedback and inputs fixed."""
        if result.g_rec is None or result.g_out is None:
            raise ValueError("cannot update from an unlabeled result")
        if (result.g_rec.shape != (result.logits.shape[0], self.rec_dst.numel())
                or result.g_out.shape != (result.logits.shape[0], *self.w_out.shape)):
            raise ValueError("gradient shape incompatible with this model")
        edges = (self.rec_dst, self.rec_src)
        self.w_rec.index_put_(edges, self.w_rec[edges] - lr_rec * result.g_rec.mean(dim=0))
        self.w_out.add_(result.g_out.mean(dim=0), alpha=-lr_out)
        self.w_rec.masked_fill_(~self.m_rec, 0)
        self.w_out.masked_fill_(~self.m_out, 0)

    def bptt_logits(self, spikes: Tensor, *, decision_idx: int, condition: Condition = Condition(),
                    w_rec: Tensor | None = None, w_out: Tensor | None = None) -> Tensor:
        """Differentiable reference for the same hard forward trajectory.

        Supply leaf weights requiring grad to compare the explicit learning rule
        with a full surrogate-gradient BPTT; the endogenous field stays in graph.
        """
        self._validate_input(spikes, decision_idx)
        beta, _, mu_c, _ = self._controls(condition)
        drive = self._drive(spikes[:, :decision_idx + 1], self.w_in.masked_fill(~self.m_in, 0))
        w_rec = (self.w_rec if w_rec is None else w_rec).masked_fill(~self.m_rec, 0)
        w_out = (self.w_out if w_out is None else w_out).masked_fill(~self.m_out, 0)
        c = r = v = a = z = drive.new_zeros((spikes.shape[0], self.config.n_neurons))
        o = drive.new_zeros((spikes.shape[0], 2))
        for t in range(decision_idx + 1):
            v, a, z, _, _ = self._neuron_step(v, a, z, drive[:, t], r, w_rec, beta,
                                             condition.threshold_offset, autograd=True)
            o = self._lambda_o * o + z @ w_out.T
            if beta and t < decision_idx:
                c, r = self._field_step(c, r, z, mu_c, condition.receptor)
        return o
