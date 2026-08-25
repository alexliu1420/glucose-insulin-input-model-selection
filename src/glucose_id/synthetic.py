"""Synthetic inputs and observations with known glucose-model ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .model import InsulinInput, MinimalModelParams, simulate, validate_time_grid

ErrorModel = Literal["none", "additive_gaussian", "lognormal"]

DEFAULT_TRUE_PARAMS = MinimalModelParams(
    SG=0.028,
    p2=0.025,
    p3=1.3e-5,
    G0=280.0,
    Gb=90.0,
    Ib=10.0,
)


@dataclass(frozen=True)
class SyntheticExperiment:
    t: np.ndarray
    insulin: InsulinInput
    glucose_observed: np.ndarray
    glucose_true: np.ndarray
    true_params: MinimalModelParams
    error_model: ErrorModel
    error_scale: float
    seed: int


@dataclass(frozen=True)
class BiexponentialInputParams:
    """Smooth insulin-above-basal pulse parameters with ``kr > kd``."""

    A: float
    kd: float
    kr: float

    def __post_init__(self) -> None:
        for name in ("A", "kd", "kr"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.kr <= self.kd:
            raise ValueError("kr must be greater than kd")

    @property
    def rate_gap(self) -> float:
        return self.kr - self.kd


@dataclass(frozen=True)
class InputInformationExperiment:
    """Paired glucose and insulin observations from one latent input trajectory."""

    t_glucose: np.ndarray
    t_insulin: np.ndarray
    insulin: InsulinInput
    glucose_true: np.ndarray
    glucose_observed: np.ndarray
    insulin_true: np.ndarray
    insulin_observed: np.ndarray
    true_params: MinimalModelParams
    input_params: BiexponentialInputParams
    glucose_error_scale: float
    insulin_error_scale: float
    seed: int


@dataclass(frozen=True)
class MeasuredInputExperiment:
    """Paired observations for an arbitrary declared exogenous insulin trajectory."""

    t_glucose: np.ndarray
    t_insulin: np.ndarray
    insulin: InsulinInput
    glucose_true: np.ndarray
    glucose_observed: np.ndarray
    insulin_true: np.ndarray
    insulin_observed: np.ndarray
    true_params: MinimalModelParams
    glucose_error_scale: float
    insulin_error_scale: float
    seed: int


@dataclass(frozen=True)
class GammaInsulinInput:
    """Causal gamma-shaped above-basal pulse normalized to its declared peak."""

    Ib: float
    amplitude: float
    t_peak: float
    power: float

    def __post_init__(self) -> None:
        for name in ("amplitude", "t_peak", "power"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.Ib) or self.Ib < 0:
            raise ValueError("Ib must be finite and non-negative")
        if self.power < 1.0:
            raise ValueError("power must be at least one")

    def __call__(self, time: float) -> float:
        causal_time = max(float(time), 0.0)
        if causal_time == 0.0:
            return float(self.Ib)
        normalized_time = causal_time / self.t_peak
        pulse = normalized_time**self.power * np.exp(
            self.power * (1.0 - normalized_time)
        )
        return float(self.Ib + self.amplitude * pulse)


@dataclass(frozen=True)
class BiphasicGammaInsulinInput:
    """Causal sum of fast and delayed gamma-shaped insulin pulses."""

    Ib: float
    amplitude: float
    first_t_peak: float
    second_delay: float
    second_t_peak: float
    second_amplitude_fraction: float
    power: float

    def __post_init__(self) -> None:
        for name in (
            "amplitude",
            "first_t_peak",
            "second_delay",
            "second_t_peak",
            "second_amplitude_fraction",
            "power",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.Ib) or self.Ib < 0:
            raise ValueError("Ib must be finite and non-negative")
        if self.power < 1.0:
            raise ValueError("power must be at least one")

    @property
    def breakpoints(self) -> np.ndarray:
        return np.asarray([self.second_delay])

    def _normalized_pulse(self, time: float, t_peak: float) -> float:
        if time <= 0.0:
            return 0.0
        normalized_time = time / t_peak
        return float(
            normalized_time**self.power
            * np.exp(self.power * (1.0 - normalized_time))
        )

    def __call__(self, time: float) -> float:
        causal_time = max(float(time), 0.0)
        first = self._normalized_pulse(causal_time, self.first_t_peak)
        second = self._normalized_pulse(
            causal_time - self.second_delay, self.second_t_peak
        )
        return float(
            self.Ib
            + self.amplitude
            * (first + self.second_amplitude_fraction * second)
        )


@dataclass(frozen=True)
class LogGaussianInsulinInput:
    """Causal pulse that is Gaussian in log time and normalized at ``t_peak``."""

    Ib: float
    amplitude: float
    t_peak: float
    log_width: float

    def __post_init__(self) -> None:
        for name in ("amplitude", "t_peak", "log_width"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.Ib) or self.Ib < 0:
            raise ValueError("Ib must be finite and non-negative")

    @staticmethod
    def _pulse(time: float, t_peak: float, log_width: float) -> float:
        if time <= 0.0:
            return 0.0
        return float(
            np.exp(-0.5 * (np.log(time / t_peak) / log_width) ** 2)
        )

    def __call__(self, time: float) -> float:
        causal_time = max(float(time), 0.0)
        return float(
            self.Ib
            + self.amplitude
            * self._pulse(causal_time, self.t_peak, self.log_width)
        )


@dataclass(frozen=True)
class DelayedTwoLogGaussianInsulinInput:
    """Causal sum of two scaled log-Gaussian pulses from a distinct shape family."""

    Ib: float
    amplitude: float
    time_scale: float
    first_peak: float
    first_log_width: float
    second_delay: float
    second_peak: float
    second_log_width: float
    second_amplitude_fraction: float

    def __post_init__(self) -> None:
        for name in (
            "amplitude",
            "time_scale",
            "first_peak",
            "first_log_width",
            "second_delay",
            "second_peak",
            "second_log_width",
            "second_amplitude_fraction",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.Ib) or self.Ib < 0:
            raise ValueError("Ib must be finite and non-negative")

    @property
    def breakpoints(self) -> np.ndarray:
        return np.asarray([self.time_scale * self.second_delay])

    def __call__(self, time: float) -> float:
        causal_time = max(float(time), 0.0) / self.time_scale
        first = LogGaussianInsulinInput._pulse(
            causal_time, self.first_peak, self.first_log_width
        )
        second = LogGaussianInsulinInput._pulse(
            causal_time - self.second_delay,
            self.second_peak,
            self.second_log_width,
        )
        return float(
            self.Ib
            + self.amplitude
            * (first + self.second_amplitude_fraction * second)
        )


@dataclass(frozen=True)
class SampledInsulinInput:
    """Piecewise-linear input carrying its knots for segmented ODE integration."""

    time: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        time = validate_time_grid(self.time).copy()
        values = np.asarray(self.values, dtype=float).copy()
        if values.shape != time.shape:
            raise ValueError("insulin samples must have the same shape as time")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("insulin samples must be finite and non-negative")
        time.setflags(write=False)
        values.setflags(write=False)
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "values", values)

    @property
    def breakpoints(self) -> np.ndarray:
        """Interior derivative-discontinuity locations used by the ODE solver."""

        return self.time[1:-1]

    def __call__(self, query_time: float) -> float:
        query = float(query_time)
        if query < self.time[0]:
            slope = (self.values[1] - self.values[0]) / (self.time[1] - self.time[0])
            return float(self.values[0] + slope * (query - self.time[0]))
        if query > self.time[-1]:
            slope = (self.values[-1] - self.values[-2]) / (
                self.time[-1] - self.time[-2]
            )
            return float(self.values[-1] + slope * (query - self.time[-1]))
        return float(np.interp(query, self.time, self.values))


def single_bolus_insulin(
    Ib: float,
    *,
    peak: float = 60.0,
    t_peak: float = 5.0,
    decay: float = 0.05,
) -> InsulinInput:
    """Smooth IVGTT-like insulin input: linear rise followed by exponential decay."""

    for name, value in {"Ib": Ib, "peak": peak, "t_peak": t_peak, "decay": decay}.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if t_peak <= 0 or decay <= 0:
        raise ValueError("t_peak and decay must be positive")

    def insulin(time: float) -> float:
        if time < t_peak:
            return float(Ib + peak * max(time, 0.0) / t_peak)
        return float(Ib + peak * np.exp(-decay * (time - t_peak)))

    return insulin


def biexponential_insulin(Ib: float, input_params: BiexponentialInputParams) -> InsulinInput:
    """Return a smooth causal bi-exponential insulin trajectory."""

    if not np.isfinite(Ib) or Ib < 0:
        raise ValueError("Ib must be finite and non-negative")

    def insulin(time: float) -> float:
        causal_time = max(float(time), 0.0)
        above_basal = input_params.A * (
            np.exp(-input_params.kd * causal_time)
            - np.exp(-input_params.kr * causal_time)
        )
        return float(Ib + above_basal)

    return insulin


def two_pulse_biexponential_insulin(
    Ib: float,
    input_params: BiexponentialInputParams,
    *,
    second_pulse_time: float,
    second_pulse_amplitude_fraction: float,
) -> InsulinInput:
    """Return the held-out sum of two causal bi-exponential pulses."""

    if not np.isfinite(second_pulse_time) or second_pulse_time <= 0:
        raise ValueError("second_pulse_time must be finite and positive")
    if (
        not np.isfinite(second_pulse_amplitude_fraction)
        or second_pulse_amplitude_fraction <= 0
    ):
        raise ValueError("second_pulse_amplitude_fraction must be finite and positive")
    first = biexponential_insulin(0.0, input_params)

    def insulin(time: float) -> float:
        second_time = float(time) - second_pulse_time
        second = first(second_time) if second_time >= 0 else 0.0
        return float(Ib + first(time) + second_pulse_amplitude_fraction * second)

    return insulin


def make_input_information_experiment(
    true_params: MinimalModelParams,
    input_params: BiexponentialInputParams,
    *,
    t_insulin: Sequence[float],
    t_end: float = 180.0,
    glucose_dt: float = 4.0,
    glucose_error_scale: float = 0.01,
    insulin_error_scale: float = 0.05,
    seed: int = 0,
) -> InputInformationExperiment:
    """Generate paired lognormal observations while retaining the latent exact input."""

    insulin = biexponential_insulin(true_params.Ib, input_params)
    experiment = make_measured_input_experiment(
        true_params,
        insulin,
        t_insulin=t_insulin,
        t_end=t_end,
        glucose_dt=glucose_dt,
        glucose_error_scale=glucose_error_scale,
        insulin_error_scale=insulin_error_scale,
        seed=seed,
    )
    return InputInformationExperiment(
        t_glucose=experiment.t_glucose,
        t_insulin=experiment.t_insulin,
        insulin=experiment.insulin,
        glucose_true=experiment.glucose_true,
        glucose_observed=experiment.glucose_observed,
        insulin_true=experiment.insulin_true,
        insulin_observed=experiment.insulin_observed,
        true_params=experiment.true_params,
        input_params=input_params,
        glucose_error_scale=experiment.glucose_error_scale,
        insulin_error_scale=experiment.insulin_error_scale,
        seed=experiment.seed,
    )


def make_measured_input_experiment(
    true_params: MinimalModelParams,
    insulin: InsulinInput,
    *,
    t_insulin: Sequence[float],
    t_end: float = 180.0,
    glucose_dt: float = 4.0,
    glucose_error_scale: float = 0.01,
    insulin_error_scale: float = 0.05,
    seed: int = 0,
) -> MeasuredInputExperiment:
    """Generate paired lognormal observations for any fixed insulin input."""

    if not np.isfinite(t_end) or not np.isfinite(glucose_dt) or t_end <= 0 or glucose_dt <= 0:
        raise ValueError("t_end and glucose_dt must be finite and positive")
    if not np.isfinite(glucose_error_scale) or glucose_error_scale <= 0:
        raise ValueError("glucose_error_scale must be finite and positive")
    if not np.isfinite(insulin_error_scale) or insulin_error_scale < 0:
        raise ValueError("insulin_error_scale must be finite and non-negative")
    insulin_times = validate_time_grid(t_insulin)
    if insulin_times[0] != 0.0 or insulin_times[-1] != t_end:
        raise ValueError("insulin sample times must span exactly from zero to t_end")

    time = np.arange(0.0, t_end + 0.5 * glucose_dt, glucose_dt, dtype=float)
    glucose_true = simulate(true_params, time, insulin)
    insulin_true = np.asarray([insulin(value) for value in insulin_times])
    if np.any(~np.isfinite(insulin_true)) or np.any(insulin_true <= 0):
        raise ValueError("insulin input must be finite and positive at every sample time")
    rng = np.random.default_rng(seed)
    glucose_observed = glucose_true * np.exp(
        glucose_error_scale * rng.standard_normal(glucose_true.size)
    )
    if insulin_error_scale == 0.0:
        insulin_observed = insulin_true.copy()
    else:
        insulin_observed = insulin_true * np.exp(
            insulin_error_scale * rng.standard_normal(insulin_true.size)
        )
    return MeasuredInputExperiment(
        t_glucose=time,
        t_insulin=insulin_times,
        insulin=insulin,
        glucose_true=glucose_true,
        glucose_observed=glucose_observed,
        insulin_true=insulin_true,
        insulin_observed=insulin_observed,
        true_params=true_params,
        glucose_error_scale=glucose_error_scale,
        insulin_error_scale=insulin_error_scale,
        seed=seed,
    )


def make_synthetic(
    true_params: MinimalModelParams = DEFAULT_TRUE_PARAMS,
    *,
    t_end: float = 180.0,
    dt: float = 2.0,
    error_model: ErrorModel = "lognormal",
    error_scale: float = 0.02,
    insulin: InsulinInput | None = None,
    seed: int = 0,
) -> SyntheticExperiment:
    """Generate one experiment with an observation model matched by the estimator."""

    if not np.isfinite(t_end) or not np.isfinite(dt) or t_end <= 0 or dt <= 0:
        raise ValueError("t_end and dt must be finite and positive")
    if not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("error_scale must be finite and non-negative")
    if error_model not in ("none", "additive_gaussian", "lognormal"):
        raise ValueError(f"unsupported error model: {error_model}")
    if error_model != "none" and error_scale == 0:
        raise ValueError("a noisy error model requires positive error_scale")

    time = np.arange(0.0, t_end + 0.5 * dt, dt, dtype=float)
    insulin_input = insulin or single_bolus_insulin(true_params.Ib)
    glucose_true = simulate(true_params, time, insulin_input)
    rng = np.random.default_rng(seed)

    if error_model == "none":
        glucose_observed = glucose_true.copy()
    elif error_model == "additive_gaussian":
        glucose_observed = glucose_true + error_scale * rng.standard_normal(glucose_true.size)
    else:
        glucose_observed = glucose_true * np.exp(
            error_scale * rng.standard_normal(glucose_true.size)
        )

    return SyntheticExperiment(
        t=time,
        insulin=insulin_input,
        glucose_observed=glucose_observed,
        glucose_true=glucose_true,
        true_params=true_params,
        error_model=error_model,
        error_scale=error_scale,
        seed=seed,
    )


def insulin_from_samples(t_samples: Sequence[float], values: Sequence[float]) -> InsulinInput:
    """Create a linear insulin input from measured samples after validating them."""

    time = validate_time_grid(t_samples)
    insulin_values = np.asarray(values, dtype=float)
    if insulin_values.shape != time.shape:
        raise ValueError("insulin samples must have the same shape as t_samples")
    if not np.all(np.isfinite(insulin_values)) or np.any(insulin_values < 0):
        raise ValueError("insulin samples must be finite and non-negative")
    return SampledInsulinInput(time=time, values=insulin_values)
