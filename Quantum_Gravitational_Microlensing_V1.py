# Quantum_Gravitational_Microlensing 



# ================================================================
# Quantum_Gravitational_Microlensing_V1.py
# ================================================================
#
# Quantum Gravitational Microlensing
# Point Mass Lens
# Two Image Interference
# Adaptive Einstein Crossing Time
# Quantum Duration Memory
# Coherent Seven-Body Optical Paths
# Exact Complex Partition Function
# Exact Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FILES
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ================================================================
# CONFIGURATION
# ================================================================

N = 39
K = 7

MAX_RUN = 4

TOTAL_COMBINATIONS = math.comb(N, K)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

ADDRESS_QUBITS = 6
DURATION_QUBITS = 1
PATH_QUBITS = 1
MODEL_QUBITS = 2

TOTAL_QUBITS = 10

ADDRESS_DIMENSION = 64
MODEL_DIMENSION = 4
DURATION_DIMENSION = 2
PATH_DIMENSION = 2

STATE_DIMENSION = 1 << TOTAL_QUBITS

EPS = 1.0e-14

BATCH_SIZE = 192
MAP_BLOCK_SIZE = 128

DETAILS = False
RUN_INTERNAL_CHECKS = True

SEPARATOR = "=" * 66

DURATION_SCALE = np.array(
    [0.62, 1.65],
    dtype=np.float64
)

SITE_INDEX = np.arange(
    N,
    dtype=np.int64
)


# ================================================================
# PHYSICAL AND PREDICTIVE PARAMETERS
# ================================================================

@dataclass(frozen=True)
class LensParameters:

    frequency: float
    minimum_impact: float
    width: float
    intensity: float
    coherence: float
    measurement: float


PARAMETERS = (
    LensParameters(
        frequency=1.50,
        minimum_impact=0.95,
        width=0.65,
        intensity=0.18,
        coherence=0.30,
        measurement=0.18
    ),
    LensParameters(
        frequency=2.75,
        minimum_impact=0.80,
        width=0.85,
        intensity=0.24,
        coherence=0.45,
        measurement=0.25
    ),
    LensParameters(
        frequency=4.50,
        minimum_impact=0.70,
        width=1.10,
        intensity=0.30,
        coherence=0.60,
        measurement=0.32
    ),
    LensParameters(
        frequency=7.25,
        minimum_impact=0.60,
        width=1.35,
        intensity=0.36,
        coherence=0.75,
        measurement=0.40
    ),
)


@dataclass
class Result:

    path: Path
    validation_nll: float
    test_nll: float
    parameters: LensParameters
    numbers: tuple
    first_path: np.ndarray
    second_path: np.ndarray
    log_partition: float
    map_log_probability: float
    history_size: int
    visited: int


# ================================================================
# BASIC UTILITIES
# ================================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def check_finite(values, name):

    require(
        np.all(np.isfinite(values)),
        f"Neispravne numericke vrednosti: {name}"
    )


def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


def longest_run(numbers):

    previous = None

    current = 0
    maximum = 0

    for number in numbers:

        if (
            previous is not None
            and number == previous + 1
        ):

            current += 1

        else:

            current = 1

        maximum = max(
            maximum,
            current
        )

        previous = number

    return maximum


def validate_next(numbers):

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1 and max(numbers) <= N,
        "NEXT je van dozvoljenog opsega."
    )

    require(
        tuple(sorted(numbers)) == tuple(numbers),
        "NEXT nije sortiran."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# CSV INPUT
# ================================================================

def read_csv(path):

    require(
        path.is_file(),
        f"CSV nije pronadjen: {path}"
    )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as source:

        for line_number, line in enumerate(source, start=1):

            line = line.strip()

            if not line:
                continue

            line = line.replace(",", " ")
            line = line.replace(";", " ")
            line = line.replace("|", " ")
            line = line.replace("\t", " ")

            fields = line.split()

            require(
                len(fields) == K,
                (
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )
            )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            require(
                len(set(numbers)) == K,
                f"{path.name}, red {line_number}: duplikati."
            )

            require(
                min(numbers) >= 1 and max(numbers) <= N,
                f"{path.name}, red {line_number}: opseg."
            )

            rows.append(
                tuple(sorted(numbers))
            )

    require(
        len(rows) >= 100,
        f"Nedovoljno istorijskih kola: {path.name}"
    )

    return np.asarray(
        rows,
        dtype=np.int64
    )


def occupancy_history(draws):

    history = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    history[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1.0

    require(
        np.all(history.sum(axis=1) == K),
        "Neispravna istorijska reprezentacija."
    )

    return history


# ================================================================
# POINT MASS GRAVITATIONAL MICROLENSING
# ================================================================
#
# Dimensionless source-lens separation:
#
# u(t)^2 = u0^2 + ((t-t0)/tE)^2
#
# Total point-lens magnification:
#
# A(u) = (u^2 + 2) / (u * sqrt(u^2 + 4))
#
# Absolute image magnifications:
#
# mu_plus  = (A + 1) / 2
# mu_minus = (A - 1) / 2
#
# Dimensionless time delay:
#
# Delta =
# 0.5*u*sqrt(u^2+4) + 2*asinh(u/2)
#
# Image phase difference:
#
# phi = frequency * Delta - pi/2
#
# The temporal coordinates are adapted to lottery history.
# ================================================================

def point_lens(u):

    u = np.asarray(
        u,
        dtype=np.float64
    )

    require(
        np.all(u > 0.0),
        "Impact parametar mora biti pozitivan."
    )

    root = np.sqrt(
        u * u + 4.0
    )

    # Numerically stable evaluation of A(u)-1.

    excess = (
        4.0
        / (
            u
            * root
            * (
                u * u + 2.0
                + u * root
            )
        )
    )

    mu_minus = 0.5 * excess

    mu_plus = 1.0 + mu_minus

    delay = (
        0.5 * u * root
        + 2.0 * np.arcsinh(
            0.5 * u
        )
    )

    check_finite(
        mu_plus,
        "primarna slika"
    )

    check_finite(
        mu_minus,
        "sekundarna slika"
    )

    check_finite(
        delay,
        "fazno kasnjenje"
    )

    return (
        mu_plus,
        mu_minus,
        delay
    )


# ================================================================
# CAUSAL EINSTEIN CROSSING MEMORY
# ================================================================
#
# Each number keeps its own event clock.
#
# Completed recurrence intervals update their mean and
# dispersion with an online Welford recurrence.
#
# Incomplete intervals enter through their current age.
#
# No future recurrence is used to construct an earlier lens.
# ================================================================

class EinsteinClock:

    def __init__(self):

        self.time = -1

        self.last = np.full(
            N,
            -1,
            dtype=np.int64
        )

        self.count = np.zeros(
            N,
            dtype=np.int64
        )

        self.mean = np.zeros(
            N,
            dtype=np.float64
        )

        self.m2 = np.zeros(
            N,
            dtype=np.float64
        )

        self.last_interval = np.zeros(
            N,
            dtype=np.float64
        )

        self.global_count = 0

        self.global_sum = 0.0
        self.global_square_sum = 0.0

    def observe(self, occupation):

        self.time += 1

        active = np.flatnonzero(
            occupation > 0.5
        )

        known = active[
            self.last[active] >= 0
        ]

        if len(known):

            intervals = (
                self.time
                - self.last[known]
            ).astype(np.float64)

            self.count[known] += 1

            delta = (
                intervals
                - self.mean[known]
            )

            self.mean[known] += (
                delta
                / self.count[known]
            )

            delta_after = (
                intervals
                - self.mean[known]
            )

            self.m2[known] += (
                delta * delta_after
            )

            self.last_interval[known] = intervals

            self.global_count += len(known)

            self.global_sum += float(
                intervals.sum()
            )

            self.global_square_sum += float(
                np.sum(intervals * intervals)
            )

        self.last[active] = self.time

    def coordinates(self):

        # The next prediction concerns time + 1.

        age = np.where(
            self.last >= 0,
            self.time + 1 - self.last,
            self.time + 2
        ).astype(np.float64)

        if self.global_count > 0:

            pooled_mean = (
                self.global_sum
                / self.global_count
            )

            pooled_variance = max(
                self.global_square_sum
                / self.global_count
                - pooled_mean * pooled_mean,
                0.0
            )

        else:

            pooled_mean = 1.0

            pooled_variance = 1.0

        reliability = (
            self.count
            / (self.count + 3.0)
        )

        local_mean = (
            reliability * self.mean
            + (1.0 - reliability)
            * pooled_mean
        )

        local_variance = np.divide(
            self.m2,
            np.maximum(
                self.count - 1,
                1
            ),
            out=np.zeros_like(self.m2),
            where=self.count >= 2
        )

        variance = (
            reliability * local_variance
            + (1.0 - reliability)
            * pooled_variance
        )

        variance = np.maximum(
            variance,
            0.0
        )

        recent_interval = np.where(
            self.count > 0,
            self.last_interval,
            local_mean
        )

        peak = (
            0.75 * local_mean
            + 0.25 * recent_interval
        )

        crossing_time = np.sqrt(
            1.0
            + 0.25 * local_mean * local_mean
            + variance
        )

        irregularity = (
            np.sqrt(variance)
            / np.maximum(
                local_mean,
                1.0
            )
        )

        impact_adjustment = (
            1.0
            + 0.35 * np.tanh(irregularity)
        )

        displacement = (
            age - peak
        )

        check_finite(
            displacement,
            "polozaj mikrolece"
        )

        check_finite(
            crossing_time,
            "Einstein vreme"
        )

        return (
            displacement,
            crossing_time,
            impact_adjustment
        )


# ================================================================
# QISKIT OPTICAL CIRCUITS
# ================================================================
#
# Qubit 0       : optical path
# Qubit 1       : duration
# Qubits 2..7   : number address
# Qubits 8..9   : lens parameter sector
#
# All four parameter sectors evolve simultaneously.
# ================================================================

def build_path_circuit():

    circuit = QuantumCircuit(
        1,
        name="ImageInterference"
    )

    circuit.h(0)

    return circuit


def build_duration_circuit():

    circuit = QuantumCircuit(
        1,
        name="DurationInterference"
    )

    circuit.h(0)

    return circuit


PATH_CIRCUIT = build_path_circuit()

DURATION_CIRCUIT = build_duration_circuit()


# ================================================================
# QUANTUM MICROLENSING MEMORY
# ================================================================

class QuantumMicrolensing:

    def __init__(self):

        self.clock = EinsteinClock()

        self.frequency = np.array(
            [
                parameter.frequency
                for parameter in PARAMETERS
            ],
            dtype=np.float64
        )[:, None, None]

        self.minimum_impact = np.array(
            [
                parameter.minimum_impact
                for parameter in PARAMETERS
            ],
            dtype=np.float64
        )[:, None, None]

        self.width = np.array(
            [
                parameter.width
                for parameter in PARAMETERS
            ],
            dtype=np.float64
        )[:, None, None]

        self.intensity = np.array(
            [
                parameter.intensity
                for parameter in PARAMETERS
            ],
            dtype=np.float64
        )[:, None, None]

        self.measurement = np.array(
            [
                parameter.measurement
                for parameter in PARAMETERS
            ],
            dtype=np.float64
        )[:, None, None]

        # Equal coherent preparation of the two duration modes.
        # Historical observations subsequently modify both modes.

        self.duration_log_mass = np.zeros(
            (
                MODEL_DIMENSION,
                N,
                DURATION_DIMENSION
            ),
            dtype=np.float64
        )

        self.duration_log_mass -= math.log(2.0)

        self.pending_hit_probability = None

        self.steps = 0

    def duration_amplitudes(self):

        amplitudes = np.exp(
            0.5 * self.duration_log_mass
        )

        norm = np.sqrt(
            np.sum(
                amplitudes * amplitudes,
                axis=2,
                keepdims=True
            )
        )

        require(
            np.all(norm > EPS),
            "Nulta norma memorije trajanja."
        )

        return (
            amplitudes / norm
        )

    def lens_coordinates(self):

        displacement, crossing, adjustment = (
            self.clock.coordinates()
        )

        duration = (
            self.width
            * crossing[None, :, None]
            * DURATION_SCALE[None, None, :]
        )

        impact = (
            self.minimum_impact
            * adjustment[None, :, None]
        )

        offset = (
            displacement[None, :, None]
            / np.maximum(
                duration,
                EPS
            )
        )

        u = np.sqrt(
            impact * impact
            + offset * offset
        )

        return u

    def image_amplitudes(self):

        u = self.lens_coordinates()

        mu_plus, mu_minus, delay = point_lens(
            u
        )

        # Blend the magnification excess with the learned
        # temporal geometry while retaining both image paths.

        primary_intensity = (
            1.0
            + self.intensity
            * (mu_plus - 1.0)
        )

        secondary_intensity = (
            self.intensity
            * mu_minus
        )

        phase = (
            self.frequency * delay
            - 0.5 * np.pi
        )

        phase = np.remainder(
            phase + np.pi,
            2.0 * np.pi
        ) - np.pi

        first = np.sqrt(
            primary_intensity
        ).astype(np.complex128)

        second = (
            np.sqrt(secondary_intensity)
            * np.exp(1j * phase)
        )

        check_finite(
            first,
            "primarna amplituda"
        )

        check_finite(
            second,
            "sekundarna amplituda"
        )

        return first, second

    def predict(self):

        require(
            self.clock.time >= 0,
            "Kvantna memorija nema istorijski ulaz."
        )

        first, second = self.image_amplitudes()

        duration = self.duration_amplitudes()

        register = np.zeros(
            (
                MODEL_DIMENSION,
                ADDRESS_DIMENSION,
                DURATION_DIMENSION,
                PATH_DIMENSION
            ),
            dtype=np.complex128
        )

        register[:, :N, :, 0] = (
            first * duration
        )

        register[:, :N, :, 1] = (
            second * duration
        )

        norm = np.linalg.norm(
            register.reshape(-1)
        )

        require(
            norm > EPS,
            "Nulta opticka amplituda."
        )

        state = Statevector(
            register.reshape(-1) / norm
        )

        # First Qiskit interference.
        # The two gravitational images interfere.

        after_path = state.evolve(
            PATH_CIRCUIT,
            qargs=[0]
        )

        path_data = (
            np.asarray(after_path.data)
            .reshape(
                MODEL_DIMENSION,
                ADDRESS_DIMENSION,
                DURATION_DIMENSION,
                PATH_DIMENSION
            )
        )

        path_data = (
            path_data[:, :N, :, :]
            * norm
        )

        bright = np.abs(
            path_data[:, :, :, 0]
        ) ** 2

        dark = np.abs(
            path_data[:, :, :, 1]
        ) ** 2

        path_total = (
            bright + dark
        )

        # The duration amplitude is common to the two paths.
        # Remove that factor analytically when a duration has
        # become too small for stable division.

        direct_total = (
            np.abs(first) ** 2
            + np.abs(second) ** 2
        )

        direct_contrast = (
            2.0
            * np.real(
                first * np.conjugate(second)
            )
            / np.maximum(
                direct_total,
                EPS
            )
        )

        contrast = np.divide(
            bright - dark,
            path_total,
            out=direct_contrast.copy(),
            where=path_total > EPS
        )

        require(
            np.max(
                np.abs(contrast)
            ) <= 1.0 + 1.0e-10,
            "Neispravan interferencioni kontrast."
        )

        # Weak observation probability for duration learning.
        # K/N is the fixed average inclusion rate implied by
        # the exact cardinality of the observed draws.

        hit_probability = (
            (K / N)
            * (
                1.0
                + self.measurement * contrast
            )
        )

        require(
            np.all(hit_probability > 0.0)
            and np.all(hit_probability < 1.0),
            "Neispravna verovatnoca slabog merenja."
        )

        self.pending_hit_probability = (
            hit_probability
        )

        # Second Qiskit interference.
        # Coherently recombine both possible lens durations.

        after_duration = after_path.evolve(
            DURATION_CIRCUIT,
            qargs=[1]
        )

        output = (
            np.asarray(after_duration.data)
            .reshape(
                MODEL_DIMENSION,
                ADDRESS_DIMENSION,
                DURATION_DIMENSION,
                PATH_DIMENSION
            )
        )

        if self.steps % 128 == 0:

            total_norm = np.sum(
                np.abs(output) ** 2
            )

            require(
                np.isclose(
                    total_norm,
                    1.0,
                    atol=2.0e-11
                ),
                "Qiskit stanje nije normalizovano."
            )

            inactive = np.sum(
                np.abs(output[:, N:, :, :]) ** 2
            )

            require(
                inactive < 1.0e-12,
                "Aktivirana je nepostojeca adresa."
            )

        # Duration port zero implements coherent erasure
        # of the short/long duration label.

        selected = (
            output[:, :N, 0, :]
            * norm
        )

        # Remove only the common duration reference amplitude.
        # This preserves the learned image interference and
        # prevents duration concentration from acting as an
        # unrelated multiplicative selection penalty.

        reference = (
            duration.sum(axis=2)
            / np.sqrt(2.0)
        )

        require(
            np.all(reference > EPS),
            "Nulta referentna amplituda."
        )

        first_output = (
            np.sqrt(2.0)
            * selected[:, :, 0]
            / reference
        )

        second_output = (
            np.sqrt(2.0)
            * selected[:, :, 1]
            / reference
        )

        check_finite(
            first_output,
            "prvi prediktivni opticki kanal"
        )

        check_finite(
            second_output,
            "drugi prediktivni opticki kanal"
        )

        require(
            np.all(np.abs(first_output) > EPS)
            and np.all(np.abs(second_output) > EPS),
            "Nulta prediktivna opticka amplituda."
        )

        self.steps += 1

        return (
            first_output.copy(),
            second_output.copy()
        )

    def observe(self, occupation):

        occupation = np.asarray(
            occupation,
            dtype=np.float64
        )

        require(
            occupation.shape == (N,),
            "Neispravna dimenzija poznatog kola."
        )

        if self.pending_hit_probability is not None:

            hit_probability = (
                self.pending_hit_probability
            )

            likelihood = np.where(
                occupation[None, :, None] > 0.5,
                hit_probability,
                1.0 - hit_probability
            )

            # Conditional quantum measurement.
            #
            # Amplitudes are multiplied by sqrt(likelihood).
            # Log masses are updated for numerical stability.

            posterior = (
                self.duration_log_mass
                + np.log(likelihood)
            )

            normalizer = np.logaddexp(
                posterior[:, :, 0],
                posterior[:, :, 1]
            )

            posterior -= normalizer[:, :, None]

            check_finite(
                posterior,
                "posterior trajanja"
            )

            self.duration_log_mass = posterior

            self.pending_hit_probability = None

        self.clock.observe(
            occupation
        )


# ================================================================
# EXACT TWO-PATH JOINT DISTRIBUTION
# ================================================================
#
# For a seven-element subset S:
#
# A(S) = product of first optical amplitudes
#
# B(S) = product of second optical amplitudes
#
# Joint mass:
#
# |A(S)|^2 + |B(S)|^2
# + 2*coherence*Re(A(S)*conjugate(B(S)))
#
# With 0 <= coherence < 1 this mass is positive.
#
# The two complete optical histories interfere at the level
# of the entire selected combination.
# ================================================================

def optical_mass(first, second, coherence):

    first_energy = np.abs(
        first
    ) ** 2

    second_energy = np.abs(
        second
    ) ** 2

    interference = (
        2.0
        * coherence
        * np.real(
            first * np.conjugate(second)
        )
    )

    return (
        first_energy
        + second_energy
        + interference
    )


def configuration_mass(
    first,
    second,
    coherence,
    numbers
):

    indices = (
        np.asarray(numbers, dtype=np.int64)
        - 1
    )

    a = np.prod(
        first[indices]
    )

    b = np.prod(
        second[indices]
    )

    return float(
        optical_mass(
            a,
            b,
            coherence
        )
    )


# ================================================================
# EXACT COMPLEX ELEMENTARY SYMMETRIC POLYNOMIAL
# ================================================================
#
# e_k(x1,...,xn) equals the sum of all k-fold products.
#
# Update:
#
# e_j <- e_j + x_i * e_(j-1)
#
# The same formula applies to real and complex inputs.
# ================================================================

def elementary_symmetric(values, cardinality):

    values = np.asarray(values)

    require(
        values.ndim >= 1,
        "Nedostaje dimenzija elemenata."
    )

    sites = values.shape[-1]

    require(
        0 <= cardinality <= sites,
        "Neispravan kardinalitet polinoma."
    )

    shape = (
        values.shape[:-1]
        + (cardinality + 1,)
    )

    dtype = np.result_type(
        values.dtype,
        np.float64
    )

    coefficients = np.zeros(
        shape,
        dtype=dtype
    )

    coefficients[..., 0] = 1.0

    for site in range(sites):

        maximum = min(
            site + 1,
            cardinality
        )

        factor = values[..., site]

        # Descending updates prevent repeated use of a site.

        for degree in range(
            maximum,
            0,
            -1
        ):

            coefficients[..., degree] += (
                factor
                * coefficients[..., degree - 1]
            )

    return coefficients[..., cardinality]


def exact_partition(
    first,
    second,
    coherence,
    cardinality=K
):

    first = np.asarray(
        first,
        dtype=np.complex128
    )

    second = np.asarray(
        second,
        dtype=np.complex128
    )

    require(
        first.shape == second.shape,
        "Opticki kanali imaju razlicite dimenzije."
    )

    coherence = np.asarray(
        coherence,
        dtype=np.float64
    )

    require(
        np.all(coherence >= 0.0)
        and np.all(coherence < 1.0),
        "Koherencija mora biti u intervalu [0,1)."
    )

    first_energy = np.abs(first) ** 2

    second_energy = np.abs(second) ** 2

    cross = (
        first * np.conjugate(second)
    )

    first_partition = elementary_symmetric(
        first_energy,
        cardinality
    )

    second_partition = elementary_symmetric(
        second_energy,
        cardinality
    )

    cross_partition = elementary_symmetric(
        cross,
        cardinality
    )

    partition = (
        first_partition
        + second_partition
        + 2.0
        * coherence
        * cross_partition.real
    )

    check_finite(
        partition,
        "particiona funkcija"
    )

    require(
        np.all(partition > 0.0),
        "Particiona funkcija nije pozitivna."
    )

    return partition


# ================================================================
# EXACT HISTORICAL LIKELIHOOD
# ================================================================

def batch_nll(
    first,
    second,
    targets,
    coherence
):

    first = np.asarray(
        first,
        dtype=np.complex128
    )

    second = np.asarray(
        second,
        dtype=np.complex128
    )

    targets = np.asarray(
        targets,
        dtype=np.int64
    )

    require(
        first.ndim == 3,
        "Pogresna dimenzija istorijskih amplituda."
    )

    batch, models, sites = first.shape

    require(
        targets.shape == (batch, K),
        "Pogresna dimenzija istorijskih ciljeva."
    )

    require(
        second.shape == first.shape,
        "Nejednake dimenzije istorijskih kanala."
    )

    selected_indices = np.broadcast_to(
        targets[:, None, :],
        (batch, models, K)
    )

    first_selected = np.take_along_axis(
        first,
        selected_indices,
        axis=2
    )

    second_selected = np.take_along_axis(
        second,
        selected_indices,
        axis=2
    )

    a = np.prod(
        first_selected,
        axis=2
    )

    b = np.prod(
        second_selected,
        axis=2
    )

    coherence = np.asarray(
        coherence,
        dtype=np.float64
    )

    observed_mass = optical_mass(
        a,
        b,
        coherence[None, :]
    )

    require(
        np.all(observed_mass > 0.0),
        "Istorijski rezultat ima nultu masu."
    )

    partition = exact_partition(
        first,
        second,
        coherence[None, :],
        K
    )

    losses = (
        np.log(partition)
        - np.log(observed_mass)
    )

    check_finite(
        losses,
        "NLL"
    )

    require(
        np.all(losses >= -1.0e-10),
        "Dobijena je negativna NLL vrednost."
    )

    return losses


# ================================================================
# CHRONOLOGICAL QUANTUM EVOLUTION
# ================================================================

def chronological_boundaries(size):

    train_end = int(
        TRAIN_RATIO * size
    )

    validation_end = int(
        (
            TRAIN_RATIO
            + VALIDATION_RATIO
        ) * size
    )

    require(
        2 < train_end < validation_end < size,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end
    )


def evolve_history(
    draws,
    history
):

    size = len(history)

    train_end, validation_end = chronological_boundaries(
        size
    )

    model = QuantumMicrolensing()

    model.observe(
        history[0]
    )

    coherence = np.array(
        [
            parameter.coherence
            for parameter in PARAMETERS
        ],
        dtype=np.float64
    )

    validation_sum = np.zeros(
        MODEL_DIMENSION,
        dtype=np.float64
    )

    validation_count = 0

    test_sum = 0.0
    test_count = 0

    selected_index = None

    first_buffer = []
    second_buffer = []
    target_buffer = []

    def flush_validation():

        nonlocal validation_sum
        nonlocal validation_count

        if not first_buffer:
            return

        losses = batch_nll(
            np.stack(first_buffer),
            np.stack(second_buffer),
            np.stack(target_buffer),
            coherence
        )

        validation_sum += losses.sum(
            axis=0
        )

        validation_count += len(losses)

        first_buffer.clear()
        second_buffer.clear()
        target_buffer.clear()

    def flush_test():

        nonlocal test_sum
        nonlocal test_count

        if not first_buffer:
            return

        require(
            selected_index is not None,
            "Parametri nisu izabrani pre testa."
        )

        losses = batch_nll(
            np.stack(first_buffer),
            np.stack(second_buffer),
            np.stack(target_buffer),
            coherence[
                selected_index:selected_index + 1
            ]
        )

        test_sum += float(
            losses[:, 0].sum()
        )

        test_count += len(losses)

        first_buffer.clear()
        second_buffer.clear()
        target_buffer.clear()

    for target_index in range(1, size):

        if target_index == validation_end:

            flush_validation()

            require(
                validation_count
                == validation_end - train_end,
                "Nepotpun validacioni period."
            )

            validation_scores = (
                validation_sum
                / validation_count
            )

            selected_index = int(
                np.argmin(validation_scores)
            )

            if DETAILS:

                print(
                    "VALIDACIONI PARAMETRI"
                )

                for index, score in enumerate(
                    validation_scores
                ):

                    print(
                        f"MODEL {index + 1} | NLL {score:.10f}"
                    )

        # Prediction always precedes observation.

        first, second = model.predict()

        if train_end <= target_index < validation_end:

            first_buffer.append(
                first
            )

            second_buffer.append(
                second
            )

            target_buffer.append(
                draws[target_index] - 1
            )

            if len(first_buffer) >= BATCH_SIZE:

                flush_validation()

        elif target_index >= validation_end:

            require(
                selected_index is not None,
                "Nedostaju izabrani parametri."
            )

            first_buffer.append(
                first[
                    selected_index:selected_index + 1
                ]
            )

            second_buffer.append(
                second[
                    selected_index:selected_index + 1
                ]
            )

            target_buffer.append(
                draws[target_index] - 1
            )

            if len(first_buffer) >= BATCH_SIZE:

                flush_test()

        # The actual outcome updates the measurement memory
        # and the completed Einstein crossing intervals.

        model.observe(
            history[target_index]
        )

    flush_test()

    require(
        selected_index is not None,
        "Nije pronadjen validacioni minimum."
    )

    require(
        test_count == size - validation_end,
        "Nepotpun test period."
    )

    validation_nll = float(
        validation_sum[selected_index]
        / validation_count
    )

    test_nll = float(
        test_sum / test_count
    )

    # All historical transitions have now been assimilated.

    require(
        model.steps == size - 1,
        "Nisu obradjeni svi istorijski prelazi."
    )

    next_first, next_second = model.predict()

    return (
        selected_index,
        validation_nll,
        test_nll,
        next_first[selected_index].copy(),
        next_second[selected_index].copy()
    )


# ================================================================
# EXACT OPTICAL MAP DECODER
# ================================================================
#
# For a sorted seven-number combination:
#
# x1 < x2 < x3 < pivot < x5 < x6 < x7
#
# The fourth number is the unique pivot.
#
# Every possible seven-number combination belongs to exactly
# one pivot sector.
#
# Left and right optical products are evaluated independently.
#
# Their complex amplitudes are then recombined with the pivot.
# ================================================================

@lru_cache(maxsize=256)
def triple_indices(start, stop):

    rows = tuple(
        combinations(
            range(start, stop),
            3
        )
    )

    if not rows:

        return np.empty(
            (0, 3),
            dtype=np.int16
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def left_boundary_run(triples, pivot):

    run = np.zeros(
        len(triples),
        dtype=np.int16
    )

    last = (
        triples[:, 2] == pivot - 1
    )

    run[last] = 1

    middle = (
        last
        & (triples[:, 1] == pivot - 2)
    )

    run[middle] = 2

    first = (
        middle
        & (triples[:, 0] == pivot - 3)
    )

    run[first] = 3

    return run


def right_boundary_run(triples, pivot):

    run = np.zeros(
        len(triples),
        dtype=np.int16
    )

    first = (
        triples[:, 0] == pivot + 1
    )

    run[first] = 1

    middle = (
        first
        & (triples[:, 1] == pivot + 2)
    )

    run[middle] = 2

    last = (
        middle
        & (triples[:, 2] == pivot + 3)
    )

    run[last] = 3

    return run


def triple_products(amplitudes, triples):

    return (
        amplitudes[triples[:, 0]]
        * amplitudes[triples[:, 1]]
        * amplitudes[triples[:, 2]]
    )


def exact_optical_map(
    first,
    second,
    coherence,
    max_run=MAX_RUN
):

    first = np.asarray(
        first,
        dtype=np.complex128
    )

    second = np.asarray(
        second,
        dtype=np.complex128
    )

    sites = len(first)

    require(
        len(second) == sites,
        "Nejednaki MAP kanali."
    )

    require(
        sites >= 7,
        "Premalo elemenata za sedmorku."
    )

    require(
        max_run >= 3,
        "Ovaj dekoder zahteva max_run najmanje tri."
    )

    best_mass = -np.inf
    best_numbers = None

    enumerated = 0
    visited = 0

    for pivot in range(
        3,
        sites - 3
    ):

        left = triple_indices(
            0,
            pivot
        )

        right = triple_indices(
            pivot + 1,
            sites
        )

        if len(left) == 0 or len(right) == 0:
            continue

        enumerated += (
            len(left) * len(right)
        )

        left_run = left_boundary_run(
            left,
            pivot
        )

        right_run = right_boundary_run(
            right,
            pivot
        )

        first_left = (
            triple_products(
                first,
                left
            )
            * first[pivot]
        )

        second_left = (
            triple_products(
                second,
                left
            )
            * second[pivot]
        )

        first_right = triple_products(
            first,
            right
        )

        second_right = triple_products(
            second,
            right
        )

        # Precompute the three optical components.
        #
        # Direct intensities and complex cross coherence.

        left_energy_a = (
            np.abs(first_left) ** 2
        )

        left_energy_b = (
            np.abs(second_left) ** 2
        )

        right_energy_a = (
            np.abs(first_right) ** 2
        )

        right_energy_b = (
            np.abs(second_right) ** 2
        )

        left_cross = (
            first_left
            * np.conjugate(second_left)
        )

        right_cross = (
            first_right
            * np.conjugate(second_right)
        )

        for start in range(
            0,
            len(left),
            MAP_BLOCK_SIZE
        ):

            stop = min(
                start + MAP_BLOCK_SIZE,
                len(left)
            )

            mass = (
                left_energy_a[start:stop, None]
                * right_energy_a[None, :]
            )

            mass += (
                left_energy_b[start:stop, None]
                * right_energy_b[None, :]
            )

            mass += (
                2.0
                * coherence
                * (
                    left_cross.real[start:stop, None]
                    * right_cross.real[None, :]
                    - left_cross.imag[start:stop, None]
                    * right_cross.imag[None, :]
                )
            )

            compliant = (
                left_run[start:stop, None]
                + 1
                + right_run[None, :]
                <= max_run
            )

            visited += int(
                np.count_nonzero(compliant)
            )

            mass[~compliant] = -np.inf

            flat_index = int(
                np.argmax(mass)
            )

            candidate_mass = float(
                mass.flat[flat_index]
            )

            if not np.isfinite(candidate_mass):
                continue

            if candidate_mass < best_mass:
                continue

            local_left, right_index = np.unravel_index(
                flat_index,
                mass.shape
            )

            left_index = (
                start + local_left
            )

            candidate = (
                tuple(
                    int(number) + 1
                    for number in left[left_index]
                )
                + (pivot + 1,)
                + tuple(
                    int(number) + 1
                    for number in right[right_index]
                )
            )

            if (
                best_numbers is None
                or candidate_mass > best_mass
                or (
                    candidate_mass == best_mass
                    and candidate < best_numbers
                )
            ):

                best_mass = candidate_mass
                best_numbers = candidate

    require(
        enumerated == math.comb(sites, 7),
        "MAP nije obuhvatio sve sedmorke."
    )

    require(
        best_numbers is not None,
        "Nije pronadjen opticki MAP maksimum."
    )

    direct_mass = configuration_mass(
        first,
        second,
        coherence,
        best_numbers
    )

    require(
        np.isclose(
            direct_mass,
            best_mass,
            rtol=1.0e-11,
            atol=1.0e-12
        ),
        "Direktna i MAP opticka masa nisu jednake."
    )

    return (
        best_numbers,
        float(best_mass),
        visited
    )


# ================================================================
# INTERNAL MATHEMATICAL CHECKS
# ================================================================

def check_point_lens():

    u = np.array(
        [
            0.1,
            0.2,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            100.0
        ],
        dtype=np.float64
    )

    plus, minus, delay = point_lens(
        u
    )

    expected = (
        (u * u + 2.0)
        / (
            u
            * np.sqrt(u * u + 4.0)
        )
    )

    require(
        np.allclose(
            plus + minus,
            expected,
            atol=1.0e-12
        ),
        "Pogresno pojacanje tackaste mikrolece."
    )

    require(
        np.allclose(
            plus - minus,
            1.0,
            atol=1.0e-12
        ),
        "Pogresan odnos optickih slika."
    )

    require(
        np.all(np.diff(delay) > 0.0),
        "Fazno kasnjenje nije monotono."
    )

    require(
        np.all(np.diff(plus) < 0.0),
        "Primarno pojacanje nije monotono."
    )


def check_complex_partition():

    for sites, cardinality in (
        (8, 1),
        (9, 3),
        (10, 5),
        (12, 7)
    ):

        coordinate = np.arange(
            sites,
            dtype=np.float64
        )

        first = (
            1.0
            + 0.18
            * np.exp(
                1j * 0.71 * coordinate
            )
        )

        second = (
            1.0
            - 0.14
            * np.exp(
                1j * 0.49 * coordinate
            )
        )

        for coherence in (
            0.0,
            0.35,
            0.78,
            0.98
        ):

            expected = 0.0

            for selected in combinations(
                range(sites),
                cardinality
            ):

                indices = np.asarray(
                    selected,
                    dtype=np.int64
                )

                a = np.prod(
                    first[indices]
                )

                b = np.prod(
                    second[indices]
                )

                expected += float(
                    optical_mass(
                        a,
                        b,
                        coherence
                    )
                )

            calculated = float(
                exact_partition(
                    first,
                    second,
                    coherence,
                    cardinality
                )
            )

            require(
                np.isclose(
                    expected,
                    calculated,
                    rtol=1.0e-11,
                    atol=1.0e-11
                ),
                "Kompleksna normalizacija nije jednaka enumeraciji."
            )


def check_neutral_limit():

    first = np.ones(
        N,
        dtype=np.complex128
    )

    second = np.ones(
        N,
        dtype=np.complex128
    )

    coherence = 0.45

    partition = exact_partition(
        first,
        second,
        coherence
    )

    expected = (
        math.comb(N, K)
        * (2.0 + 2.0 * coherence)
    )

    require(
        np.isclose(
            partition,
            expected,
            rtol=1.0e-12
        ),
        "Granicna normalizacija nije ispravna."
    )


def check_optical_decoder():

    for sites in (
        10,
        12,
        14
    ):

        coordinate = np.arange(
            sites,
            dtype=np.float64
        )

        first = (
            1.0
            + 0.23
            * np.exp(
                1j
                * (
                    0.71 * coordinate
                    + 0.03 * coordinate ** 2
                )
            )
        )

        second = (
            1.0
            - 0.17
            * np.exp(
                1j
                * (
                    0.43 * coordinate
                    + 0.05 * coordinate ** 2
                )
            )
        )

        coherence = 0.61

        best_numbers = None
        best_mass = -np.inf

        expected_count = 0

        for candidate in combinations(
            range(1, sites + 1),
            7
        ):

            if longest_run(candidate) > MAX_RUN:
                continue

            expected_count += 1

            mass = configuration_mass(
                first,
                second,
                coherence,
                candidate
            )

            if mass > best_mass:

                best_mass = mass
                best_numbers = candidate

        calculated_numbers, calculated_mass, visited = (
            exact_optical_map(
                first,
                second,
                coherence
            )
        )

        require(
            visited == expected_count,
            "MAP broj dozvoljenih kombinacija nije ispravan."
        )

        require(
            np.isclose(
                calculated_mass,
                best_mass,
                rtol=1.0e-11,
                atol=1.0e-12
            ),
            "Opticki MAP nije jednak enumeraciji."
        )

        require(
            calculated_numbers == best_numbers,
            "Opticka MAP kombinacija nije ispravna."
        )


def check_qiskit_interference():

    model = QuantumMicrolensing()

    first_draw = np.zeros(
        N,
        dtype=np.float64
    )

    first_draw[
        [0, 4, 10, 17, 23, 29, 37]
    ] = 1.0

    second_draw = np.zeros(
        N,
        dtype=np.float64
    )

    second_draw[
        [2, 7, 10, 18, 24, 33, 38]
    ] = 1.0

    model.observe(
        first_draw
    )

    duration = model.duration_amplitudes()

    primary, secondary = model.image_amplitudes()

    expected_first = (
        np.sum(
            duration * (primary + secondary),
            axis=2
        )
        / np.sum(duration, axis=2)
    )

    expected_second = (
        np.sum(
            duration * (primary - secondary),
            axis=2
        )
        / np.sum(duration, axis=2)
    )

    first, second = model.predict()

    require(
        np.allclose(
            first,
            expected_first,
            atol=1.0e-11
        ),
        "Qiskit primarna interferencija nije ispravna."
    )

    require(
        np.allclose(
            second,
            expected_second,
            atol=1.0e-11
        ),
        "Qiskit sekundarna interferencija nije ispravna."
    )

    require(
        np.max(
            np.abs(first - second)
        ) > 1.0e-8,
        "Opticke putanje su degenerisane."
    )

    previous_memory = (
        model.duration_log_mass.copy()
    )

    model.observe(
        second_draw
    )

    posterior = model.duration_amplitudes()

    require(
        np.allclose(
            np.sum(
                posterior ** 2,
                axis=2
            ),
            1.0,
            atol=1.0e-12
        ),
        "Posterior trajanja nije normalizovan."
    )

    require(
        np.max(
            np.abs(
                previous_memory
                - model.duration_log_mass
            )
        ) > 1.0e-10,
        "Poznati ishod nije promenio memoriju trajanja."
    )

    next_first, next_second = model.predict()

    require(
        np.max(
            np.abs(
                next_first - first
            )
        ) > 1.0e-10,
        "Nova istorija ne menja kvantne amplitude."
    )

    check_finite(
        next_second,
        "kontrolna sekundarna amplituda"
    )


def check_batch_likelihood():

    coordinate = np.arange(
        N,
        dtype=np.float64
    )

    first = (
        1.0
        + 0.10
        * np.exp(
            1j * 0.17 * coordinate
        )
    )

    second = (
        1.0
        - 0.09
        * np.exp(
            1j * 0.23 * coordinate
        )
    )

    target = np.array(
        [0, 3, 8, 13, 21, 28, 36],
        dtype=np.int64
    )

    coherence = 0.55

    computed = batch_nll(
        first[None, None, :],
        second[None, None, :],
        target[None, :],
        np.array([coherence])
    )

    expected = (
        np.log(
            exact_partition(
                first,
                second,
                coherence
            )
        )
        - np.log(
            configuration_mass(
                first,
                second,
                coherence,
                tuple(target + 1)
            )
        )
    )

    require(
        np.isclose(
            computed[0, 0],
            expected,
            atol=1.0e-11
        ),
        "Grupna NLL evaluacija nije ispravna."
    )


def run_internal_checks():

    check_point_lens()

    check_complex_partition()

    check_neutral_limit()

    check_optical_decoder()

    check_qiskit_interference()

    check_batch_likelihood()


# ================================================================
# PROCESS ONE CSV
# ================================================================

def process_file(path):

    draws = read_csv(
        path
    )

    history = occupancy_history(
        draws
    )

    (
        selected_index,
        validation_nll,
        test_nll,
        first,
        second
    ) = evolve_history(
        draws,
        history
    )

    parameters = PARAMETERS[
        selected_index
    ]

    coherence = parameters.coherence

    require(
        first.shape == (N,),
        "Pogresna dimenzija primarnog NEXT kanala."
    )

    require(
        second.shape == (N,),
        "Pogresna dimenzija sekundarnog NEXT kanala."
    )

    partition = float(
        exact_partition(
            first,
            second,
            coherence
        )
    )

    numbers, maximum_mass, visited = exact_optical_map(
        first,
        second,
        coherence
    )

    validate_next(
        numbers
    )

    require(
        0 < visited <= TOTAL_COMBINATIONS,
        "Neispravan broj ispitanih kombinacija."
    )

    require(
        maximum_mass <= partition + 1.0e-8,
        "MAP masa je veca od particione funkcije."
    )

    log_partition = math.log(
        partition
    )

    map_log_probability = (
        math.log(maximum_mass)
        - log_partition
    )

    require(
        np.isfinite(validation_nll)
        and np.isfinite(test_nll),
        "Neispravna zavrsna evaluacija."
    )

    require(
        map_log_probability <= 1.0e-10,
        "MAP verovatnoca je veca od jedan."
    )

    return Result(
        path=path,
        validation_nll=validation_nll,
        test_nll=test_nll,
        parameters=parameters,
        numbers=numbers,
        first_path=first.copy(),
        second_path=second.copy(),
        log_partition=log_partition,
        map_log_probability=map_log_probability,
        history_size=len(history),
        visited=visited
    )


# ================================================================
# OUTPUT
# ================================================================

def print_header():

    print(SEPARATOR)
    print("Quantum Gravitational Microlensing V1")
    print("Point Mass Lens | Adaptive Einstein Crossing Time")
    print("Qiskit 10 Qubits | Two Image Interference")
    print("Quantum Duration Memory | Exact Optical MAP")
    print(SEPARATOR)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"FREQUENCY  | {result.parameters.frequency:.6f}"
        )

        print(
            f"IMPACT     | {result.parameters.minimum_impact:.6f}"
        )

        print(
            f"WIDTH      | {result.parameters.width:.6f}"
        )

        print(
            f"INTENSITY  | {result.parameters.intensity:.6f}"
        )

        print(
            f"COHERENCE  | {result.parameters.coherence:.6f}"
        )

        print(
            f"MEASUREMENT| {result.parameters.measurement:.6f}"
        )

        print(
            f"MAP SEARCH | {result.visited}"
        )

        print(
            f"LOG Z      | {result.log_partition:.12f}"
        )

        print(
            f"LOG P MAP  | {result.map_log_probability:.12f}"
        )


# ================================================================
# IDENTICAL NEXT DIAGNOSTICS
# ================================================================

def compare_identical_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        difference_a = float(
            np.max(
                np.abs(
                    first.first_path
                    - second.first_path
                )
            )
        )

        difference_b = float(
            np.max(
                np.abs(
                    first.second_path
                    - second.second_path
                )
            )
        )

        difference_z = abs(
            first.log_partition
            - second.log_partition
        )

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if (
            difference_a < 1.0e-12
            and difference_b < 1.0e-12
            and difference_z < 1.0e-12
            and first.parameters == second.parameters
        ):

            print(
                "UPOZORENJE: kvantni opticki kanali su isti."
            )

        else:

            print(
                "Razliciti opticki kanali daju isti MAP."
            )

        if DETAILS:

            print(
                f"PATH A     | {difference_a:.12e}"
            )

            print(
                f"PATH B     | {difference_b:.12e}"
            )

            print(
                f"LOG Z      | {difference_z:.12e}"
            )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks()

        if DETAILS:

            print("INTERNE PROVERE | OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == len(FILES),
        "Nisu obradjena sva tri CSV fajla."
    )

    compare_identical_results(
        results
    )

    print()

    print(SEPARATOR)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Gravitational Microlensing V1
Point Mass Lens | Adaptive Einstein Crossing Time
Qiskit 10 Qubits | Two Image Interference
Quantum Duration Memory | Exact Optical MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.55002794
TEST       | NLL 16.54941177
NEXT       | 11 17 18 24 29 31 32

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.55391468
TEST       | NLL 16.55450009
NEXT       | 04 07 12 24 28 29 30

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54857934
TEST       | NLL 16.55792316
NEXT       | 10 13 17 20 26 37 39

==================================================================
"""



"""
Od Avija Loeba izdvajam gravitaciono mikrosočivo, metodu otkrivanja skrivenih objekata preko privremenog pojačanja signala. 

Za NEXT koristim:
- Otkrivanje privremenih pojačanja i slabljenja istorijskih obrazaca.
- Kvantnu interferenciju različitih putanja signala.
- Adaptivno određivanje intenziteta i trajanja pojačanja.
- Qiskit amplitude za zajedničku raspodelu sedam brojeva.


Pravila i formule za pojačanje i faznu razliku dve putanje.


Koristim matematičku osnovu talasne gravitacione mikroleće i njenu adaptaciju za NEXT.
- Qiskit simulacija sa 10 kubita.
- Dve putanje različitog pojačanja i faznog kašnjenja.
- Adaptivno učenje trajanja pojačanja za svih 39 brojeva.
- Koherentna interferencija dve kompletne sedmorke.
- Egzaktna normalizacija i globalni MAP.
- Bez klasičnog ML regresora.
"""
