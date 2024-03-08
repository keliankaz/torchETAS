#%% 

import math
import torch
import torch.nn as nn
import eq
from eq.data.batch import get_mask
from eq.models.tpp_model import TPPModel
from typing import Union, Optional, List
import numpy as np
from eq.models.etas import gen_mag, omori_int, omori_inv, masked_select_per_row


def space_inv(
    M: Union[np.ndarray, float],
    m_min: float,
    alpha: float,
    d: float,
    q: float,
    r_max: float = 1e10,
    size: int = 1,
) -> np.ndarray:
    """Draw sample from the spatial kernel using the inverse transform."""

    S_max = (
        np.pi
        * np.exp(alpha * (M - m_min))
        / (1 - q)
        * ((r_max**2 / (np.exp(alpha * (M - m_min))) + d) ** (1 - q) - (d ** (1 - q)))
    )

    U = np.random.uniform(0, 1, size=size)

    r = np.sqrt(
        (
            (U * S_max * (1 - q) / (np.pi * np.exp(alpha * (M - m_min))) + d ** (1 - q))
            ** (1 / (1 - q))
            - d
        )
        * (np.exp(alpha * (M - m_min)))
    )

    return r


class ST_ETAS(TPPModel):
    """Epidemic-type aftershock sequence model (Ogata, 1988).

    Args:
        omori_p_init: Initial value of the p paramater of Omori's law.
        omori_c_init: Initial value of the c paramater of Omori's law.
        base_rate_init: Initial value of the background (immigrant) intensity.
        productivity_k_init: Initial value of the productivty parameter k.
        productivity_alpha_init: Initial value of the productivty parameter alpha.
        richter_b: Fixed b value of the Gutenberg-Richter distribution for magnitudes.
        mag_completeness: Magnitude of completeness.
        knots: List of knots for the piecewise linear function that defines the boundaries of the spatial region.
        area: Area of the spatial region.
        report_params: Whether to report the model parameters in the PyTorch Lightning
            progress bar during training.
        learning_rate: Learning rate use for optimization.

    """

    def __init__(
        self,
        omori_p_init: float = 1.3,
        omori_c_init: float = 0.01,
        base_rate_init: float = 0.02,  # Ogata 1998 recommends 1/4 N/(T*A)
        productivity_k_init: float = 0.00001,
        productivity_alpha_init: float = 1.5,
        space_d_init: float = 0.5,
        space_q_init: float = 2.0,
        richter_b: float = 1.0,
        mag_completeness: float = 2.0,
        knots_init: list = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]],
        number_of_knots: int = 1000,
        report_params: bool = True,
        learning_rate: float = 5e-2,
    ):
        super().__init__()
        
        self.log_p = nn.Parameter(torch.tensor(math.log(omori_p_init)))
        self.log_c = nn.Parameter(torch.tensor(math.log(omori_c_init)))
        self.log_mu = nn.Parameter(torch.tensor(math.log(base_rate_init)))
        self.log_k = nn.Parameter(torch.tensor(math.log(productivity_k_init)))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(productivity_alpha_init)))
        self.log_d = nn.Parameter(torch.tensor(math.log(space_d_init)))
        self.log_q = nn.Parameter(torch.tensor(math.log(space_q_init)))

        self.register_buffer("M_c", torch.tensor(mag_completeness))
        self.register_buffer("b", torch.tensor(richter_b))
        self.report_params = report_params
        self.learning_rate = learning_rate

        # Densify knots by interpolating along the path
        knots = np.array(knots_init)
        dist = np.sqrt(np.diff(knots, axis=0) ** 2).sum(axis=1)
        u = np.cumsum(dist)
        u = np.hstack([[0], u])
        t = np.linspace(0, u.max(), number_of_knots)
        dense_knots = np.array([np.interp(t, u, knots[:, i]) for i in range(2)]).T
        area = 0.5 * np.abs(
            np.dot(knots[:, 0], np.roll(knots[:, 1], 1))
            - np.dot(knots[:, 1], np.roll(knots[:, 0], 1))
        )  # shoelace formula

        self.register_buffer("knots", torch.tensor(dense_knots))

        self.register_buffer("area", torch.tensor(area))

        self.x_min = min(self.knots[:, 0]).item()
        self.x_max = max(self.knots[:, 0]).item()
        self.y_min = min(self.knots[:, 1]).item()
        self.y_max = max(self.knots[:, 1]).item()

    @property
    def p(self):
        return torch.exp(self.log_p)

    @property
    def c(self):
        return torch.exp(self.log_c)

    @property
    def mu(self):
        return torch.exp(self.log_mu)

    @property
    def k(self):
        return torch.exp(self.log_k)

    @property
    def alpha(self):
        return torch.exp(self.log_alpha)

    @property
    def d(self):
        return torch.exp(self.log_d)

    @property
    def q(self):
        return torch.exp(self.log_q)

    def nll_loss(self, batch: eq.data.Batch) -> torch.Tensor:
        """
        Compute negative log-likelihood (NLL) for a batch of event sequences.

        Args:
            batch: Batch of padded event sequences.

        Returns:
            nll: NLL of each sequence, shape (batch_size,)
        """
        t = batch.arrival_times  # (B, L)
        x = batch.x
        y = batch.y

        # t_select - arrival times of events for which intensity must be computed, shape (B, S)
        # (where S = L if t_start == t_nll_start, and S <= L otherwise)
        t_select, intensity_mask = masked_select_per_row(t, batch.mask)  # (B, S)
        x_select, _ = masked_select_per_row(x, batch.mask)
        y_select, _ = masked_select_per_row(y, batch.mask)

        # delta_t[0, i, j] = t_i - t_j
        delta_t = t_select.unsqueeze(-1) - t.unsqueeze(-2)  # (B, S, L)
        delta_x = x_select.unsqueeze(-1) - x.unsqueeze(-2)
        delta_y = y_select.unsqueeze(-1) - y.unsqueeze(-2)

        # prev_mask[0, i, j] = float(t_i < t_j)
        prev_mask = (delta_t > 0).float()  # (B, S, L)

        ### Logarithm of the intensity

        # omori[0, i, j] = contribution of event t_j on intensity at time t_i
        omori = (delta_t * prev_mask + self.c).pow(-self.p)  # (B, S, L)

        # space_kernel[0, i, j] = contribution of event x_j, y_j on intensity at location x_i, y_i
        space_kernel = (
            (delta_x**2 + delta_y**2)
            / (torch.exp(self.alpha * (batch.mag - self.M_c))).unsqueeze(
                -2
            )
            + self.d
        ).pow(
            -self.q
        )  # (B, S, L)

        log_intensity = (
            torch.log(
                (self.k * omori * space_kernel * prev_mask).sum(-1)
                + self.mu
            )
            * intensity_mask
        ).sum(-1)

        ### Integrated intensity
        one_minus_p = 1 - self.p
        one_minus_q = 1 - self.q
        t_end = batch.t_end.unsqueeze(-1)  # (B, 1)
        t_nll_start = batch.t_nll_start.unsqueeze(-1)  # (B, 1)

        # omori_int[0, j] = integral of the omori law from max(t_j, t_nll_start) to t_end
        omori_int = (
            (t_end - t + self.c).pow(one_minus_p)
            - ((t_nll_start - t).clamp_min(0.0) + self.c).pow(one_minus_p)
        ) / one_minus_p  # (B, L)

        knots = self.knots.repeat(x.shape[0], 1, 1)  # (B,K,2)
        r = torch.cat((x.unsqueeze(-1), y.unsqueeze(-1)), dim=-1)  # (B, L, 2)

        # distance between each event and each knot
        delta_r = knots.unsqueeze(-2) - r.unsqueeze(-3)  # (B, K, L, 2)

        # Angle between two consecutive knots for each event
        delta_k = torch.arccos(
            (delta_r[:, :-1, :, :] * delta_r[:, 1:, :, :]).sum(dim=-1)
            / torch.clamp(
                (
                    delta_r[:, :-1, :, :].norm(dim=-1)
                    * delta_r[:, 1:, :, :].norm(dim=-1)
                ),
                1e-6,
            )
        )  # (B, K-1, L)

        r_k = (0.5 * (delta_r[:, :-1, :, :] + delta_r[:, 1:, :, :])).norm(
            dim=-1
        )  # (B, K-1, L)

        S_k = (
            math.pi
            * torch.exp(self.alpha * (batch.mag - self.M_c))
            / one_minus_q
            * (
                (
                    r_k**2 / (torch.exp(self.alpha * (batch.mag - self.M_c))) + self.d
                ).pow(one_minus_q)
                - self.d.pow(one_minus_q)
            )
        )  # (B, K-1, L)

        # space_integral[0, j] = sum(S_k * delta_k)
        # where S_k is space integral in a radial sector
        space_integral = (S_k * delta_k / (2 * math.pi)).sum(dim=-2)  # (B, L)

        survival_mask = get_mask(
            batch.inter_times,
            start_idx=torch.zeros_like(batch.start_idx),
            end_idx=batch.end_idx,
        )

        integral = (self.k * omori_int * space_integral * survival_mask).sum(-1)

        integral += (batch.t_end - batch.t_nll_start) * self.mu * self.area
        return (-log_intensity + integral) / (batch.t_end - batch.t_nll_start)  # (B,)

    def training_step(self, batch, batch_idx):
        loss = self.nll_loss(batch).mean()
        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch.batch_size,
        )
        if self.report_params:
            for param_name in ["p", "c", "mu", "k", "alpha", "d", "q"]:
                self.log(
                    f"params/{param_name}",
                    getattr(self, param_name).item(),
                    on_step=False,
                    on_epoch=True,
                    prog_bar=True,
                    batch_size=batch.batch_size,
                )
        return loss

    def sample(
        self,
        batch_size: int,
        duration: float,
        t_start: Optional[float] = None,
        past_seq: Optional[eq.data.Sequence] = None,
        random_state: int = 123,
        max_length: Optional[int] = 100_000,
        t_max: float = 1e10,
        r_max: float = 1e10,
        n_jobs: int = -1,
        return_sequences: bool = False,
        space_buffer: float = 0.0,
        magnitude_buffer: float = 0.0,
    ) -> Union[eq.data.Batch, List[eq.data.Sequence]]:
        """Generate a sample from the model (conditional or unconditional).

        Args:
            batch_size: Number of sequences to generate.
            duration: Length of the interval on which to simulate the TPP.
            t_start: Start of the interval on which to simulate the TPP.
            past_seq: If provided, events are sampled conditioned on the past sequence.
            random_state: Random seed, specified for reproducibility.
            max_length: If not None, discards samples with more than this many events.
                Prevents runaway explosive sequences.
            t_max: Maximum time since parent at which an aftershock can be produced.
                Important for p close to or less than 1.
            r_max: Maximum distance from parent at which an aftershock can be produced.
                Important for q close to or less than 1.
            n_jobs: Number of jobs that run sampling in parallel. -1 uses all cores.
            return_sequences: If True, returns samples as List[eq.data.Sequence].
                If False, returns samples as eq.data.Batch.
            space_buffer: Buffer around the space boundary. r
            magnitude_buffer: Sample smaller events than the minimum magnitude in the catalog.
        Returns:
            batch: Sequences generated from the model.
        """

        p, c, mu, k, alpha, d, q, b, M_c = [
            param.item()
            for param in [
                self.p,
                self.c,
                self.mu,
                self.k,
                self.alpha,
                self.d,
                self.q,
                self.b,
                self.M_c,
            ]
        ]

        if past_seq is not None:
            if t_start is not None:
                assert t_start >= past_seq.t_end
            else:
                t_start = past_seq.t_end
            # truncated_past_seq = past_seq.get_subsequence(past_seq.t_start, t_start)
            parent_catalog = torch.column_stack(
                (
                    past_seq.arrival_times,
                    past_seq.mag,
                    past_seq.x,
                    past_seq.y,
                )
            ).numpy()
        else:
            if t_start is None:
                t_start = 0.0
            parent_catalog = []

        # Define the sample domain. For simplicity we assume a square domain that
        # encloses the domain overwhich the ETAS model is defined.

        t_end = t_start + duration

        x_min = self.x_min - space_buffer
        y_min = self.y_min - space_buffer
        x_max = self.x_max + space_buffer
        y_max = self.y_max + space_buffer

        area = (x_max - x_min) * (y_max - y_min)

        m_min = M_c - magnitude_buffer

        mu_corrected = mu * 10 ** (-b * (m_min - M_c))

        def sample_single_seq(seed, parent_catalog=parent_catalog):
            np.random.seed(seed)

            # Background events are sampled from a poisson distribution with mean mu*T
            Nback = np.random.poisson(
                mu_corrected * duration * area
            )  # number of background events

            # background events occur randomly in the time domain
            background_events = [
                np.random.uniform(t_start, t_end, Nback).T,
                gen_mag(shape=Nback, b=b, M_min=m_min),
                np.random.uniform(x_min, x_max, Nback).T,
                np.random.uniform(y_min, y_max, Nback).T,
            ]

            # Now iteratively add generations of aftershocks
            # The background and pre-existing catalog define the first parent catalog
            background_catalog = np.column_stack(background_events)
            parent_catalog = (
                np.vstack((parent_catalog, background_catalog))
                if len(parent_catalog) > 0
                else background_catalog
            )

            offspring_catalog = []
            whole_catalog = []
            generation = 0
            num_generated = Nback

            while True:
                whole_catalog.append(parent_catalog)

                # Determine the number of offspring each parent will have:

                # since the time and space kernels do not integrate to 1, we need include these contributions to the total # of offspring
                # the second term in this expression is the integral of the time kernel to t_max
                # the third term in this expression is the integral of the space kernel on disk with r->inf
                # in Ogata 1998, this is equation 2.4 with r->inf

                prod = (
                    k
                    * omori_int(0, t_max, c, p)
                    * (
                        np.pi
                        * np.exp(alpha * (parent_catalog[:, 1] - m_min))
                        / (1 - q)
                        * (
                            (
                                r_max**2
                                / (np.exp(alpha * (parent_catalog[:, 1] - m_min)))
                                + d
                            )
                            ** (1 - q)
                            - (d ** (1 - q))
                        )
                    )
                )

                # Determine how many of these events will be within the forecast interval:

                # Explanation:
                # Condering the kernel ke**(alpha(M-M_c))*(t+c)**-p
                # We can recast the above expression as: N * p(t) where N is the number of aftershocks and p(t)
                # is a PDF for the arrival time (which integrates to 1).
                # Exanding the above expression yields:
                # N                   *           p(t)
                # k'*e^(alpha(M-Mc)) * (t+c)**-p / int((t+c)**-p)
                # where k' = k*int((t+c)**-p)

                TAU1 = t_start - parent_catalog[:, 0]
                TAU1[TAU1 < 0] = 0
                TAU2 = t_end - parent_catalog[:, 0]
                prod_in_interval = (
                    prod * omori_int(TAU1, TAU2, c, p) / omori_int(0, t_max, c, p)
                )

                # to streamline things we only consider the events that do have aftershocks
                N_aftershock = np.random.poisson(prod_in_interval)
                I = N_aftershock != 0
                short_parent_catalog = parent_catalog[I, :]
                short_N_aftershock = N_aftershock[I]

                for ieq, iNaft, itau1, itau2 in zip(
                    short_parent_catalog, short_N_aftershock, TAU1[I], TAU2[I]
                ):
                    # The cdf of the time distributions follows the integral of
                    # omori's law normalized by the integral out to infinity. Provided the
                    # temporal decay (p-value) is greater than 1 (p>1), the integral converges
                    # the inverse cdf can be used to generate random times:

                    t_parent = ieq[0]  # parent event time
                    m_parent = ieq[1]  # parent event magnitude

                    dti = omori_inv(itau1, itau2, c, p, size=iNaft, t_max=t_max)
                    t_aftershock = t_parent + dti  # new arrival time
                    r_aftershock = space_inv(
                        m_parent, m_min, alpha, d, q, size=iNaft
                    )  # new distance
                    theta_aftershock = np.random.uniform(0, 2 * np.pi, iNaft)

                    aftershock_catalog = [
                        t_aftershock,
                        gen_mag(iNaft, b=b, M_min=m_min),
                        r_aftershock * np.cos(theta_aftershock)
                        + ieq[2],  # convert to cartesian x coordinate
                        r_aftershock * np.sin(theta_aftershock)
                        + ieq[3],  # convert to cartesian y coordinate
                    ]

                    aftershock_catalog = np.column_stack(aftershock_catalog)

                    # Tack on the aftershock sequence to the catalog of offsprings
                    offspring_catalog.append(aftershock_catalog)

                if not offspring_catalog:
                    break

                # make offspring catalog
                offspring_catalog = np.vstack(offspring_catalog)
                generation += 1
                parent_catalog = offspring_catalog
                offspring_catalog = []

                # Stop generation if the event sequence is too long
                num_generated += len(parent_catalog)
                if max_length is not None and num_generated > max_length:
                    print(f"Exceeded {max_length} events, discarding sequence")
                    return None

            whole_catalog = np.vstack(whole_catalog)
            whole_catalog = whole_catalog[whole_catalog[:, 0].argsort()]

            # Filter out events that are outside the forecast window
            _arrival_times = whole_catalog[:, 0]
            _magnitudes = whole_catalog[:, 1]
            _x = whole_catalog[:, 2]
            _y = whole_catalog[:, 3]

            valid_idx = (
                (_arrival_times > t_start)
                & (_arrival_times <= t_end)
                & (_magnitudes >= M_c)
                & (_x >= x_min)
                & (_x <= x_max)
                & (_y >= y_min)
                & (_y <= y_max)
            )

            fc_whole_catalog = whole_catalog[valid_idx, :]

            inter_times = np.diff(fc_whole_catalog[:, 0], prepend=t_start, append=t_end)

            return eq.data.Sequence(
                inter_times=inter_times,
                t_start=t_start,
                t_end=t_end,
                mag=fc_whole_catalog[:, 1],
                x=fc_whole_catalog[:, 2],
                y=fc_whole_catalog[:, 3],
            )

        sequences = []
        # Keep generating sequences in groups of size (batch_size - len(sequences)) until batch_size is reached
        # Some sequences might be too long because of explosiveness - these are filtered out
        np.random.seed(random_state)
        seed = np.random.randint(0, 100000)

        for _ in range(batch_size):
            sequence = sample_single_seq(seed)
            if sequence is not None:
                sequences.append(sequence)
            seed += 1

        if return_sequences:
            return sequences
        else:
            return eq.data.Batch.from_list(sequences)

    # Overloading this method to evaluate the intensity at a given time and location
    def evaluate_intensity(
        self,
        sequence: eq.data.Sequence,
        t_eval: torch.Tensor,
        x_eval: torch.Tensor,
        y_eval: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates the intensity at a given time and location.

        This method evaluates the intensity: \lambda^* where the star indicates that the intensity
        is calculated based on the history up to, but not including, t_eval. For instance if t_eval is the
        time of an event, the contribution of that event to the intensity is not included.

        Args:

            sequence: Sequence of events.
            t_eval: Time at which to evaluate the intensity.
            x_eval: x-coordinate at which to evaluate the intensity.
            y_eval: y-coordinate at which to evaluate the intensity.

        Returns:
            Intensity at the given time and location.

        """

        delta_t = -(sequence.arrival_times.unsqueeze(0) - t_eval.unsqueeze(1))  # (Q,L)
        delta_x = -(sequence.x.unsqueeze(0) - x_eval.unsqueeze(1))  # (Q,L)
        delta_y = -(sequence.y.unsqueeze(0) - y_eval.unsqueeze(1))  # (Q,L)

        prev_mask = delta_t > 0  # (Q,L)
        omori = (delta_t * prev_mask + self.c).pow(-self.p)  # (Q,L)

        space_kernel = (
            (delta_x**2 + delta_y**2)
            / (torch.exp(self.alpha * (sequence.mag - self.M_c))).unsqueeze(0)
            + self.d
        ).pow(
            -self.q
        )  # (Q,L)


        intensity = self.mu + (
             self.k * omori * space_kernel * prev_mask
        ).sum(
            -1
        )  # (Q,)

        return intensity

    def decluster(
        self, sequence: eq.data.Sequence, n_samples=1
    ) -> Union[eq.data.Sequence, eq.data.Batch]:
        intensity = self.evaluate_intensity(
            sequence, sequence.arrival_times, sequence.x, sequence.y
        )

        declustered_sequences = []
        for _ in range(n_samples):
            keep_mask = torch.rand_like(intensity) < self.mu / intensity
            inter_times = torch.diff(
                sequence.arrival_times[keep_mask],
                prepend=torch.tensor([sequence.t_start]),
                append=torch.tensor([sequence.t_end]),
            )

            new_sequence = Sequence(
                inter_times=inter_times,
                t_start=sequence.t_start,
                t_end=sequence.t_end,
                x=sequence.x[keep_mask],
                y=sequence.y[keep_mask],
                mag=sequence.mag[keep_mask],
            )
            declustered_sequences.append(new_sequence)

        return (
            declustered_sequences[0]
            if n_samples == 1
            else batch.from_list(declustered_sequences)
        )


# %%
# testing the model
if __name__ == "__main__":
    from eq.data import Sequence, Batch
    import matplotlib.pyplot as plt
    
    t_start = 0.
    t_end = 1.
    
    inter_times = [0.5,0.5]
    
    test_sequence = Sequence(
        inter_times=torch.tensor(inter_times),
        t_start=t_start,
        t_end=t_end,
        x=torch.tensor([0]),
        y=torch.tensor([0]),
        mag=torch.tensor([1]),
    )
    test_batch = Batch.from_list([test_sequence])
    
    theta = np.linspace(0,2*np.pi,100)
    knots_init = [coordinate for coordinate in zip(np.sin(theta),np.cos(theta))] # unit circle
    
    mu = 1
    c = 1
    p = 2 
    k = 1
    alpha = 1
    d = 1
    q = 2
    
    model = ST_ETAS(
        mag_completeness=0,
        base_rate_init=mu,
        omori_c_init=c,
        omori_p_init=p,
        productivity_alpha_init=alpha,
        productivity_k_init=k,
        space_d_init=d,
        space_q_init=q,
        knots_init=knots_init,
    )
    
    fig, ax = plt.subplots(1,2,figsize=(6,3), dpi=200)
    ax[0].scatter(np.sin(theta),np.cos(theta),c=np.arange(100))
    ax[0].axhline(0., c='r')
    
    axb = ax[0].twinx()
    
    with torch.no_grad():
        x_eval = torch.linspace(-1, 1, 1000)
        y_eval = torch.zeros_like(x_eval)
        t_eval = torch.ones_like(x_eval)
        r = model.evaluate_intensity(test_sequence, t_eval, x_eval, y_eval)   
    
    axb.plot(x_eval, r)
    
    assert r[0] == mu+k/(0.5+c)**p * (1/np.exp(alpha) + d)**-q
    
    ax[0].set(
        aspect="equal"
    )

    with torch.no_grad():
        t_eval = torch.linspace(0, 1, 1000)
        x_eval, y_eval = 2 * [0 * torch.ones_like(t_eval)]
        r = model.evaluate_intensity(test_sequence, t_eval, x_eval, y_eval)    

    ax[1].plot(t_eval, r)
    
    plt.tight_layout()

    
    print(model.nll_loss(test_batch))
#%% 
if __name__ == "__main__":
    
    sequence_length = 100
    arrival_times = np.sort(np.random.rand(sequence_length))
    t_start = 0
    t_end = 1
    inter_times = np.diff(arrival_times, prepend=t_start, append=t_end)

    toy_sequence = Sequence(
        inter_times=torch.tensor(inter_times),
        t_start=t_start,
        t_end=t_end,
        x=torch.rand(sequence_length),
        y=torch.rand(sequence_length),
        mag=torch.tensor(np.random.exponential(size=sequence_length)) / 5,
    )

    batch = Batch.from_list([toy_sequence])

    model = ST_ETAS(
        base_rate_init=2000 / 4,
        mag_completeness=0,
    )

    def train_toy_model(model, batch, epochs=500):
        parameters = []
        running_loss = []
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

        for _ in range(epochs):
            optimizer.zero_grad()
            nll = model.nll_loss(batch).mean()
            nll.backward()
            optimizer.step()
            running_loss.append(nll.item())
            parameters.append(
                [
                    getattr(model, p).item()
                    for p in ["p", "c", "mu", "k", "alpha", "d", "q"]
                ]
            )

        parameters = np.array(parameters)
        _, ax = plt.subplots()
        ax.plot(running_loss)
        axb = ax.twinx()
        [
            axb.plot(parameters[:, i]/parameters[0,i], "--", label=f"{k}: {parameters[-1,i]:0.3f}")
            for i, k in enumerate(["p", "c", "mu", "k", "alpha", "d", "q"])
        ]
        axb.legend()
        return model, running_loss


# %%
# testing the intensity evaluation
if __name__ == "__main__":
    model = ST_ETAS(
        base_rate_init=10 / 4,
        mag_completeness=0,
        space_q_init=3,
        space_d_init=0.0001,
        productivity_k_init=0.00001,
    )
    
    with torch.no_grad():
        t_eval = torch.linspace(0, 0.1, 1000)
        x_eval, y_eval = 2 * [0.5 * torch.ones_like(t_eval)]
        r = model.evaluate_intensity(toy_sequence, t_eval, x_eval, y_eval)
        
        
    fig, ax = plt.subplots()
    ax.plot(t_eval, r)
    ax.set(
        xlabel="t",
        ylabel="intensity",
    )

    with torch.no_grad():
        x_eval, y_eval = [
            v.ravel()
            for v in torch.meshgrid(
                torch.linspace(0, 1, 100), torch.linspace(0, 1, 100), indexing="xy"
            )
        ]

        t_eval = 1 * torch.ones_like(x_eval)
        r = model.evaluate_intensity(toy_sequence, t_eval, x_eval, y_eval)
    fig, AX = plt.subplots(2, 1)
    ax = AX[0]
    ax.scatter(x_eval, y_eval, c=r.log(), s=5)
    ax.scatter(toy_sequence.x, toy_sequence.y, c="k", s=torch.exp(toy_sequence.mag))
    ax.axhline(0.5, c="r")
    ax.set(
        aspect="equal",
        xlabel="x",
        ylabel="y",
    )
    ax = AX[1]

    with torch.no_grad():
        x_eval = torch.linspace(0, 1, 1000)
        y_eval = 0.5 * torch.ones_like(x_eval)
        t_eval = 1 * torch.ones_like(x_eval)
        r = model.evaluate_intensity(toy_sequence, t_eval, x_eval, y_eval)
    ax.plot(x_eval, r)
    ax.set(
        xlabel="x (y=0.5)",
        yscale='log',
        ylabel="intensity",
    )
    plt.tight_layout()

#%%
# testing the declustering algorithm
if __name__ == "__main__":
    with torch.no_grad():
        declustere_sequence = model.decluster(toy_sequence)
    fig, AX = plt.subplots(2, 1, sharex=True, sharey=True)
    AX[0].scatter(toy_sequence.x, toy_sequence.y, c="k", s=torch.exp(toy_sequence.mag))
    AX[1].scatter(
        declustere_sequence.x,
        declustere_sequence.y,
        c="r",
        s=torch.exp(declustere_sequence.mag),
    )
    for ax, seq, name in zip(
        AX, [toy_sequence, declustere_sequence], ["original", "declustered"]
    ):
        ax.set(
            aspect="equal",
        )
        print(len(seq))
        ax.legend([f"{len(seq)}, {name}"], loc="upper left", bbox_to_anchor=(1, 1))
        

# %%
if __name__ == "__main__":
    from pathlib import Path
    from eq.catalogs.japan_benchmark import JapanBenchmark
    data_dir = Path(eq.__path__[0]).parent/"data"

    catalog = JapanBenchmark()
    
    batch = next(iter(catalog.test.get_dataloader()))
    x_range = (batch.x[0][:-1].min(), batch.x[0][:-1].max())
    y_range = (batch.y[0][:-1].min(), batch.y[0][:-1].max())
    knots_init = [
        [x_range[0], y_range[0]],
        [x_range[0], y_range[1]],
        [x_range[1], y_range[1]],
        [x_range[1], y_range[0]],
        [x_range[0], y_range[0]],
    ] # these knots are then subdivided into a series of knots for the spatial integration

    model = ST_ETAS(
        base_rate_init= 1e-3,
        mag_completeness=catalog.metadata["mag_completeness"],
        space_d_init=0.01,
        productivity_k_init = 0.01,
        omori_p_init=1.3,
        knots_init=knots_init,
    )

    model, running_loss = train_toy_model(model, batch, epochs=10000)
    
    
#%% testing the sampling algorithm
if __name__ == "__main__":
    
    t_start = 1500
    duration = 2*365
    
    past_seq = catalog.test[0].get_subsequence(0, t_start)
    fig, ax = plt.subplots()
    ax.plot(
        past_seq.arrival_times.numpy(), 
        np.arange(len(past_seq.arrival_times.numpy())),
        c='k',
    )
    
    axb = ax.twinx()
    axb.scatter(past_seq.arrival_times.numpy(), past_seq.mag.numpy(), s=2)
    
    for i in range(10):
        sample = model.sample(
            batch_size = 1,       # number of samples
            duration=duration,       # days
            random_state=np.random.randint(100000),
            past_seq=past_seq,
            t_start=past_seq.t_end, # catalog.test[0].t_end,
        )
        
        ax.plot(
            sample.arrival_times.numpy()[0], 
            np.arange(len(sample.arrival_times.numpy()[0])) + len(past_seq.arrival_times.numpy()),
            c='grey',
            alpha=0.5,
        )
    
    fig, ax = plt.subplots()
    ax.scatter(
        past_seq.x, past_seq.y, 
        s=(past_seq.mag - catalog.metadata["mag_completeness"] + 2).exp(),
        c=past_seq.arrival_times,
        vmax=t_start + duration,
        marker='s',
    )
    cax = ax.scatter(
        sample.x[0][:-1], sample.y[0][:-1], 
        s=(sample.mag[0][:-1] - catalog.metadata["mag_completeness"] + 2).exp(),
        c='r',
        vmin=0,
    )
    
    cb = plt.colorbar(cax)    
    cb.ax.axhline(t_start,c='r')
    
    

# %%
