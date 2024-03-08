# A pytorch lightning implementation of a space time ETAS model: more than you wanted to know


## Review of the ETAS model

The Epidemic Type Aftershock Sequence (ETAS) model is a stochastic model for the occurrence of earthquakes. It a marked temporal point process that yields a conditional intensity, or hazard function, from the history of observations. 

In general, an ETAS model takes the form:

$$ \lambda(\mathcal{H_t}) = \mu + \sum_{i=1}^{N(t)} \nu_i $$ 

where $\lambda$ is the conditional intensity function with units of earthquake per time. $\mu$ is a background rate of earthquakes. $N(t)$ is the number of events that have occurred up to time $t$. $\phi_i$ is the rate of aftershocks from the $i$-th event. The aftershock rate is a sum of kernels, one for each event, that decay with time since the event. The ETAS model is a marked point process. Marks can include the magnitude and location of events. The magnitude of an event is drawn from a magnitude distribution, which is typically a Gutenberg-Richter distribution. In this way we can model the spatiotemporal occurrence of earthquakes separately from the magnitudes of events. This is a basic model outline, and there are many variations on this theme. For instance the backgroun rate may vary in space or time, the kernel may have many difference forms. Finally, it is also common to explicitely include limitations on event detection in the model.

For instance the following form of the ETAS model is cannonical (Ogata, 1988):

$$ \lambda^*(t|\mathcal{H_t}) = \mu + \sum_{i=1}^{N(t)} \frac{k10^{\alpha(M_i-Mc)}}{(c + t - t_i)^p} $$

where $N(t)$ is the number of events that have occurred up to time $t$, $t_i$ is the time of the $i^{th}$ event, and $k$, $\alpha$, $\mu$, $p$ and $c$ are positive parameters. The first term is the background rate, and the second term is the sum of the aftershock rates. The aftershock rate is a sum of kernels, one for each event, that decay with time since the event. The ETAS model is a marked point process, where the marks are the magnitudes of the events. The magnitude of an event is drawn from a magnitude distribution, which is typically a Gutenberg-Richter distribution.

Earthquakes cluster strongly in space. It may be desirable to both model the evolution of seismicity in time and in space:

$$ \lambda(t,x,y|\mathcal{H}_t) = \lim_{\Delta t, \Delta x, \Delta y \rightarrow 0} \frac{P_{\Delta t, \Delta x, \Delta} y(t,x,y|\mathcal{H_t})}{\Delta t, \Delta x, \Delta y} $$

where $x, y$ are the locations of the $i^{th}$ event. This is the space-time ETAS model.

$$ \lambda^*(t,x,y|\mathcal{H_t}) = \mu + \sum_{i=1}^{N(t)} g(t-t_i,x-x_i, y-y_i; M_i)$$

where $x, y$ are the locations of the $i^{th}$ event. This is the space-time ETAS model. 

In all cases, model parameters are selected to optimize the log-likehood of the data. The log-likelihood is given by:

$$ \log L = \sum_{i=1}^{N(t)} \log \lambda^*_i - \int_{T} \int_S \lambda^*dt $$

Some small notes here. The sum of the intensity function for each events implies a double sum. This implies that the log-likehood function can be quite computationally expensive to compute. Particularly for large catalogs. Also note that, depending on the kernel that is selected, the integral function may not have an analytical solution. In this case, the integral must be approximated numerically. 

## Implementation details

We implement the ETAS model using PyTorch Lightning. This allows us to easily train the model on a GPU. 

We created a general class for TPP models using a PyTorch Lightning module. This class is called `TPPModel`. This class is a subclass of `pl.LightningModule`. The `TPPModel` class has the following key methods:

```python
class TPPModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()

    def nll_loss(self, batch: eq.data.Batch) -> torch.Tensor:
        """
        Compute negative log-likelihood (NLL) for a batch of event sequences.

        Args:
            batch: Batch of padded event sequences.

        Returns:
            nll: NLL of each sequence, shape (batch_size,) or dict with multiple NLL each with shape (batch_size)
        """
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        total_loss = self.step(batch, "train")
        return total_loss

    def validation_step(self, batch, batch_idx):
        total_loss = self.step(batch, "val", no_grad=True)
        return total_loss

    def test_step(self, batch, batch_idx, dataset_idx=None):
        total_loss = self.step(batch, "test", no_grad=True)
        return total_loss
    
    def configure_optimizers(self):
        if hasattr(self, "learning_rate"):
            lr = self.learning_rate
        else:
            lr = 1e-2
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        return optimizer

```

The key thing to note here is that our space time etas model is a subclass of `TPPModel`. This means that we will create a class that inherits all of the methods of `TPPModel`. We will then override the `nll_loss` method to compute the negative log-likelihood of the data. For each training step, the model will receive a batch of data. In general, for point processes it can be interesting to train simultaneously on multiple sequences. So a batch of data is a set of sequences (often, for our puroposes, it will be just one sequence). Each sequence has x,y,t,M for earch event as well as a sequence start time, an end time, a time at which the computation of the nll will start. Using the recast library, here is an example setting up a batch of data:

```python
sequence_length = 2000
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
    mag=torch.tensor(np.random.exponential(size=sequence_length)),
)
    
batch = Batch.from_list([toy_sequence])
```

Thats all we need to do to train a model! (basically)

Unfortunately, things will get spicy... 

First off we define our model parameters:
```python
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
        productivity_k_init: float = 0.01,
        productivity_alpha_init: float = 1.0,
        space_d_init: float = 0.5,
        space_q_init: float = 2.0,
        richter_b: float = 1.0,
        mag_completeness: float = 2.0,
        knots_init: list = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]],
        number_of_knots: int = 100,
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
        dist = np.sqrt(np.diff(knots,axis=0)**2).sum(axis=1)
        u = np.cumsum(dist)
        u = np.hstack([[0],u])
        t = np.linspace(0,u.max(),number_of_knots)
        dense_knots = np.array([np.interp(t, u, knots[:,i]) for i in range(2)]).T
        area = 0.5*np.abs(
            np.dot(knots[:,0],np.roll(knots[:,1],1))-np.dot(knots[:,1],np.roll(knots[:,0],1))
        ) # shoelace formula
        
        self.register_buffer(
            "knots", torch.tensor(dense_knots)
        ) 
        
        self.register_buffer(
            "area", torch.tensor(area)
        )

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
```

Ok a few things happened here.

1. *Why take the log of the parameters?* We take the log of the parameters because we want to ensure that they are positive. We can do this by optimizing the log of the parameters and then exponentiating them to get the actual parameters, hence all the `@property` decorators. When using `model.p` for instance we are actually getting `torch.exp(model.log_p)`. 
1. *Why use `nn.Parameter`?* We use `nn.Parameter` because we want to optimize these parameters. `nn.Parameter` is a PyTorch class that allows us to do this.
1. *What is `self.register_buffer`?* We use `self.register_buffer` to register tensors that are not parameters but that we want to keep track of. In this case we register the magnitude of completeness and the b value of the Gutenberg-Richter distribution. We also register the knots and area of the spatial region. We use `self.register_buffer` because we want to keep track of these tensors but we don't want to optimize them.
1. *What the hell are knots?* We will come back to this, but for now just think of knots as the vertices of a polygon that defines the spatial region. We will use these knots for the numerical integration of the spatial kernel. 

Next we need to calculate the nll_loss. This is the negative log-likelihood of the model. We will use this to train the model. The nll_loss is defined as follows:

```python
def nll_loss(self, batch: eq.data.Batch) -> torch.Tensor:
    """
        Compute negative log-likelihood (NLL) for a batch of event sequences.

        Args:
            batch: Batch of padded event sequences.

        Returns:
            nll: NLL of each sequence, shape (batch_size,)
    """
```

Here we are given a batch of event sequences and we need to compute the nll for each sequence. As shown earlier the nll has two components: double sum and the intregral. We now introduce our chosen kernel:


$$ g(t,x,y; M) = \frac{k}{(c + t)^p} \left(\frac{x^2 + y^2}{e^{\alpha(M-M_c)}} + d\right)^{-q} $$

and compute the double sum with respect to the conditional intensity function. Note that throughout, I use the shorthand `B` for batch size, `L` for sequence length, `S` for the number of events for which we need to compute the intensity and `K` for the number of knots. Keep in mind that we are doing this for all sequences in the batch and for this to work properly in pytorch, everything needs to be done with tensor algebra. So no if statements, no for-loops.

```python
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
    / np.exp(self.alpha * (batch.mag - self.M_c))).unsqueeze(-2)
    + self.d
).pow(
    -self.q
)  # (B, S, L)

# productivity[0, j] = expected number of aftershocks after event t_j
productivity = self.k * np.exp(
    self.alpha * (batch.mag - self.M_c)
)  # (B, L) 

log_intensity = (
    torch.log(
        (omori * space_kernel * productivity.unsqueeze(-2) * prev_mask).sum(-1)
        + self.mu
    )
    * intensity_mask
).sum(-1)
```

Unfortunately for the preferred spatial kernel we consider here, there is not an analytical solution to the integral. We approximate the integral numerically. We integrate the kernel in radial slices. The integral approximation is provided by equation 2.7 in Ogata (1998):

$$ \int_T\int_A\lambda(t,x_i,y_i;M_i)dtdydx \approx  \mu T |A| + \sum_{i=1}^n \int_0^{T-t_i} \frac{k}{(t+c)^p}dt \times \sum_{k-1}^K S_k(x_i,y_i;M_i) \frac{\Delta_k}{2\pi} $$

where $T$ is the length of the sequence, $|A|$ is the area of the spatial region, $n$ is the number of events in the sequence, $k$ is the number of knots, $S_k$ is the radial integral of the kernel with $\Delta_k$ being the angle of the wedge formed by the $k^{th}$ and $k+1^{th}$ knots. So for the selected space kernel we have:

$$ S_k(x_i,y_i;M_i) = \frac{\pi e^{\alpha(M_i-M_c)}}{1-q} \left[ \left( \frac{r_k^2}{e^{\alpha(M_i-M_c)}} + d \right)^{1-q} - d^{1-q} \right] $$

where $d$ is the characteristic length scale of the kernel and $q$ is the power-law exponent.

We will break the log-likelihood calculation into parts.  

The first term is easy:

```python
(batch.t_end - batch.t_nll_start) * self.mu * self.area
```

The second term is relatively straightforward. Note that as long as $p$ is not equal to 1, we have an analytical solution for the integral:

```python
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
```
Although $p$ is often close to 1, it is not exactly 1. Therefore we do not deal with the case of $p=1$. In practice this does not seem to be an issue as long as we do not initiate the model with $p=1$.

The third term is trickier:

For each region $A_k^{(i)}$ we measure the radial distance between the earthquake and the knots $r_k^{(i)}$ along with the angle between consecutive knots. The implementation details for this are not included in Ogata 1998 and left to the readers imagination. My approach is:

$$ \Delta^{(i)}_k = \arccos \left( \frac{r_k^{(i)} \cdot r_{k+1}^{(i)}}{|r_k^{(i)}||r_{k+1}^{(i)}|} \right) $$

and

$$ r_k^{(i)} = 0.5 (\Delta r^{(i)}_k + \Delta r^{(i)}_{k+1}) $$

where $\Delta r_k^{(i)}$ is the vector from the $i^{th}$ earthquake to the $k^{th}$ knot. This is implemented as follows:

```python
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
```

Now we can calculate the third term:

```python
S_k = (
    math.pi
    * torch.exp(self.alpha * (batch.mag - self.M_c))
    / one_minus_q
    * (
        (
        - self.d.pow(one_minus_q)
    )
)  # (B, K-1, L)
# space_integral[0, j] = sum(S_k * delta_k) 
# where S_k is space integral in a radial sector
space_integral = (S_k * delta_k / (2 * math.pi)).sum(dim=-2)  # (B, L)

```

Putting it all together:

```python
survival_mask = get_mask(
    batch.inter_times,
    start_idx=torch.zeros_like(batch.start_idx),
    end_idx=batch.end_idx,
)
integral = (omori_int * productivity * space_integral * survival_mask).sum(-1)
integral += (
    (batch.t_end - batch.t_nll_start) * self.mu * self.area
) 
```

to return the time averaged log-likelihood for each sequence in the batch:
```python
return (-log_intensity + integral) / (batch.t_end - batch.t_nll_start)  # (B,)
```

## Tests and examples

### Estimation (training)

Here is minimal example of how to train the model:

```python
from eq.data import Sequence, Batch
import numpy as np
import matplotlib.pyplot as plt
sequence_length = 2000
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
    mag=torch.tensor(np.random.exponential(size=sequence_length)),
)
    
batch = Batch.from_list([toy_sequence])
def train_toy_model(model, batch, epochs=1000):
    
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
    fig, ax = plt.subplots()
    ax.plot(running_loss)
    axb = ax.twinx()
    [
        axb.plot(parameters[:, i], "--", label=f"{k}: {parameters[-1,i]:0.3f}")
        for i, k in enumerate(["p", "c", "mu", "k", "alpha", "d", "q"])
    ]
    axb.legend()
    return model,running_loss
```

In this case we expect that the model will drive contribution of the kernel down in favor of a higher background rate. Conveniently, since the domain area is 1 we can predict the negative log-likelihood of the generative model for this sequence simply:

$$ \log L = N \log \mu - \mu T = 2000 \times \log 2000 - 2000 \times 1 \approx 13201.804...$$

Running the above yields nlls within one unit of this value.

### Declustering

A common motivation for evaluating an ETAS model is to decluster a catalog. There are many different declustering algorithms. Here we will use a stochastic approach. We first train a model on a catalog, then we sample from the model to generate a synthetic catalog. We then evaluate the ratio $\mu / \lambda$ for each event in the catalog and compare it to a random number drawn from a uniform distribution. If the ratio is greater than the random number, we keep the event, otherwise we discard it. Note that for events in an aftershock sequences $\mu \ll \lambda$ and therefore are more likely to be discarded. 

```python
from eq.catalogs.white import White
catalog = White(mag_completeness=2.0)
    
batch = next(iter(catalog.train.get_dataloader()))
x_range = (batch.x[0][:-1].min(), batch.x[0][:-1].max())
y_range = (batch.y[0][:-1].min(), batch.y[0][:-1].max())
knots_init = [
    [x_range[0],y_range[0]],
    [x_range[0],y_range[1]],
    [x_range[1],y_range[1]],
    [x_range[1],y_range[0]],
    [x_range[0],y_range[0]],
]
    
model = ST_ETAS(
    base_rate_init=len(batch) / (batch.t_end - batch.t_start) / 10**8,
    mag_completeness=2.0,
    knots_init=knots_init,
)
    
model,running_loss = train_toy_model(model, batch, epochs=1000)
```

### Forecasting and sampling

We can provide simulated outcomes by sampling from the model. To do so we leverage the fact that the ETAS model can be represented as a graphical tree, wherein each earthquake has its offspring. This approach guaranties efficienta and exact sampling. The following pseudocode illustrates how to sample from the model:


*Step 1: Generate the background catalog as a Poisson process with the background intensity*

*Step 2: Take the background catalog as the first generetion*

*Step 3: For the last generations of events sample the number of offspring of the parent background catalog as a poisson random number based on the productivity relationship.*

*Step 4: For each offspring, sample the event timing from the Omori's law, the location of the location kernel and the magnitude from the productivite relationship.*

*Step 5: Repeat step 3 and 4 for each generation until the desired number of generations is reached.*

Complications or biases can arise when simulating over a finite temporal-magnitude-space window. 

```python
    
    
## References

Yosihiko Ogata (1988) Statistical Models for Earthquake Occurrences and Residual Analysis for Point Processes, Journal of the American Statistical Association, 83:401, 9-27, DOI: 10.1080/01621459.1988.10478560

Ogata, Y. (1998). Space-time point-process models for earthquake occurrences. Annals of the Institute of Statistical Mathematics, 50, 379-402.