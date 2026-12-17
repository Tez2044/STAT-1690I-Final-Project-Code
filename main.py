"""
Final Project 
Undergraduate Version - Tiziano Pardo
STAT 1690I/2690I

Python Code
"""

#########################
### SIMULATION SET UP ### 
#########################

# Import Basic Libraries
import numpy as np
import time 
import pandas as pd
import matplotlib.pyplot as plt

# Define the Objective Associated with a Single Observation
def local_objective(a_i, lam, pi_i, g_i, n,
                    sigma2, tau_u2, tau_beta2):

    m0, m1 = lam

    residual = pi_i - m0 - m1 * g_i - a_i

    likelihood = residual**2 / (2 * sigma2)

    local_prior = a_i**2 / (2 * tau_u2)

    global_prior = (
        (m0**2 + m1**2) / (2 * n * tau_beta2)
    )

    return likelihood + local_prior + global_prior

# Define the Full Objective Function
def objective(phi, lam, pi, g,
              sigma2, tau_u2, tau_beta2):

    n = len(pi)
    m0, m1 = lam

    residual = pi - m0 - m1 * g - phi

    likelihood = residual**2 / (2 * sigma2)

    local_prior = phi**2 / (2 * tau_u2)

    global_prior = (
        np.sum(lam**2) / (2 * n * tau_beta2)
    )

    return np.mean(
        likelihood + local_prior + global_prior
    )

#########################
#### PD-VI Algorithm #### 
#########################

# Primal and Dual Updates (Oracle I)
def oracle_I(pi_i, g_i, lambda_0, mu_i, eta,
             n, sigma2, tau_u2, tau_beta2):

    # Construct the predictor vector
    x_i = np.array([1.0, g_i])

    # Identity matrix
    I = np.eye(2)

    V = sigma2 + tau_u2

    # ----- Primal update -----

    A = (
        np.outer(x_i, x_i) / V
        + I / (n * tau_beta2)
        + I / eta
    )

    b = (
        x_i * pi_i / V
        - mu_i
        + lambda_0 / eta
    )

    # Update the local copy of global parameters
    lambda_i_new = np.linalg.solve(A, b)

    # Update the observation-specific shock mean
    phi_i_new = (
        tau_u2 / V
        * (pi_i - x_i @ lambda_i_new)
    )

    # ----- Dual update -----

    mu_i_new = (
        mu_i
        + (lambda_i_new - lambda_0) / eta
    )

    return phi_i_new, lambda_i_new, mu_i_new

# PD-VI Algorithm
def pd_vi(pi, g, eta, batch_size, T,
          sigma2, tau_u2, tau_beta2, seed=1690):

    rng = np.random.default_rng(seed)
    n = len(pi)

    # ----- Initialization -----

    lambda_0 = np.zeros(2)
    lambda_local = np.zeros((n, 2))
    phi = np.zeros(n)
    mu = np.zeros((n, 2))
    h = np.zeros(2)

    objective_history = []
    consensus_history = []
    time_history = []

    optimization_time = 0.0

    # ----- Main optimization loop -----

    for t in range(T):

        iteration_start = time.perf_counter()

        # Randomly select a mini-batch
        S = rng.choice(
            n, size=batch_size, replace=False
        )

        # Preserve the previous global parameter
        lambda_old = lambda_0.copy()

        # Local primal-dual updates
        for i in S:

            phi[i], lambda_local[i], mu[i] = oracle_I(
                pi[i], g[i], lambda_old, mu[i], eta,
                n, sigma2, tau_u2, tau_beta2
            )

        # Update correction term
        h += np.sum(
            lambda_local[S] - lambda_old, axis=0
        ) / n

        # Update global parameter
        lambda_0 = (
            np.mean(lambda_local[S], axis=0) + h
        )

        optimization_time += (
             time.perf_counter() - iteration_start
      )

        # ----- Record diagnostics -----

        loss = objective(
            phi, lambda_0, pi, g,
            sigma2, tau_u2, tau_beta2
        )

        consensus = np.sqrt(
            np.mean(
                np.sum(
                    (lambda_local - lambda_0)**2,
                    axis=1
                )
            )
        )

        objective_history.append(loss)
        consensus_history.append(consensus)
        time_history.append(optimization_time)

    return {
        "lambda": lambda_0,
        "phi": phi,
        "lambda_local": lambda_local,
        "mu": mu,
        "h": h,
        "objective": np.array(objective_history),
        "consensus": np.array(consensus_history),
        "time": np.array(time_history)
    }

#########################
### P²D-VI Algorithm ###
#########################

# Primal and Dual Updates (Oracle II)
def oracle_II(pi_i, g_i, lambda_0, mu_i, eta_blocks,
              n, sigma2, tau_u2, tau_beta2):

    # Construct the predictor vector
    x_i = np.array([1.0, g_i])

    I = np.eye(2)
    V = sigma2 + tau_u2

    # Construct block preconditioning matrix
    D_eta = np.diag(1.0 / np.asarray(eta_blocks))

    # ----- Primal update -----

    A = (
        np.outer(x_i, x_i) / V
        + I / (n * tau_beta2)
        + D_eta
    )

    b = (
        x_i * pi_i / V
        - mu_i
        + D_eta @ lambda_0
    )

    lambda_i_new = np.linalg.solve(A, b)

    phi_i_new = (
        tau_u2 / V
        * (pi_i - x_i @ lambda_i_new)
    )

    # ----- Dual update -----

    mu_i_new = (
        mu_i
        + D_eta @ (lambda_i_new - lambda_0)
    )

    return phi_i_new, lambda_i_new, mu_i_new

# Step Size Calculation
def calculate_step_sizes(g, sigma2, tau_u2,
                         tau_beta2, c=0.01):

    n = len(g)

    L = 0.0
    L_blocks = np.zeros(2)

    prior_hessian = np.diag([
        1 / tau_u2,
        1 / (n * tau_beta2),
        1 / (n * tau_beta2)
    ])

    for g_i in g:

        w = np.array([1.0, 1.0, g_i])

        H_i = (
            np.outer(w, w) / sigma2
            + prior_hessian
        )

        # Uniform Lipschitz constant
        L = max(
            L, np.linalg.eigvalsh(H_i)[-1]
        )

        # Block-specific Lipschitz constants
        row_norms = np.linalg.norm(
            H_i[1:, :], axis=1
        )

        L_blocks = np.maximum(
            L_blocks, row_norms
        )

    # PD-VI step size
    eta_pd = c / L

    # P²D-VI block-specific step sizes
    eta_p2d = c / L_blocks

    return eta_pd, eta_p2d

# P²D-VI Algorithm
def primal_dual_vi(pi, g, eta, batch_size, T,
                   sigma2, tau_u2, tau_beta2,
                   seed=1690, preconditioned=False):

    rng = np.random.default_rng(seed)
    n = len(pi)

    # ----- Initialization -----

    lambda_0 = np.zeros(2)
    lambda_local = np.zeros((n, 2))
    phi = np.zeros(n)
    mu = np.zeros((n, 2))
    h = np.zeros(2)

    objective_history = [
        objective(
            phi, lambda_0, pi, g,
            sigma2, tau_u2, tau_beta2
        )
    ]

    consensus_history = [0.0]
    time_history = [0.0]

    optimization_time = 0.0

    # ----- Main optimization loop -----

    if preconditioned:
        oracle = oracle_II
    else:
        oracle = oracle_I

    for t in range(T):

        iteration_start = time.perf_counter()

        # Randomly select a mini-batch
        S = rng.choice(
            n, size=batch_size, replace=False
        )

        # Preserve the previous global parameter
        lambda_old = lambda_0.copy()

        # Local primal-dual updates
        for i in S:

            phi[i], lambda_local[i], mu[i] = oracle(
                pi[i], g[i], lambda_old, mu[i], eta,
                n, sigma2, tau_u2, tau_beta2
            )

        # Update correction term
        h += np.sum(
            lambda_local[S] - lambda_old, axis=0
        ) / n

        # Update global parameter
        lambda_0 = (
            np.mean(lambda_local[S], axis=0) + h
        )

        optimization_time += (
            time.perf_counter() - iteration_start
      )

        # ----- Record diagnostics -----

        loss = objective(
            phi, lambda_0, pi, g,
            sigma2, tau_u2, tau_beta2
        )

        consensus = np.sqrt(
            np.mean(
                np.sum(
                    (lambda_local - lambda_0)**2,
                    axis=1
                )
            )
        )

        objective_history.append(loss)
        consensus_history.append(consensus)
        time_history.append(optimization_time)

    return {
        "lambda": lambda_0,
        "phi": phi,
        "lambda_local": lambda_local,
        "mu": mu,
        "h": h,
        "objective": np.array(objective_history),
        "consensus": np.array(consensus_history),
        "time": np.array(time_history)
    }

#########################
#### ADAM ALGORITHM #####
#########################

def adam_vi(pi, g, alpha, batch_size, T,
            sigma2, tau_u2, tau_beta2, seed=1690,
            beta1=0.9, beta2=0.999, eps=1e-8):

    rng = np.random.default_rng(seed)
    n = len(pi)

    # ----- Initialization -----

    theta = np.zeros(n + 2)

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    grad = np.zeros_like(theta)

    objective_history = [
    objective(
        theta[:n], theta[n:], pi, g,
        sigma2, tau_u2, tau_beta2
        )
    ]

    time_history = [0.0]

    optimization_time = 0.0

    # ----- Main optimization loop -----

    for t in range(1, T + 1):

        start = time.perf_counter()

        # Select mini-batch
        S = rng.choice(
            n, size=batch_size, replace=False
        )

        # Separate local and global parameters
        phi = theta[:n]
        lam = theta[n:]

        # Calculate residual
        residual = (
            pi[S]
            - lam[0]
            - lam[1] * g[S]
            - phi[S]
        )

        # ----- Calculate stochastic gradients -----

        grad.fill(0.0)

        # Local parameter gradients
        grad[S] = (
            -residual / sigma2
            + phi[S] / tau_u2
        ) / batch_size

        # Global intercept gradient
        grad[n] = (
            -np.mean(residual) / sigma2
            + lam[0] / (n * tau_beta2)
        )

        # Global slope gradient
        grad[n + 1] = (
            -np.mean(g[S] * residual) / sigma2
            + lam[1] / (n * tau_beta2)
        )

        # ----- Adam updates -----

        m = beta1 * m + (1 - beta1) * grad

        v = beta2 * v + (1 - beta2) * grad**2

        # Bias correction
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)

        # Parameter update
        theta -= (
            alpha * m_hat
            / (np.sqrt(v_hat) + eps)
        )

        optimization_time += (
            time.perf_counter() - start
        )

        # ----- Record diagnostics -----

        objective_history.append(
            objective(
                theta[:n], theta[n:], pi, g,
                sigma2, tau_u2, tau_beta2
            )
        )

        time_history.append(optimization_time)

    return {
        "lambda": theta[n:].copy(),
        "phi": theta[:n].copy(),
        "objective": np.array(objective_history),
        "time": np.array(time_history)
    }

#########################
### EXACT SOLUTION ######
#########################

def exact_solution(pi, g, sigma2,
                   tau_u2, tau_beta2):

    n = len(pi)

    X = np.column_stack([
        np.ones(n), g
    ])

    V = sigma2 + tau_u2

    # Calculate the exact global parameters
    A = (
        X.T @ X
        + (V / tau_beta2) * np.eye(2)
    )

    b = X.T @ pi

    lambda_star = np.linalg.solve(A, b)

    # Calculate the exact local parameters
    phi_star = (
        tau_u2 / V
        * (pi - X @ lambda_star)
    )

    # Calculate the optimal objective value
    f_star = objective(
        phi_star, lambda_star, pi, g,
        sigma2, tau_u2, tau_beta2
    )

    return lambda_star, phi_star, f_star

# Calculate the Optimal Variational Variances
def variational_variances(g, sigma2,
                          tau_u2, tau_beta2):

    n = len(g)

    v_local = 1 / (
        1 / sigma2 + 1 / tau_u2
    )

    v_beta0 = 1 / (
        n / sigma2 + 1 / tau_beta2
    )

    v_beta1 = 1 / (
        np.sum(g**2) / sigma2
        + 1 / tau_beta2
    )

    return v_local, v_beta0, v_beta1

#########################
### CORRECTNESS CHECK ###
#########################

# Small test dataset
g_test = np.array([-2.0, 0.0, 1.0, 3.0])
pi_test = np.array([1.0, 2.0, 2.5, 4.0])

# Model parameters
sigma2_test = 1.0
tau_u2_test = 1.0
tau_beta2_test = 10.0

# Algorithm parameters
batch_size_test = 2
T_test = 30000

# Calculate step sizes
eta_pd_test, eta_p2d_test = calculate_step_sizes(
    g_test,
    sigma2_test,
    tau_u2_test,
    tau_beta2_test
)

# Calculate the analytical optimum
lambda_star, phi_star, f_star = exact_solution(
    pi_test,
    g_test,
    sigma2_test,
    tau_u2_test,
    tau_beta2_test
)

# Run PD-VI
test_pd = primal_dual_vi(
    pi_test, g_test,
    eta_pd_test,
    batch_size_test, T_test,
    sigma2_test, tau_u2_test, tau_beta2_test,
    seed=1690,
    preconditioned=False
)

# Run P²D-VI
test_p2d = primal_dual_vi(
    pi_test, g_test,
    eta_p2d_test,
    batch_size_test, T_test,
    sigma2_test, tau_u2_test, tau_beta2_test,
    seed=1690,
    preconditioned=True
)

# Compare both algorithms to the exact solution
print("Exact solution:", lambda_star)
print("Exact objective:", f_star)

for name, result in [
    ("PD-VI", test_pd),
    ("P²D-VI", test_p2d)
]:

    parameter_error = np.linalg.norm(
        result["lambda"] - lambda_star
    )

    local_error = np.linalg.norm(
        result["phi"] - phi_star
    )

    objective_gap = (
        result["objective"][-1] - f_star
    )

    consensus_error = result["consensus"][-1]

    print(f"\n{name}")
    print("Estimated parameters:", result["lambda"])
    print("Global parameter error:", parameter_error)
    print("Local parameter error:", local_error)
    print("Objective gap:", objective_gap)
    print("Consensus residual:", consensus_error)

    # Verify convergence to the analytical solution
    assert parameter_error < 1e-5
    assert local_error < 1e-5
    assert abs(objective_gap) < 1e-8
    assert consensus_error < 1e-6

print("\n PD-VI and P^2D-VI checks passed.")

# Adam correctness check
test_adam = adam_vi(
    pi_test, g_test,
    0.01,
    len(pi_test),
    5000,
    sigma2_test,
    tau_u2_test,
    tau_beta2_test
)

assert np.linalg.norm(
    test_adam["lambda"] - lambda_star
) < 1e-5

assert np.linalg.norm(
    test_adam["phi"] - phi_star
) < 1e-5

assert abs(
    test_adam["objective"][-1] - f_star
) < 1e-8

print("Adam full-batch correctness check passed.")

#########################
### SIMULATION DESIGN ###
#########################

# Sample Size
n = 500

# True Phillips Curve Parameters
beta0_true = 2.0
beta1_reference = -0.5

# Model Variances
sigma2 = 0.25
tau_u2 = 1.0
tau_beta2 = 10.0

# Optimization Parameters
batch_size = 20
T = 10000
c = 0.01

# Adam Learning Rate
adam_alpha = 0.01

# Conditioning Settings
scales = [1, 3, 10]

# Randomized Repetitions
seeds = [1690, 1691, 1692, 1693, 1694]

# Generate Synthetic Phillips Curve Data
def generate_data(n, scale, beta0_true,
                  beta1_reference, sigma2,
                  tau_u2, seed=1690):

    rng = np.random.default_rng(seed)

    # Standardized economic slack
    z = rng.normal(0, 1, size=n)

    # Rescale economic slack
    g = scale * z

    # Adjust slope to preserve the economic signal
    beta1_true = beta1_reference / scale

    # Generate local economic shocks
    u = rng.normal(
        0, np.sqrt(tau_u2), size=n
    )

    # Generate observation noise
    epsilon = rng.normal(
        0, np.sqrt(sigma2), size=n
    )

    # Generate observed inflation
    pi = (
        beta0_true
        + beta1_true * g
        + u
        + epsilon
    )

    # Store true global parameters
    beta_true = np.array([
        beta0_true, beta1_true
    ])

    return pi, g, u, beta_true

# Calculate the Gobal Condition umber
def condition_number(g, sigma2,
                     tau_u2, tau_beta2):

    n = len(g)

    # Design matrix
    X = np.column_stack([
        np.ones(n), g
    ])

    V = sigma2 + tau_u2

    # Hessian of the profiled global objective
    H = (
        (X.T @ X) / (n * V)
        + np.eye(2) / (n * tau_beta2)
    )

    # Calculate Hessian eigenvalues
    eigenvalues = np.linalg.eigvalsh(H)

    # Calculate the condition number
    kappa = eigenvalues[-1] / eigenvalues[0]

    return kappa

#########################
### RUN AN EXPERIMENT ###
#########################

def run_experiment(scale, seed):

    # Generate synthetic dataset
    pi, g, u_true, beta_true = generate_data(
        n, scale, beta0_true,
        beta1_reference, sigma2,
        tau_u2, seed
    )

    # Calculate condition number
    kappa = condition_number(
        g, sigma2, tau_u2, tau_beta2
    )

    # Calculate step sizes
    eta_pd, eta_p2d = calculate_step_sizes(
        g, sigma2, tau_u2,
        tau_beta2, c=c
    )

    # Calculate analytical optimum
    lambda_star, phi_star, f_star = exact_solution(
        pi, g, sigma2,
        tau_u2, tau_beta2
    )

    # Run PD-VI
    results_pd = primal_dual_vi(
        pi, g, eta_pd, batch_size, T,
        sigma2, tau_u2, tau_beta2,
        seed=seed,
        preconditioned=False
    )

    # Run P²D-VI
    results_p2d = primal_dual_vi(
        pi, g, eta_p2d, batch_size, T,
        sigma2, tau_u2, tau_beta2,
        seed=seed,
        preconditioned=True
    )

    # Run Adam
    results_adam = adam_vi(
        pi, g, adam_alpha, batch_size, T,
        sigma2, tau_u2, tau_beta2,
        seed=seed
    )

    # Store all relevant information
    return {
        "scale": scale,
        "seed": seed,
        "condition_number": kappa,

        "pi": pi,
        "g": g,
        "u_true": u_true,
        "beta_true": beta_true,

        "lambda_star": lambda_star,
        "phi_star": phi_star,
        "f_star": f_star,

        "eta_pd": eta_pd,
        "eta_p2d": eta_p2d,

        "PD-VI": results_pd,
        "P2D-VI": results_p2d,
        "Adam": results_adam,
        "adam_alpha": adam_alpha
    }

#########################
## RUN ALL SIMULATIONS ##
#########################

all_results = []

for scale in scales:

    for seed in seeds:

        print(
            f"Running scale={scale}, "
            f"seed={seed}"
        )

        result = run_experiment(scale, seed)

        all_results.append(result)

        print(
            "Condition number:",
            result["condition_number"]
        )

print("\nAll simulations completed.")

#########################
######## RESULTS ########
#########################

summary_rows = []

for result in all_results:

    # Extract experimental information
    scale = result["scale"]
    seed = result["seed"]
    kappa = result["condition_number"]

    f_star = result["f_star"]
    lambda_star = result["lambda_star"]
    phi_star = result["phi_star"]

    beta_true = result["beta_true"]
    u_true = result["u_true"]

    g = result["g"]

    # Evaluate each algorithm
    for method in ["PD-VI", "P2D-VI", "Adam"]:

        output = result[method]

        # Estimated parameters
        beta_hat = output["lambda"]
        phi_hat = output["phi"]

        # Final objective value
        final_objective = output["objective"][-1]

        # Final objective gap
        objective_gap = final_objective - f_star

        # Final consensus residual
        consensus = (
            output["consensus"][-1]
            if "consensus" in output
            else np.nan
        )

        # Total optimization time
        runtime = output["time"][-1]

        # Distance to the optimal parameters
        global_error = np.linalg.norm(
            beta_hat - lambda_star
        )

        local_error = np.linalg.norm(
            phi_hat - phi_star
        )

        # True systematic component of inflation
        true_signal = (
            beta_true[0] + beta_true[1] * g
        )

        # Estimated systematic component
        estimated_signal = (
            beta_hat[0] + beta_hat[1] * g
        )

        # Economic signal estimation error
        signal_rmse = np.sqrt(
            np.mean(
                (estimated_signal - true_signal)**2
            )
        )

        # Local economic shock estimation error
        shock_rmse = np.sqrt(
            np.mean(
                (phi_hat - u_true)**2
            )
        )

        # Store results
        summary_rows.append({
            "Scale": scale,
            "Seed": seed,
            "Method": method,
            "Condition Number": kappa,
            "Intercept": beta_hat[0],
            "Slope": beta_hat[1],
            "Objective": final_objective,
            "Objective Gap": objective_gap,
            "Consensus Residual": consensus,
            "Runtime": runtime,
            "Global Parameter Error": global_error,
            "Local Parameter Error": local_error,
            "Signal RMSE": signal_rmse,
            "Shock RMSE": shock_rmse
        })

# Convert to a DataFrame
summary_df = pd.DataFrame(summary_rows)

print(summary_df.to_string(index=False))

# Aggregate Results Across the Five Random Seeds
metrics = [
    "Condition Number",
    "Objective Gap",
    "Consensus Residual",
    "Runtime",
    "Global Parameter Error",
    "Signal RMSE",
    "Shock RMSE"
]

summary_table = (
    summary_df
    .groupby(["Scale", "Method"])[metrics]
    .agg(["mean", "std"])
)

print(summary_table.to_string())

summary_df.to_csv(
    "simulation_results.csv",
    index=False
)

summary_table.to_csv(
    "simulation_summary.csv"
)

#########################
### GRAPHICAL RESULTS ###
#########################

# Figure 1: Condition Number Versus Predictor Scale
conditioning_summary = (
    summary_df
    .groupby("Scale")["Condition Number"]
    .mean()
)

plt.figure(figsize=(7, 5))

plt.plot(
    conditioning_summary.index,
    conditioning_summary.values,
    marker="o"
)

plt.xlabel("Predictor Scale")
plt.ylabel("Global Condition Number")
plt.title("Effect of Predictor Scaling on Conditioning")

plt.xticks(scales)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

plt.savefig(
    "figure_1.png",
    dpi=300,
    bbox_inches="tight"
)

# Figure 2: Objective Gap Versus Predictor Scale
fig, axes = plt.subplots(
    1, 3, figsize=(16, 5),
    sharey=True
)

for ax, scale in zip(axes, scales):

    scale_results = [
        r for r in all_results
        if r["scale"] == scale
    ]

    for method in ["PD-VI", "P2D-VI", "Adam"]:

        gaps = np.array([
            r[method]["objective"] - r["f_star"]
            for r in scale_results
        ])

        mean_gap = np.mean(gaps, axis=0)
        std_gap = np.std(gaps, axis=0, ddof=1)

        iterations = np.arange(0, T + 1)

        ax.plot(
            iterations,
            np.maximum(mean_gap, 1e-15),
            label=method
        )

        ax.fill_between(
            iterations,
            np.maximum(mean_gap - std_gap, 1e-15),
            np.maximum(mean_gap + std_gap, 1e-15),
            alpha=0.15
        )

    mean_kappa = np.mean([
        r["condition_number"]
        for r in scale_results
    ])

    ax.set_yscale("log")

    ax.set_title(
        f"Scale = {scale}\n"
        f"Condition Number = {mean_kappa:.2f}"
    )

    ax.set_xlabel("Iterations")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Objective Gap")

fig.suptitle(
    "Convergence of PD-VI, P2D-VI, and Adam",
    fontsize=15
)

plt.tight_layout()
plt.show()

plt.savefig(
    "figure_2.png",
    dpi=300,
    bbox_inches="tight"
)

# Figure 3: Objective Gap Versus Computational Time
fig, axes = plt.subplots(
    1, 3, figsize=(16, 5),
    sharey=True
)

for ax, scale in zip(axes, scales):

    scale_results = [
        r for r in all_results
        if r["scale"] == scale
    ]

    for method in ["PD-VI", "P2D-VI", "Adam"]:

        # Common time grid across repeated runs
        max_common_time = min(
            r[method]["time"][-1]
            for r in scale_results
        )

        common_time = np.linspace(
            0, max_common_time, 1000
        )

        interpolated_gaps = []

        for r in scale_results:

            times = r[method]["time"]

            gaps = (
                r[method]["objective"]
                - r["f_star"]
            )

            interpolated_gaps.append(
                np.interp(common_time, times, gaps)
            )

        mean_gap = np.mean(
            interpolated_gaps, axis=0
        )

        ax.plot(
            common_time,
            np.maximum(mean_gap, 1e-15),
            label=method
        )

    ax.set_yscale("log")
    ax.set_title(f"Scale = {scale}")
    ax.set_xlabel("Optimization Time (seconds)")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Objective Gap")

fig.suptitle(
    "Computational Efficiency of PD-VI, P2D-VI, and Adam"
)

plt.tight_layout()
plt.show()

plt.savefig(
    "figure_3.png",
    dpi=300,
    bbox_inches="tight"
)

# Figure 4: Consensus Residual Versus Iterations
fig, axes = plt.subplots(
    1, 3, figsize=(16, 5),
    sharey=True
)

for ax, scale in zip(axes, scales):

    scale_results = [
        r for r in all_results
        if r["scale"] == scale
    ]

    for method in ["PD-VI", "P2D-VI"]:

        residuals = np.array([
            r[method]["consensus"]
            for r in scale_results
        ])

        mean_residual = np.mean(
            residuals, axis=0
        )

        ax.plot(
            np.arange(0, T + 1),
            np.maximum(mean_residual, 1e-15),
            label=method
        )

    ax.set_yscale("log")
    ax.set_title(f"Scale = {scale}")
    ax.set_xlabel("Iterations")
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Consensus Residual")

fig.suptitle(
    "Consensus Constraint Satisfaction"
)

plt.tight_layout()
plt.show()

plt.savefig(
    "figure_4.png",
    dpi=300,
    bbox_inches="tight"
)

# Statistical Estimation Accuracy 
signal_summary = (
    summary_df
    .groupby(["Scale", "Method"])["Signal RMSE"]
    .mean()
    .unstack()
)

shock_summary = (
    summary_df
    .groupby(["Scale", "Method"])["Shock RMSE"]
    .mean()
    .unstack()
)

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

signal_summary.plot(
    kind="bar",
    ax=axes[0],
    rot=0
)

axes[0].set_title(
    "Economic Signal Estimation Accuracy"
)

axes[0].set_ylabel("Signal RMSE")
axes[0].set_xlabel("Predictor Scale")

shock_summary.plot(
    kind="bar",
    ax=axes[1],
    rot=0
)

axes[1].set_title(
    "Local Economic Shock Estimation Accuracy"
)

axes[1].set_ylabel("Shock RMSE")
axes[1].set_xlabel("Predictor Scale")

plt.tight_layout()
plt.show()

plt.savefig(
    "figure_5.png",
    dpi=300,
    bbox_inches="tight"
)
