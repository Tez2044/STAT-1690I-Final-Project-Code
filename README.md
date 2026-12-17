# STAT 1690I Final Project

**Author:** Tiziano Pardo

## Project Overview

This project evaluates the performance of Primal-Dual Variational Inference (PD-VI), Preconditioned Primal-Dual Variational Inference (P²D-VI), and Adam using a simulated Phillips Curve model.
## Repository Contents

- `main.py`: Algorithm implementations, correctness checks, simulation experiments, and graphical results.
- `requirements.txt`: Required Python packages.

## Reproducibility Instructions

1. Download or clone this repository.
2. Open a terminal in the repository directory.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Execute the Python script:

```bash
python main.py
```

## Experimental Design

- Sample size: 500
- Mini-batch size: 20
- Optimization iterations: 10,000
- Predictor scales: 1, 3, and 10
- Random seeds: 1690, 1691, 1692, 1693, and 1694

All experimental data are generated synthetically within the Python script. No external datasets are required.

## Results

Executing the script generates the following output files:

- `simulation_results.csv`: Individual experimental results.
- `simulation_summary.csv`: Aggregated statistics across random seeds.
- `figure_1.png` through `figure_5.png`: Graphical results.
