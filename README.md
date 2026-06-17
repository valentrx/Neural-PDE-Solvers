# Neural-PDE-Solvers
Exploring Scientific Machine Learning (SciML): High-performance neural implementations for solving complex Partial Differential Equations, bypassing the curse of dimensionality.

# Neural PDE Solvers: A Multi-Method Exploration

[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Framework-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Overview
This repository contains a structured, high-performance implementation of modern deep learning-based solvers for Partial Differential Equations (PDEs). Inspired by *Blechschmidt & Ernst (2021)*, this project explores three distinct paradigms for solving PDEs, specifically addressing the **curse of dimensionality** that renders classical numerical methods (like finite differences) ineffective in high-dimensional spaces.

The notebook demonstrates how to bridge **Stochastic Calculus** with **Neural Operator architecture** to solve linear and non-linear PDEs.

## Implemented Methodologies

1.  **Physics-Informed Neural Networks (PINNs):** - Implemented for 3D Dirichlet problems.
    - Uses automatic differentiation to minimize the PDE residual, incorporating stochastic boundary conditions.
    - Includes 3D visualizations of the learned solution manifold.

2.  **Feynman-Kac Stochastic Method:**
    - Transforms deterministic Kolmogorov PDEs into supervised deep regression tasks.
    - Leverages Monte Carlo path simulation for accelerated data generation.

3.  **Deep BSDE Solver:**
    - Specifically designed for semilinear parabolic PDEs in high dimensions ($d=100$).
    - Uses a forward-backward stochastic differential equation framework with a chain of subnetworks to approximate spatial gradients.

4.  **Fourier Neural Operator (FNO):**
    - Learns the mapping between infinite-dimensional function spaces.
    - Demonstrates real-time inference on unseen initial conditions for the Heat Equation.

## Project Structure
- `PDE_Solvers.ipynb`: The main notebook containing all implementations, training loops, and 3D visualization routines.
- `data/`: (If applicable) Scripts for stochastic path generation.
- `assets/`: Visualization outputs demonstrating convergence and solution accuracy.

## Key Features
- **High-Dimensional Scaling:** Solutions demonstrated for up to 100 dimensions using BSDE path-wise integration.
- **Scientific Reproducibility:** Uses fixed random seeds and standardized Euler-Maruyama discretization.
- **Educational Clarity:** Each section follows a clear path from mathematical formulation to implementation and visualization.

## Getting Started
### Prerequisites
- `torch`
- `numpy`
- `matplotlib`

### Running the Project
1. Clone the repository.
2. Open `PDE_Solvers.ipynb` in Jupyter or Google Colab.
3. Run the cells sequentially to observe training convergence and visualize the resulting 3D solution surfaces.

## Reference
*Blechschmidt, J., & Ernst, O. G. (2021). "Three ways to solve partial differential equations with neural networks: A review." GAMM-Mitteilungen.*
