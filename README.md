# Pi convergence

A Pi Day comparative project evaluating the convergence and computational trade-offs of approximating $\pi$ using a Xorshift64 + Monte Carlo stochastic model versus the quadratic-convergence Gauss-Legendre algorithm.

## How It Works

- **PRNG + Monte Carlo:** Generates pseudo-random numbers in $(0, 1]$ using a 64-bit Xorshift generator `(13, 7, 17)` and estimates $\int_0^\infty e^{-t^2}\,dt = \frac{\sqrt{\pi}}{2}$ via the change of variable $t = \frac{1}{x} - 1$. The loop is JIT-compiled with Numba for high iteration counts.
- **Gauss-Legendre:** Computes $\pi$ deterministically using the arithmetic-geometric mean with arbitrary-precision floating-point arithmetic (`mpmath`), inspecting binary mantissa length, memory footprint, and absolute error against `mp.pi`.
- **Convergence Comparison:** Contrasts slow stochastic convergence ($O(1/\sqrt{N})$) over hundreds of millions of samples against quadratic deterministic convergence (doubling correct digits per iteration).

## Repository Structure

```text
.
├── assets/
│   └── logo_salle.png
├── .gitignore
├── README.md
├── app.py
├── cli.py
├── kernels.py
└── requirements.txt
```

## Setup & Run

**Dependencies:** `streamlit`, `matplotlib`, `numpy`, `numba`, `mpmath`, `plotly`

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the interactive Streamlit app:

```bash
streamlit run app.py
```

Run the interactive CLI menu:

```bash
python cli.py
```

## Authors & Context

Developed by a 5-member team from Universidad La Salle México for the **Pi-énsalo 2026** fair at the **Faculty of Sciences, UNAM** in **March 2026**.

- **Angel Santiago Quezada Tapia** ([@AngelQuez06](https://github.com/AngelQuez06))
- **José Roberto Ángeles Hernández** 
- **Armando Cortés Zuno**
- **Rodrigo Gomez Calzada**
- **Miriam Mattus**

## Usage & Rights

**All Rights Reserved.** This repository is published for portfolio and reference purposes only. You may inspect it as a guide, but copying, redistributing, or submitting this code as your own work is not permitted without explicit permission.
