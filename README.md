# Reinforcement Learning Assignment 1
## CSE 4/546 - Spring 2026 | University at Buffalo

**Author:** Syed Omer Shah
**Course:** CSE 4/546 Reinforcement Learning
**Semester:** Spring 2026

---

## Project Overview

This project implements tabular reinforcement learning methods (Q-Learning and SARSA) on custom Gymnasium environments. The assignment consists of three main parts plus a bonus challenge.

### Part I: Defining RL Environments
- Designed a **Warehouse Robot** environment following Gymnasium standards
- Implemented both **deterministic** and **stochastic** (90% movement success) versions
- Features: 6x6 grid, 72 states, 6 actions (Up, Down, Left, Right, Pick-up, Drop-off)
- Custom reward shaping for efficient learning

### Part II: Applying Tabular Methods
- Implemented **Q-Learning** (off-policy TD control)
- Implemented **SARSA** (on-policy TD control)
- Hyperparameter tuning with 7 configurations
- Comparative analysis on both environment types

### Part III: Stock Trading Environment
- Applied Q-Learning to a stock trading problem using **NVIDIA (NVDA)** historical data
- 4-state observation space (price trend × holding status)
- 3 actions: Buy, Sell, Hold
- Evaluation on test dataset (20% of data)

### Bonus: Multi-Task Warehouse Robot
- Extended environment with **multiple deliveries** (3 per episode)
- Random pickup locations after each delivery
- Extended state space: **288 states** (72 × 4 delivery stages)

---

## Project Structure

```
.
├── README.md
├── notebooks/
│   ├── a1_part_1_syedomer.ipynb      # Part I: Environment Design
│   ├── a1_part_2_syedomer.ipynb      # Part II: Q-Learning & SARSA
│   ├── a1_part_3_syedomer.ipynb      # Part III: Stock Trading
│   └── a1_bonus_syedomer.ipynb       # Bonus: Multi-Task Environment
├── models/
│   ├── a1_part_2_q_deterministic_syedomer.pkl
│   ├── a1_part_2_q_stochastic_syedomer.pkl
│   ├── a1_part_2_sarsa_deterministic_syedomer.pkl
│   ├── a1_part_2_sarsa_stochastic_syedomer.pkl
│   ├── a1_part_3_q_stock_trading_syedomer.pkl
│   └── a1_bonus_q_multitask_syedomer.pkl
├── data/
│   └── NVDA.csv                       # NVIDIA stock data (Jul 2022 - Jul 2024)
└── report/
    └── a1_report_final_syedomer.pdf   # Final Report (47 pages)
```

---

## Algorithms Implemented

### Q-Learning (Off-Policy TD Control)
```
Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') - Q(s, a)]
```

### SARSA (On-Policy TD Control)
```
Q(s, a) ← Q(s, a) + α [r + γ Q(s', a') - Q(s, a)]
```

### Key Hyperparameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| α (alpha) | 0.1 | Learning rate |
| γ (gamma) | 0.99 | Discount factor |
| ε start | 1.0 | Initial exploration rate |
| ε end | 0.01 | Final exploration rate |
| Episodes (Det) | 1000 | Training episodes (deterministic) |
| Episodes (Stoch) | 1500 | Training episodes (stochastic) |

---

## Results Summary

### Warehouse Robot Environment

| Algorithm | Environment | Avg Eval Reward |
|-----------|-------------|-----------------|
| Q-Learning | Deterministic | 110.00 |
| Q-Learning | Stochastic | 108.40 |
| SARSA | Deterministic | 110.00 |
| SARSA | Stochastic | 108.70 |

### Stock Trading (NVDA)
- **Initial Capital:** $100,000
- **Training Episodes:** 500
- **State Space:** 4 states
- **Action Space:** 3 actions (Buy, Sell, Hold)

---

## Environment Details

### Warehouse Robot
- **Grid Size:** 6×6
- **State Space:** 72 states (position × has_item)
- **Action Space:** 6 actions
- **Reward Structure:**
  - Successful delivery: +100
  - Picking up item: +25
  - Each step: -1
  - Hitting obstacle: -20
  - Invalid action: -10

### Stock Trading
- **Data:** NVIDIA stock prices (523 trading days)
- **State Encoding:** (price_trend, holding_stock)
- **Observation Space:** Discrete(4)
- **Action Space:** Discrete(3)

---

## Installation & Usage

### Prerequisites
```bash
pip install numpy matplotlib gymnasium pandas
```

### Running the Notebooks
1. Clone the repository
2. Navigate to the `notebooks/` directory
3. Open Jupyter Notebook or JupyterLab
4. Run cells sequentially in each notebook

```bash
jupyter notebook notebooks/a1_part_1_syedomer.ipynb
```

### Loading Trained Models
```python
import pickle

# Load Q-table
with open('models/a1_part_2_q_deterministic_syedomer.pkl', 'rb') as f:
    q_table = pickle.load(f)
```

---

## Key Findings

1. **Q-Learning vs SARSA:** Both algorithms achieved similar performance in deterministic environments. SARSA tends to be more conservative in stochastic settings.

2. **Hyperparameter Sensitivity:** High discount factor (γ=0.99) is essential for tasks requiring long-term planning.

3. **Reward Shaping:** Intermediate rewards (+25 for pickup) significantly improved learning speed.

4. **Stochastic Environments:** Required ~50% more training episodes to achieve comparable performance.

---

## References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Gymnasium Documentation. Farama Foundation. https://gymnasium.farama.org/
3. CSE 4/546 Reinforcement Learning Course Materials, Spring 2026. University at Buffalo.

---

## License

This project is for educational purposes as part of CSE 4/546 coursework at the University at Buffalo.

---

## Acknowledgments

- Professor and TAs of CSE 4/546 Reinforcement Learning
- University at Buffalo, Department of Computer Science and Engineering
