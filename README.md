# DS592 - Empirical Analysis of Multi-Armed Bandit Algorithms

## Requirements

- Python 3.8+
- NumPy
- Matplotlib

Install dependencies:
```bash
pip install numpy matplotlib
```

## How to Run

```bash
python bandit_assignment.py
```

All numerical results and analysis are printed to the terminal.

## Analysis

1. Which algorithm performs better in which scenarios?

-  For small Delta, the gap between the optimal arm and the second best arm is tiny which makes the problem harder, and TS tends to perform slightly better than UCB bc TS is able to adapt its exploration to the posterior uncertainty. 
- For large Delta, the optimal arm is clearly separated from the subpotimal arms. Here, both algorithms perfom well, but TS often has slightly lower regret becaus it is able to sample from posterior over using a fixed confidence bound. 
2. How does the performance gap change over time?

- UCB's regret bound is instance-dependent: $O(\sum_i \log(n)/\text{Delta}_i)$.
     As Delta grows, the dominant term shrinks and regret decreases. 
-  TS naturally adapts to the instance difficulty. This is because  exploration is posterior-driven, so it automatically reduces pulls of clearly suboptimal  arms faster than UCB's deterministic confidence bounds.
- The key observation here is that TS can be used in frequentist settings even without a correct prior, and it remains a similar level to UCB.

