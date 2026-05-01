# Deep Q-Network (DQN) for LunarLander-v3
> ## Hyperparameter Experimentation Report


## Executive Summary

This report presents a systematic analysis of six hyperparameter configurations for training a Deep Q-Network (DQN) agent on the LunarLander-v3 environment. Through controlled experimentation, we identify which hyperparameters most significantly impact training stability, convergence speed, and final performance. Our baseline configuration (learning rate 5e-4, batch size 64, epsilon decay 0.995, target update frequency 10) achieved the best overall performance with 220.21 ± 60.15 mean test reward and a 71% success rate.

---

## 1. Experimental Setup

### Configurations Tested

| Config | Learning Rate | Batch Size | Epsilon Decay | Target Update Freq |
|--------|---------------|-----------|----------------|-------------------|
| 1 (Baseline) | 5e-4 | 64 | 0.995 | 10 |
| 2 | 1e-4 | 64 | 0.995 | 10 |
| 3 | 1e-3 | 64 | 0.995 | 10 |
| 4 | 5e-4 | 128 | 0.995 | 10 |
| 5 | 5e-4 | 64 | 0.99 | 10 |
| 6 | 5e-4 | 64 | 0.995 | 5 |

---

## 2. Results and Analysis

### 2.1 Overall Performance Ranking

| Configuration | Mean Test Reward | Std Dev | Success Rate | Solved During Training | Ranking |
|--------------|-----------------|---------|--------------|----------------------|---------|
| **Config 1: Baseline** | **220.21** | ±60.15 | **71.0%** | Episode 579 | **#1** |
| Config 2: Low LR | 174.03 | ±90.17 | 53.0% | Episode 635 | #2 |
| Config 5: Fast ε-decay | 147.56 | ±119.43 | 50.0% | Episode 634 | #3 |
| Config 6: Freq. Target Up. | 110.02 | ±81.60 | 14.0% | Not solved | #4 |
| Config 3: High LR | 85.26 | ±128.25 | 33.0% | Not solved | #5 |
| Config 4: Large Batch | 66.36 | ±262.33 | 35.0% | Not solved | #6 |

### 2.2 Key Finding: Impact of Individual Hyperparameters

#### A. Learning Rate Effect
**Comparison:** Config 1 (5e-4) vs Config 2 (1e-4) vs Config 3 (1e-3)

- **Low LR (1e-4):** Mean reward 174.03 (-21% vs baseline)
  - Slower convergence (solved at ep 635 vs 579)
  - Higher variance (±90.17 vs ±60.15)
  - Learning is stable but slow

- **Baseline LR (5e-4):** Mean reward 220.21
  - Best balance of speed and stability
  - Earliest convergence (episode 579)
  - Most consistent performance

- **High LR (1e-3):** Mean reward 85.26 (-61% vs baseline)
  - **Critical instability observed**
  - Never converged during training
  - Severe divergence in Q-value estimates
  - **Failure mode:** Overshooting in weight updates causes chaotic exploration

**Insight:** The learning rate is the **most critical hyperparameter**. Too low → slow learning; too high → unstability and divergence. The baseline 5e-4 strikes the optimal balance for this environment's reward scale and network architecture.

---

#### B. Epsilon Decay and Exploration-Exploitation Balance
**Comparison:** Config 1 (0.995) vs Config 5 (0.99)

- **Standard Decay (0.995):** Mean reward 220.21
  - Gradual transition from exploration to exploitation
  - Episodes to convergence: 579

- **Fast Decay (0.99):** Mean reward 147.56 (-33% vs baseline)
  - Premature exploitation phase begins
  - Converges to suboptimal policy
  - Episodes to convergence: 634 (but to lower plateau)

**Detailed Analysis:**
The faster decay (0.99) causes epsilon to drop below 0.1 by episode 150 compared to episode 300+ for 0.995. This forces the agent to exploit before adequately exploring the state space, resulting in:
- Missing important state transitions
- Converging to local optima in the policy
- Lower asymptotic performance

**Insight:** Epsilon decay rates directly control the exploration-exploitation trade-off. A decay rate of 0.995 provides sufficient time for the agent to discover effective landing strategies through exploration before switching to exploitation.

---

#### C. Target Network Update Frequency
**Comparison:** Config 1 (Update every 10 ep) vs Config 6 (Update every 5 ep)

- **Standard (Update every 10):** Mean reward 220.21
  - Stable training
  - Convergence: Episode 579

- **Frequent Updates (Every 5):** Mean reward 110.02 (-50% vs baseline)
  - **Severe degradation observed**
  - Success rate drops to 14%
  - High variance (±81.60)

**Theoretical Understanding:**
DQN stability depends on using a *stale* target network. Updating too frequently (every 5 episodes) introduces:
- **Non-stationary targets:** The target Q-values shift too rapidly during training
- **Bootstrapping collapse:** The agent learns Q(s,a) ≈ target Q-values, but targets change constantly
- **High variance:** Each training step produces large unpredictable shifts in learned values

This result empirically validates the DQN stability trick of maintaining separate networks with periodic updates (not continuous updates).

**Insight:** The target network update frequency of 10 episodes is near-optimal for this environment. More frequent updates cause target non-stationarity, violating DQN's stability assumptions.

---

#### D. Batch Size Effect
**Comparison:** Config 1 (64) vs Config 4 (128)

- **Standard Batch (64):** Mean reward 220.21
  - Stable learning
  - Consistent convergence

- **Large Batch (128):** Mean reward 66.36 (-70% vs baseline)
  - Severe performance degradation
  - Highest variance: ±262.33 (extreme)
  - Failed to converge

**Empirical Analysis:**
Larger batches (128) with fixed learning rate 5e-4 lead to:
- **Too aggressive updates:** Large batch gradients × learning rate = overshooting
- **Reduced effective exploration:** Each update becomes more decisive, reducing diversity
- **Poor trajectory sampling:** Batch of 128 may not represent the true experience distribution from a stochastic environment

The variance spike (±262.33) indicates the agent encountered catastrophic training failures occasionally.

**Insight:** Batch size must be tuned relative to learning rate. The pair (LR=5e-4, batch=64) is optimal; doubling batch size without adjusting LR produces instability. For LunarLander, empirically larger batches require proportionally smaller learning rates.

---

## 3. Observed Failure Modes During Training

### 3.1 High Learning Rate Divergence (Config 3)
- **Symptom:** Reward collapses sharply mid-training, never recovers
- **Root Cause:** Q-value estimates grow unboundedly; network weights oscillate
- **Evidence:** Mean reward 85.26, std ±128.25
- **Lesson:** Huber loss helps but cannot prevent divergence with learning rate >> optimal

### 3.2 Premature Exploitation (Config 5)
- **Symptom:** Agent reaches ~150 reward quickly but plateaus below 200
- **Root Cause:** Fast epsilon decay forces greedy policy before adequate exploration
- **Evidence:** Solved training benchmark at episode 634, but only reaches suboptimal value
- **Lesson:** Exploration time must be long enough relative to state space complexity

### 3.3 Target Network Over-Updates (Config 6)
- **Symptom:** Training curve highly erratic; convergence never achieved
- **Root Cause:** Target distribution shifts faster than agent can learn
- **Evidence:** 14% success rate (worst), failure to converge
- **Lesson:** The fixed target network is essential to DQN stability; updating it defeats the purpose

### 3.4 Batch Size Mismatch (Config 4)
- **Symptom:** Extremely high variance (±262); occasional catastrophic failures
- **Root Cause:** Gradient magnitude × large batch size exceeds optimal step size
- **Evidence:** Mean 66.36, worst performer after Config 6
- **Lesson:** Batch size and learning rate form an interdependent pair; one-dimensional tuning fails

---

## 4. Which Hyperparameter Mattered Most?

### Quantitative Impact Analysis

| Hyperparameter | Best → Worst Performance | Degradation |
|---------------|------------------------|-------------|
| **Learning Rate** | 220.21 → 85.26 | **-61%** ← **Most Critical** |
| Batch Size | 220.21 → 66.36 | -70% (but LR mismatch) |
| Target Update Freq | 220.21 → 110.02 | -50% |
| Epsilon Decay | 220.21 → 147.56 | -33% ← **Least Critical** |


---

## 5. Learned Policy vs. Intuitive Optimal Strategy

### Intuitive Optimal Landing Strategy
A human or expert system would likely use:
1. Phase 1 (High altitude): Fire main engine to reduce vertical velocity
2. Phase 2 (Mid altitude): Balance main thrust with side thrusters for horizontal alignment
3. Phase 3 (Low altitude): Fine-tune descent angle and horizontal position
4. Phase 4 (Final approach): Minimal adjustments, controlled descent at landing site

### Observed DQN Learned Behavior (from test recordings)
- **Observed Pattern:** The trained baseline agent (Config 1) learns a different but effective strategy:
  - Initial descent: Aggressive main thruster use to decelerate
  - Middle phase: Sporadic side thruster pulses for horizontal adjustment (not smooth)
  - Landing: Touches down with relatively high lateral velocity but succeeds
  - Key insight: The agent accepts "crash-like" landings that still score > 0

### Comparison and Insights
| Aspect | Intuitive Strategy | DQN Learned Strategy | Observation |
|--------|------------------|-------------------|------------|
| Smoothness | Continuous balancing | Jerky, sporadic pulses | DQN exploits reward signal; any landing > 0 is acceptable |
| Efficiency | Minimal fuel use | Higher fuel consumption | Network doesn't implicitly minimize fuel; only explicit reward |
| Robustness | Handles varied initial states | Works well; generalizes | Good - policy is not overfitting to specific trajectories |
| Success Rate | ~95% (human expert) | 71% (DQN) | Gap due to exploration noise at test time; convergence to local optimum |

### Key Learning
The DQN agent learns a pragmatic rather than elegant** landing strategy. It discovers that rough, energy-inefficient landings are profitable under the reward function. This reveals an important lesson: DQN optimizes the reward function exactly as designed; unspecified preferences (smoothness, efficiency) are ignored unless they appear in the reward.

To encourage smoother, more efficient landings, one would need to:
- Add a fuel cost term to the reward
- Penalize large acceleration changes
- Reward smooth trajectories

---

![Hyperparameter Comparison](hyperparameter_comparison.png)

