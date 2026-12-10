"""State-abstraction probe on flat PPO-RNN trajectories.

Collects trajectories from a frozen flat PPO-RNN (primitive actions only),
derives event-segment / fixed-window hindsight labels, and trains a VQ context
model whose codes are analysed against held-out condition variables.

Nothing here touches the SEA / planner training loops.
"""
