#!/usr/bin/env bash
# All RL policies under the three cost regimes at binding restore budgets (rho = 0.1% and 0.2% of GPU wall).
cd "$(dirname "$0")"
POL=ppo,ppo_pid,grpo,dqn,rlcache,parrot,cacheus,bandit
for R in 0.001 0.002; do
  ~/pkvenv/bin/python rl_cost_regimes.py --rho "$R" --policies "$POL" --out "../runs/e6/rl_regimes_rho$R.json" \
    > "../runs/e6/rl_regimes_rho$R.txt" 2>&1
  echo "rho $R exit $? $(date +%T)"
done
