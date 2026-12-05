#!/usr/bin/env bash
# After flash_pipeline.py finishes: imitation learning of the plain vs the cost-aware oracle (plus Cacheus and the bandit),
# at both binding restore budgets.
cd "$(dirname "$0")"
while pgrep -f "flash_pipeline.py" > /dev/null; do sleep 20; done
for R in 0.001 0.002; do
  ~/pkvenv/bin/python -u rl_cost_regimes.py --rho "$R" --policies parrot,parrot_ca,cacheus,bandit \
    --out "../runs/e6/rl_parrot_ca_rho$R.json" > "../runs/e6/rl_parrot_ca_rho$R.txt" 2>&1
  echo "rho $R exit $? $(date +%T)"
done
