# Protocol

Written after looking at development seeds 0–7 and before running any held-out seed. The commit history shows the order.

**Development.** Problem settings, policies, tuning grids and code were settled on seeds 0–7. Those results aren't reported.

**Held-out seeds.** Each study runs once on consecutive seeds starting at 1000: 40 worlds for staffing, 200 for ordering, 40 for the fleet. A world is a full synthetic problem with its own parameters. If a bug forces a rerun, the README will say so.

**Inside each world.** Every policy is tuned on data that comes before the test period, and scored once on the test period.

| Study | Fit | Tune | Test |
|---|---|---|---|
| Staffing | 56 days | next 28 days | next 84 days |
| Ordering | all earlier months | year 4 | year 5 |
| Fleet | 30 past outcomes per season, port and leg | same sample | the true distributions |

**Main comparisons.** For each world I take the percent change between two policies, then report the mean over worlds with a 95% bootstrap interval across worlds:

1. Staffing: cost per day, adaptive against calendar.
2. Ordering: chain profit per day, the chain's fractile against the retailer's own, both with the smooth rule. The change in retailers' profit is reported next to it.
3. Fleet: profit per quarter, look-ahead against the exact one-quarter plan.

A difference counts as a finding if its interval excludes zero. Everything else in the results is descriptive.

**What I expect from the development seeds.** Adaptive staffing wins clearly. The chain's fractile raises chain profit and lowers retailers' profit. Look-ahead wins by a small amount.
