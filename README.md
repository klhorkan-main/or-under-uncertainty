# Operations research under uncertainty

[![tests](https://github.com/klhorkan-main/or-under-uncertainty/actions/workflows/tests.yml/badge.svg)](https://github.com/klhorkan-main/or-under-uncertainty/actions/workflows/tests.yml)

Three planning problems where you have to commit before you know the outcome: how many servers to run, how much stock to order, and where to send ships. Each policy is tuned on one stretch of synthetic data and scored on another, across many randomly generated problems ("worlds").

| Study | Comparison | Change [95% interval] | Worlds |
|---|---|---|---|
| Staffing | Update the forecast during the day, against a calendar forecast | cost −26.0% [−31.0, −21.4] | 40 |
| Ordering | Order the quantile that is best for the whole chain, against the retailer's own | chain profit +7.1% [7.0, 7.3] | 200 |
| | the same change, for retailers alone | retailer profit −11.9% [−12.2, −11.7] | 200 |
| Fleet | Plan for late ships, against planning one quarter at a time | profit +1.9% [1.3, 2.4] | 40 |

I wrote [PROTOCOL.md](PROTOCOL.md), with these comparisons in it, and committed it with the code before running the held-out seeds. They were run once.

## Staffing a queue

Jobs arrive at a rate that depends on the hour and the weekday, and some days are busier than others. At the start of each hour the planner sets the number of servers for each quarter hour, and pays for servers and for time spent waiting.

Every policy except the constant one uses square-root staffing: $k = \lceil m + \beta s \rceil$, where $m$ is the expected number of jobs in service, $s$ is its uncertainty and $\beta$ is tuned. They differ in the forecast. The calendar forecast uses the average for that weekday and hour. The adaptive forecast also looks at how busy the day has been so far. With a gamma prior of shape $a$ on the day's busyness, after $n$ jobs where $e$ were expected, it multiplies the calendar rate by $(a + n)/(a + e)$.

![Cost per day by staffing policy](figures/staffing.png)

The adaptive policy costs 5.9% more than one that knows the true arrival rate. It also does about as well on new days as on the days it was tuned on (1.1% worse). The calendar policy does 23% worse on new days, probably because its few busiest days cost many times a normal day, and four weeks of tuning may not contain one.

## Ordering in a supply chain

Plants supply distributors, which supply retailers, and unsold goods spoil. A retailer that buys at 6 and sells at 12 does best by ordering the $1 - 6/12 = 0.5$ quantile of demand. The good costs only 1.5 to make, though, so the chain as a whole does best near the $1 - 1.5/12 = 0.875$ quantile. This gap is known as double marginalization.

![Change in profit by tier as the ordered quantile rises](figures/ordering.png)

Moving to the chain's quantile raises total profit by 7.1%, and suppliers get more than all of it: retailers lose 11.9%. They would need a buyback or a revenue-sharing contract to agree.

The theory also saves the tuning. Searching over nine quantiles and two forecasting rules on a validation year picked 0.85 or 0.9 in 199 of 200 worlds, and beat the formula by only 0.04%.

## Routing a tanker fleet

Five ships make round trips with one or two stops. Demand, margins and travel times are random, and a ship that takes longer than 90 days misses the next quarter. The planner sees 30 past outcomes for each season, port and leg.

The one-quarter plan picks the best set of trips that share no port, by integer programming. The look-ahead plan is a dynamic program over the season and the number of ships available, so it gives up some profit now to have more ships next quarter.

![Profit per quarter by routing policy](figures/fleet.png)

Looking ahead cuts late trips from 19% to 12% but adds only 1.9% to profit. Choosing trips exactly matters more: it beats picking them greedily by 12.1%.

A plan also looks better on the data it was built from. Scored on the planner's own 30 outcomes, profit is overstated by 1.1% to 3.4%, depending on the policy.

## Limits

- All data are synthetic. The sizes of these gains depend on the settings I chose, so they say little about any real operation.
- The adaptive forecast assumes the same gamma form for busy days that the generator uses. The generator adds hourly noise it doesn't model, but real days would fit it less well.
- In the staffing study each day starts empty, and jobs still waiting at midnight cost nothing further.
- The look-ahead plan maximizes discounted profit (0.97 per quarter) but is scored on the plain average over 40 quarters.
- "Knows the true rate" and "true distributions" are reference points, not upper bounds.

## Run it

```bash
pip install -e ".[test]"
make test        # about five seconds
make reproduce   # all three studies and the figures, under a minute on a laptop
```

| Path | Contents |
|---|---|
| `src/orlab/` | One module per study, plus the summary statistics |
| `scripts/` | `run.py` runs the studies, `report.py` builds the summary and figures |
| `results/` | Results for every world, and `summary.json` with every number above |
| `tests/` | Includes checks of the queue simulator against the Erlang C formula, and of route selection against brute force |

I used Python 3.12, NumPy 1.26 and SciPy 1.13. Other versions may change the last digits.

## How this was made

The problems grew out of projects in my supply chain analytics course at Columbia. The setups, parameters and data here are new. An AI agent (Claude, by Anthropic) designed the studies and wrote the code, tests and this README under my direction.

## License

MIT
