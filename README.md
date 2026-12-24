# Operations research under uncertainty

[![tests](https://github.com/klhorkan-main/or-under-uncertainty/actions/workflows/tests.yml/badge.svg)](https://github.com/klhorkan-main/or-under-uncertainty/actions/workflows/tests.yml)

Three planning problems where you have to commit before you know the outcome: how many servers to run, how much stock to order, and where to send ships. All data are synthetic, and every policy is scored across many randomly generated problems ("worlds") on outcomes it has not seen: later days for staffing, a later year for ordering, and the true distributions for the fleet.

| Study | Comparison | Mean change [95% interval] | Median | Worlds |
|---|---|---|---|---|
| Staffing | Update the forecast during the day, against a calendar forecast | cost −26.0% [−31.0, −21.4] | −19.8% | 40 |
| Ordering | Order the quantile that is best for the whole chain, against the retailer's own | chain profit +7.1% [7.0, 7.3] | +7.2% | 200 |
| | the same change, for retailers alone | retailer profit −11.9% [−12.2, −11.7] | −12.0% | 200 |
| Fleet | Plan for late ships, against planning one quarter at a time | profit +1.9% [1.3, 2.4] | +1.4% | 40 |

Changes are worked out within each world and then averaged, so they differ slightly from what the bar charts of average cost and profit suggest.

[PROTOCOL.md](PROTOCOL.md), with these comparisons in it, was committed with the code before the held-out seeds were run, once each. The run takes under a minute and the results were committed right after it, so the history shows the order but can't prove it.

## Staffing a queue

Jobs arrive at a rate that depends on the hour and the weekday, and some days are busier than others. At the start of each hour the planner sets the number of servers for each quarter hour, and pays \$2 per server-hour and \$10 per hour a job waits. A job takes six minutes on average. No policy looks at the queue itself.

Every policy except the constant one staffs to the expected load plus a safety margin: $k = \lceil m + \beta s \rceil$, where $m$ is the expected number of jobs in service and $\beta$ is tuned. For the two forecasts $s = \sqrt{m + m^2/a}$, which allows for busy days as well as for random arrivals ($a$ is defined below). They differ in the forecast. The calendar forecast uses the average for that weekday and hour. The adaptive forecast also looks at how busy the day has been so far. With a gamma prior of shape $a$ on the day's busyness, after $n$ jobs where $e$ were expected, it multiplies the calendar rate by $(a + n)/(a + e)$.

![Cost per day by staffing policy](figures/staffing.png)

The adaptive policy was cheaper in all 40 worlds, by 7% to 66%. The mean is larger than the median because the calendar policy does very badly in a few worlds. On new days it costs 3.9% more than on its tuning days in the median world but 23% more on average, probably because four weeks of tuning can miss the kind of day that costs the most. So part of the gap comes from the short tuning period. The adaptive policy holds up better (1.1% worse on average), and costs 5.9% more than a policy that knows the true arrival rate.

## Ordering in a supply chain

Plants supply distributors, which supply retailers, and unsold goods spoil. A retailer that buys at 6 and sells at 12 does best by ordering the $1 - 6/12 = 0.5$ quantile of demand. The good costs only 1.5 to make, though, so the chain as a whole does best near the $1 - 1.5/12 = 0.875$ quantile. This gap is known as double marginalization.

![Change in profit by tier as the ordered quantile rises](figures/ordering.png)

Moving to the chain's quantile raises total profit by 7.1%, and suppliers get more than all of it: retailers lose 11.9%. They would need a buyback or a revenue-sharing contract to agree. A gain of about this size is what the prices imply. The simulation checks that it survives estimated demand and uncertain sourcing.

The theory also saves the tuning. Searching over nine quantiles and two forecasting rules on a validation year picked 0.85 or 0.9 in 199 of 200 worlds, and beat the formula by only 0.04%. The smooth seasonal curve used here didn't help either: a plain quantile for each month did slightly better (0.03%).

## Routing a tanker fleet

Five ships make round trips with one or two stops. Demand, margins and travel times are random, and a ship that takes longer than 90 days misses the next quarter. The planner sees 30 past outcomes for each season, port and leg.

The one-quarter plan picks the best set of trips that share no port, by integer programming. The look-ahead plan is a dynamic program over the season and the number of ships available, so it gives up some profit now to have more ships next quarter.

![Profit per quarter by routing policy](figures/fleet.png)

Looking ahead cuts late trips from 19% to 12% but adds only 1.9% to profit.

Choosing trips exactly beats taking the most profitable trip first by 12.1%, but that rule ignores that a two-stop trip uses up two ports. A greedy rule that charges trips for their ports comes within 1.3% [0.7, 1.9] of the exact plan. I added that comparison after seeing the held-out results (`make posthoc`).

A plan also looks better on the data it was built from. Scored on the planner's own 30 outcomes, profit is overstated by 1.1% to 3.4%, depending on the policy.

## Limits

- All data are synthetic. The sizes of these gains depend on the settings I chose, so they say little about any real operation.
- The adaptive forecast assumes the same gamma form for busy days that the generator uses. The generator adds hourly noise it doesn't model, but real days would fit it less well.
- The ordering planner sees past demand, including sales it missed. A real retailer that sells out sees only what it sold.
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
| `scripts/` | `run.py` runs the studies, `report.py` builds the summary and figures, `posthoc.py` adds the tougher fleet baseline |
| `results/` | Results for every world, `summary.json` and `fleet_posthoc.json`, which hold the numbers above |
| `tests/` | Includes checks of the queue simulator against the Erlang C formula, and of route selection against brute force |

I used Python 3.12, NumPy 1.26 and SciPy 1.13. Other versions may change the last digits.

## How this was made

The problems grew out of projects in my supply chain analytics course at Columbia. The setups, parameters and data here are new. An AI agent (Claude, by Anthropic) designed the studies and wrote the protocol, code, tests and this README under my direction.

## License

MIT
