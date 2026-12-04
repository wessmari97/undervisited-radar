# Undervisited Radar

A forecaster for the make.fun bounty "Undervisited Radar: Rank the Next
Roblox Breakout". For each snapshot of game records it ranks the games
under 25,000 total visits by their chance of passing 100,000 total visits
within the following 30 days, and writes the best shortlist of at most 10
ids.

## How it runs

`main.ts` (Node.js 22, no dependencies) reads every `<id>.in` case file
from the input directory (`MAKEFUN_INPUT_DIR`, default `/input`) and
writes `<id>.out` answers of the form `{"ranked": [...]}` to the output
directory (`MAKEFUN_OUTPUT_DIR`, default `/output`). A case that cannot
be parsed still gets a valid empty answer.

## How it decides

- Each game's 14 daily visit counts get a log-linear trend fit; the
  fitted level and growth drive a capped exponential projection of the
  next 30 days, whose log margin over the 100,000 bar is the core signal.
  (In the practice data, breakouts run at many times their recent daily
  level — sustained slope beats current size.)
- A logistic regression fitted on the 12 public practice snapshots
  combines that margin with growth, favorites-share and session-length
  percentiles (staying power), age, spike share, fit consistency,
  acceleration, recent level, and the platform-wide drift of established
  games.
- If the platform drifts down and almost nothing is growing steeply, the
  week is judged dead and the answer is the empty list — the only answer
  that scores on a week where nothing breaks out.
- Otherwise the list length maximises the expected contest score under a
  Poisson-binomial model of the breakout count.

The program is deterministic: the same snapshot always produces the same
answer bytes.
