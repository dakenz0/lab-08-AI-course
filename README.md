# ShopLearn

ShopLearn learns how many units to order for a small shop. You can stop training, close Python and continue later from a checkpoint. The program can also score a saved policy and compare three ways to choose an order.

## Install

You need Git and Python 3.12. On macOS or Linux, run these commands.

```sh
git clone https://github.com/dakenz0/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. Run all commands below from the project folder.

## Train, continue and score

```sh
python -m shoplearn train --fee 200 --days 99 --seed 7 --out shop.ckpt
python -m shoplearn train --fee 200 --days 151 --seed 7 --resume shop.ckpt --out shop.ckpt
python -m shoplearn evaluate shop.ckpt
```

The second command adds 151 new days to the first 99. You can give `--out` a different path to keep the first checkpoint. An output folder must already exist.

| Train option | Meaning |
| --- | --- |
| `--fee` | Delivery fee for a non-empty order. Use a whole number of tenge, zero or more. |
| `--days` | Number of new training days. Use a positive whole number. |
| `--seed` | Run seed. Use a whole number, zero or more. |
| `--alpha` | First learning step. Greater than 0 and at most 1. Default 0.5. |
| `--half-life` | Visits to a stock and order pair until its step size halves. Use a positive number, or `inf` to keep a constant step. Default 50. |
| `--epsilon` | Chance of choosing a random legal order. Between 0 and 1, including both ends. Default 0.2. |

When you resume, give the same fee and seed. The program reads the other settings from the file. If you give those settings again, they must match.

`evaluate` prints one JSON object. In this example, `days_trained` is `250` and `policy` is `[6, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0]`. The first entry means “order six units when stock is empty.” The next entry gives the order when one unit is left.

The score is the expected discounted profit in tenge from the shop's starting stock. Value iteration gives the optimum. Regret is the optimum minus the learned policy's score. To check the full table, run the same days in one session and compare the `q_sha256` values.

```sh
python -m shoplearn train --fee 200 --days 250 --seed 7 --out single.ckpt
python -m shoplearn evaluate single.ckpt
```

Both example runs give `d0f75a24460a497931725113613e21564b92f4e6fdff05f288df7f19d5c99bb4`.

## Compare the three routes

```sh
python -m shoplearn compare --fee 200 --days 250 --n-seeds 3
```

All routes use the same fee and the same discount factor of 0.95. The order-up-to sweep tries target stock levels in the simulator. Value iteration uses the demand model. Q-learning learns from the given number of days for each seed. Use at least two seeds. They start at zero. Value iteration runs once because it gives the same answer each time.

The JSON has one row per route. `regret_mean` gives the average gap from the optimum, `score_sd` shows how much the scores vary across seeds, and `env_steps` counts simulated days in one run of that route.

## Run the tests

```sh
python -m unittest discover -s tests -v
```

The tests compare the full table with the shop's training loop, continue across episode boundaries and check what happens to existing files on errors. GitHub Actions runs the same command on every push. The checkpoint layout and the reasons for the tool choices are in [DESIGN.md](DESIGN.md).
