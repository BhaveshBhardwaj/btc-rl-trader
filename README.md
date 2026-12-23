# BTC RL Trader

A reinforcement-learning agent that decides how much of a portfolio to hold in Bitcoin each day.
It trains with recurrent PPO, is tested on data it has never seen, and is always compared with
simply buying and holding.

> Research project. It prints paper signals and never places orders. Nothing here is financial
> advice, and no profit is claimed: check the backtest against buy-and-hold yourself.

## Usage

```bash
pip install -r requirements.txt
python -m btc_trader train       # train on the first 80% of history, then backtest
python -m btc_trader backtest    # repeat the backtest with the saved model
python -m btc_trader signal      # position for the latest completed day
```

Prices come from Yahoo Finance by default. Use `--data` for your own CSV or a folder of
[Binance klines](https://data.binance.vision/), which are resampled to daily candles.

## How it works

- **Observation:** daily return, volatility, RSI, MACD, distance from the 50-day average,
  Bollinger width, volume and the current position.
- **Action:** a number from -1 (short) to 1 (long). It is scaled to a target volatility of 80%
  above the 50-day average and 20% below it, halved when it bets against the trend, then smoothed.
- **Reward:** log return after 0.05% cost on whatever was traded.

Training, backtesting and signals all use the same position rule in `env.py`.

## Limitations

- One train/test split on one asset is weak evidence. Results vary with the random seed.
- Funding costs for short positions, taxes and market impact are not modelled.

## Layout

`btc_trader/` is the project. `legacy/` holds earlier experiments that are kept for reference and
are not maintained.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```
