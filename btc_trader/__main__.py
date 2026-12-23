"""Commands: train, backtest and signal. No orders are ever placed."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .agent import Agent, evaluate
from .data import add_features, fetch_daily, load_binance_folder, load_csv, split
from .env import COST_PER_TURNOVER


def load_frame(source: Path | None) -> pd.DataFrame:
    if source is None:
        prices = fetch_daily()
    elif source.is_dir():
        prices = load_binance_folder(source)
    else:
        prices = load_csv(source)
    return add_features(prices)


def backtest(agent: Agent, test: pd.DataFrame) -> pd.DataFrame:
    prices = test["close"].to_numpy()
    return pd.DataFrame(
        {
            "agent": evaluate(prices, agent.positions(test), COST_PER_TURNOVER),
            "buy_and_hold": evaluate(prices, np.ones(len(test)), COST_PER_TURNOVER),
        }
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="btc_trader", description=__doc__)
    parser.add_argument("command", choices=["train", "backtest", "signal"])
    parser.add_argument("--data", type=Path, help="CSV or Binance kline folder (default: Yahoo)")
    parser.add_argument("--model", type=Path, default=Path("models/latest"))
    parser.add_argument("--timesteps", type=int, default=400_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        frame = load_frame(args.data)
        train, test = split(frame)
        if args.command == "train":
            agent = Agent.train(train, args.timesteps, args.seed)
            agent.save(args.model)
            print(f"Saved to {args.model}")
        else:
            agent = Agent.load(args.model)
        if args.command == "signal":
            row, position = frame.iloc[-1], agent.positions(frame.iloc[-365:])[-1]
            trend = "above" if row["close"] > row["sma_50"] else "below"
            print(f"{frame.index[-1].date()}  close {row['close']:,.2f}  ({trend} 50-day average)")
            print(f"Model position: {position:+.1%} of equity (paper signal, no order placed)")
        else:
            print(f"Held-out period: {test.index[0].date()} to {test.index[-1].date()}")
            print(backtest(agent, test).to_string(float_format="{:.3f}".format))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
