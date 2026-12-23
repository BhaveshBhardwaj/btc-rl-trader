import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from btc_trader.__main__ import main
from btc_trader.agent import Agent, evaluate
from btc_trader.data import FEATURES, add_features, load_binance_folder, split
from btc_trader.env import COST_PER_TURNOVER, VolTargetingEnv, next_position


def make_prices(count=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 20_000 * np.exp(np.cumsum(rng.normal(0.001, 0.03, count)))
    index = pd.date_range("2020-01-01", periods=count, name="date")
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(1e6, 2e6, count),
        },
        index=index,
    )


def test_features_never_look_ahead():
    prices = make_prices()
    full, partial = add_features(prices), add_features(prices.iloc[:300])
    pd.testing.assert_frame_equal(full.loc[partial.index], partial)
    assert np.isfinite(full[FEATURES].to_numpy()).all()


def test_split_is_chronological():
    train, test = split(add_features(make_prices()))
    assert train.index[-1] < test.index[0]


def test_environment_follows_the_gymnasium_api_and_ends_cleanly():
    env = VolTargetingEnv(add_features(make_prices()))
    check_env(env, skip_render_check=True)
    env.reset(seed=1)
    steps, truncated = 0, False
    while not truncated:
        _, _, terminated, truncated, _ = env.step([0.5])
        steps += 1
        assert not terminated
    assert steps == env.last


def test_costs_are_only_charged_for_trading():
    env = VolTargetingEnv(add_features(make_prices()))
    env.reset(seed=0)
    for _ in range(5):
        _, _, _, _, info = env.step([0.0])
    assert info["cost"] == 0 and info["equity"] == 1


def test_position_rule():
    assert next_position(1, 0, 0.8, True) == pytest.approx(0.5)
    assert next_position(1, 0, 0.2, False) == pytest.approx(0.25)
    assert next_position(-1, 0, 0.2, False) == pytest.approx(-0.5)
    assert next_position(1, 1, 0.0, True) == 1


def test_evaluate_matches_the_environment():
    frame = add_features(make_prices())
    env, actions = VolTargetingEnv(frame), np.random.default_rng(0).uniform(-1, 1, len(frame))
    env.reset(seed=0)
    positions = []
    for action in actions[:-1]:
        _, _, _, _, info = env.step([action])
        positions.append(info["position"])
    metrics = evaluate(frame["close"].to_numpy(), np.array([*positions, 0]), COST_PER_TURNOVER)
    assert metrics["total_return"] == pytest.approx(info["equity"] - 1)


def test_buy_and_hold_metrics():
    metrics = evaluate(np.array([100.0, 200.0, 100.0]), np.ones(3), 0.0)
    assert metrics["total_return"] == pytest.approx(0)
    assert metrics["max_drawdown"] == pytest.approx(0.5)


def test_binance_files_mix_headers_and_time_units(tmp_path):
    def rows(start, unit):
        times = pd.date_range(start, periods=6, freq="4h").as_unit("ns").astype("int64") // unit
        return "\n".join(f"{t},1,3,0.5,2,10,0,0,0,0,0,0" for t in times)

    (tmp_path / "a.csv").write_text(rows("2024-01-01", 10**6))
    header = "open_time,open,high,low,close,volume,a,b,c,d,e,f\n"
    (tmp_path / "b.csv").write_text(header + rows("2024-01-02", 10**3))
    daily = load_binance_folder(tmp_path)
    assert list(daily.index.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02"]
    assert daily["volume"].tolist() == [60, 60]


def test_train_save_load_and_commands(tmp_path, capsys):
    csv, model = tmp_path / "prices.csv", tmp_path / "model"
    make_prices().to_csv(csv)
    options = ["--data", str(csv), "--model", str(model)]
    assert main(["train", "--timesteps", "512", *options]) == 0
    first = capsys.readouterr().out
    assert main(["backtest", *options]) == 0
    assert capsys.readouterr().out.strip() in first
    assert main(["signal", *options]) == 0
    assert "no order placed" in capsys.readouterr().out
    test = split(add_features(make_prices()))[1]
    assert np.abs(Agent.load(model).positions(test)).max() <= 1


def test_missing_model_is_explained(tmp_path, capsys):
    csv = tmp_path / "prices.csv"
    make_prices().to_csv(csv)
    assert main(["signal", "--data", str(csv), "--model", str(tmp_path / "none")]) == 1
    assert "Run the train command" in capsys.readouterr().err
