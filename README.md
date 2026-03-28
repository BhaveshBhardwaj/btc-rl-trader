# BTC RL Trading Bot

A reinforcement learning-based trading bot for Bitcoin using Gymnasium and Stable Baselines3.

## Project Structure

```
btc-rl-trader/
├── README.md                    # This file
├── .gitignore                   # Git ignore rules
├── requirements.txt             # Python dependencies
│
├── src/
│   ├── utils.py                 # Shared utilities: data fetching, indicators
│   └── environments.py          # Gymnasium environment classes
│
├── scripts/
│   ├── download_data.py         # Fetch data from Binance
│   └── prepare_data.py          # Join & clean Binance CSV files
│
├── data/                        # Market data
│   ├── spot/
│   │   ├── daily/
│   │   └── monthly/
│   └── (CSV files - excluded from git)
│
├── models/                      # Trained model checkpoints
│   ├── *.zip                    # (excluded from git)
│   └── *.pkl                    # (excluded from git)
│
├── logs/                        # Training logs & evaluations
│   └── (excluded from git)
│
├── train_bitcoin.py             # Main training script (RecurrentPPO variant)
├── live_trader.py               # Live trading/backtests
├── BTCUSDT_1h_RL_Ready.csv     # Preprocessed data for training
│
└── legacy/                      # Archive of old/experimental code
    ├── bitcoin_bot_train.py
    ├── train_bitcoin_prototype.py
    ├── train_trader.py
    ├── trading_booster.py
    ├── test.py
    ├── test_live_pnl.py
    └── learning/                # Unrelated RL environments
        ├── train_car.py
        ├── train_energy.py
        ├── train_lunar.py
        └── train_maze.py
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data (Optional)

```bash
python scripts/download_data.py
python scripts/prepare_data.py
```

### 3. Train Model

```bash
python train_bitcoin.py
```

### 4. Backtest / Live Trade

```bash
python live_trader.py
```

## Key Modules

### `src/utils.py`
- **`fetch_bitcoin_data()`** — Download BTC-USD from yfinance
- **`add_technical_indicators()`** — Add RSI, MACD, Bollinger Bands, SMA, etc.
- **`load_local_data()`** — Load data from local CSV
- **`join_csv_files()`** — Merge Binance CSV files with proper timestamp handling

### `src/environments.py`
Custom Gymnasium environments:
- **`TrendAlphaEnv`** — Trend-following with anti-churn deadband
- **`VolTargetingEnv`** — Volatility-targeting with regime switching
- **`RiskAllocatorEnv`** — Mechanical constraints (min hold/flat periods)

## Training Approaches

- **RecurrentPPO** (train_bitcoin.py) — LSTM-based for temporal patterns
- **Volatility Targeting** (legacy/trading_booster.py) — Dynamic position sizing
- **Risk Allocator** (legacy/bitcoin_bot_train.py) — Regime-based exposure limits

## Configuration

Edit constants in each script:
- `INITIAL_BALANCE` — Starting capital ($)
- `TRADING_FEE` — Fee per transaction (%)
- `MAX_POSITION_SIZE` — Max leverage
- `TRADE_THRESHOLD` — Deadband to prevent overtrading

## Performance Targets

- **Benchmark:** Buy-and-hold Bitcoin
- **Goal:** 2–3x outperformance with reduced drawdown
- **Risk:** ~80% annualized volatility (crypto standard)

## Notes

- Models and logs are excluded from git (see `.gitignore`)
- Historical data can be large; symlink or mount external storage if needed
- For live trading: set real API keys and use paper trading first

## Author

Bhavesh Bhardwaj
