# WOLF STREET

An open-source, visual multi-agent crypto trading desk for research, backtesting, and **paper trading**. WOLF STREET turns the analysis pipeline into a live dashboard where each agent's role, evidence, and risk decision are visible instead of hidden behind a black box.

> [!WARNING]
> This is experimental software for education and research, not financial advice. Paper trading is the default. Enabling live trading can lose real money; validate every change independently, use testnet first, and never grant an exchange key withdrawal permissions.

## Why WOLF STREET

Most trading bots expose only a final signal. WOLF STREET keeps the decision path observable: market data is checked for freshness, strategies are parsed and backtested before activation, risk rules can reject a trade, and the dashboard records the outcome. It is designed as a project people can explore, adapt, and extend—not as a promise of profitable trading.

## Features

- Animated single-page trading desk with a real-time FastAPI API.
- A visible agent team: **Director** (final decision), **Barry** (risk), **Eagle** (technical analysis), **Owl** (news), **Psyche** (market mood), **Flash** (strategy execution), and **Raven** (research and order flow).
- Configurable multi-timeframe analysis across 15m, 1h, and 4h candles.
- Plain-English strategy input such as `RSI(1h) < 35 AND price above EMA50 AND MACD bullish, buy with 3x leverage, stop 1.5%, take profit 3%`.
- Historical and walk-forward backtest gates before an automated strategy becomes tradeable.
- Paper-trading accounting with taker fees, slippage, funding, margin, liquidation estimates, equity history, and daily drawdown limits.
- Optional AI Council and Gatekeeper integrations that can review trade candidates without bypassing deterministic validation.
- Optional Bybit testnet/live execution, guarded by environment-based credentials and explicit `LIVE_TRADING=1` opt-in.
- SQLite persistence for account state, strategies, positions, and audit data.

## Architecture

```text
Market data + news
        |
        v
Technical / news / mood agents --> Director --> Risk manager --> Paper or live executor
        |                                             |
        +--> Raven research and order-flow checks     +--> Dashboard and SQLite audit trail

Strategy text --> Flash parser --> Backtest gate ----+
```

## Quick start

### Prerequisites

- Python 3.11 or newer
- `pip`

### Install and run

```bash
git clone https://github.com/Elgad0627/wolf-street.git
cd wolf-street
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
python main.py
```

On macOS or Linux, use `cp .env.example .env` instead of `copy`. Then open [http://localhost:8000](http://localhost:8000).

The sample configuration starts in paper-trading mode and does not require any keys.

## Configuration

Copy `.env.example` to `.env`; `.env` is ignored by Git. Only add a key when you enable its feature.

| Setting | Default | Purpose |
| --- | --- | --- |
| `LIVE_TRADING` | `0` | Keeps the application in paper-trading mode. Set to `1` only after testnet validation. |
| `BYBIT_TESTNET` | `true` | Routes Bybit execution to testnet when live mode is enabled. |
| `BYBIT_API_KEY` / `BYBIT_API_SECRET` | empty | Required only for Bybit execution. Use a dedicated, least-privilege key. |
| `OPENROUTER_API_KEY` | empty | Enables the optional AI Council. |
| `GATEKEEPER_LLM_API_KEY` | empty | Enables the optional dedicated Gatekeeper model. |
| `ASSETFEED_API_KEY` | empty | Optional [AssetFeed](https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=wolf-street) key. Psyche's card then says whether one of the first 3 symbols has at least twice its usual daily mentions, and the sentiment of that day. Daily data, checked once per UTC day, display only. |
| `LIVE_SYMBOLS` | BTC/USDT, ETH/USDT | Comma-separated market universe. |
| `RISK_PER_TRADE_PCT` | `1.0` | Base percentage of account equity placed at risk per trade. |

Never commit `.env`, SQLite databases, logs, raw captures, or generated backtest caches. The included `.gitignore` protects these paths; `SECURITY.md` describes the response if a credential is exposed.

## Strategy format

Flash recognizes a compact English strategy vocabulary. For example:

```text
BTC ETH, trend up only, RSI(1h) < 35 AND price above EMA21;
MACD bullish; structural stop: below swing low; hold 6 hours;
expected R 0.4; buy
```

Supported conditions include RSI, EMA relationships/crosses, MACD and MACD histogram, ADX, volume, stochastic, Bollinger %B, Bollinger band signals, RSI divergence, leverage, stops, targets, symbols, maximum positions, hold time, expected R, and market regime. The parser returns a normalized rule set which is then evaluated by the same code path used by the scanner.

## Safety model

- Candle analysis uses closed candles only; the forming bar is never treated as a completed signal.
- If market data is stale or unavailable, the symbol is skipped. Mock data is available only with `WOLF_MOCK_DATA=1` and is visibly flagged in the UI.
- Unavailable news sources report their unavailable state instead of fabricating sentiment.
- Backtests include fees, slippage, funding, margin requirements, and liquidation estimates.
- The risk manager caps position, cluster, leverage, and drawdown exposure before an order can be placed.
- The application fails closed when `LIVE_TRADING=1` but the required exchange credentials are missing.

These controls reduce obvious operational risk; they do not make trading safe or profitable.

## Development

Run the test suite with:

```bash
pytest -q
```

The project is intentionally dependency-light: FastAPI powers the server, `ccxt` supplies exchange data, pandas/numpy power analysis, and the frontend is plain HTML, CSS, and JavaScript.

## Contributing

Issues and pull requests are welcome. Please keep changes focused, add or update tests for behavioral changes, document configuration additions in `.env.example`, and never include credentials or generated runtime data.

## License

Released under the [MIT License](LICENSE).
