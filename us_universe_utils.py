#!/usr/bin/env python3
"""共用工具：Nasdaq 表解析、股票池口径判定、yfinance 取数（带重试与分类）。

2026-12-14 重构要点：
- yfinance 只在真正取数时才 import，纯逻辑可在无网络/无依赖环境里单测。
- 所有「剔除」都必须带 reason，不允许静默丢弃。
- 取数失败分三类：empty（返回空）/ timeout（超时）/ error（其它异常），
  上层据此决定重试与熔断，而不是一律当成「疑似退市」。
"""
from __future__ import annotations

import copy
import math
import random
import signal
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

UA = "Mozilla/5.0 (X11; Linux x86_64) Hermes-Agent/1.0"

BAD_PATTERNS = [
    " warrant", " warrants", " right", " rights", " unit", " units", " preferred", " depositary", " depository",
    " adr", " ads", " note", " notes", " bond", " etn", " nextshares", " when issued", " due ", " rate ",
    " income cap", " preferred stock", " preference", " senior note", " trust preferred"
]
GOOD_STOCK_PATTERNS = [
    " common stock", " common shares", " ordinary shares", " common share", " ordinary share",
    " class a common", " class b common"
]

DEFAULT_BAD_SYMBOLS_FILE = Path(__file__).resolve().parent / 'data' / 'universe' / 'yahoo_bad_symbols.txt'

BAD_SYMBOL_SUFFIXES = (
    '-V', '.V', '-WI', '.WI', '-WD', '.WD', '-WS', '.WS', '-W', '.W',
    '-U', '.U', '-R', '.R', '-RT', '.RT', '-P', '.P',
)
BAD_SYMBOL_SUBSTRINGS = ('^', '/', '=')


# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------

DEFAULT_CONFIG: dict = {
    "universe": {
        "etf": {
            "include": False,
            "skip_market_cap_for_etf": True,
        },
        "market": {
            "min_market_cap_usd": 3_000_000_000,
            "min_price_usd": 12.0,
        },
        "liquidity": {
            "min_avg_dollar_volume_30d_usd": 15_000_000,
            "window_days": 30,
            "min_valid_days": 15,
            "max_bar_age_days": 7,
        },
        "quality": {
            "min_quote_success_rate": 0.98,
            "max_missing_ratio": 0.05,
            "quote_retries": 3,
            "quote_concurrency": 4,
            "quote_backoff_s": [5, 20, 60],
            "quote_rescue_attempts": 2,
            "quote_rescue_workers": 2,
            "quote_rescue_pause_s": 1.0,
            "quote_batch": 50,
            "bars_batch": 80,
            "bars_hard_timeout_s": 45,
            "bars_inner_timeout_s": 15,
        },
        "missing": {
            "confirm_runs": 2,
        },
        "shards": {
            "count": 4,
            "assignment": "round_robin",
        },
    }
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict:
    """读 config/universe.yaml，缺省字段用 DEFAULT_CONFIG 补齐。

    三条硬规矩（2026-12-14 修）：
    - 给了路径但文件不存在 → 直接炸，不静默套用默认值（否则 --config 指错就是静默改口径）；
    - PyYAML 没装 → 给出可执行的报错，而不是裸 ModuleNotFoundError；
    - 返回值永远是深拷贝，调用方改 cfg 不会污染 DEFAULT_CONFIG。
    """
    if not path:
        return copy.deepcopy(DEFAULT_CONFIG)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'config 文件不存在: {p}')
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - 只在缺依赖时走到
        raise RuntimeError(
            f'读 {p.name} 需要 PyYAML，但当前环境没有安装（{exc}）。'
            f'请确认 requirements.txt 里含 `PyYAML>=6,<7` 并重新 pip install -r requirements.txt'
        ) from None
    payload = yaml.safe_load(p.read_text(encoding='utf-8')) or {}
    return _deep_merge(copy.deepcopy(DEFAULT_CONFIG), payload)


def cfg_get(cfg: dict, *keys, default=None):
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# --------------------------------------------------------------------------
# Nasdaq 表解析（口径未改，勿动）
# --------------------------------------------------------------------------

def fetch_text(url: str) -> str:
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_nasdaq_listed(text: str) -> pd.DataFrame:
    df = pd.read_csv(StringIO(text), sep="|")
    df = df[df["Symbol"].notna()]
    df = df[df["Symbol"] != "File Creation Time"]
    df["source"] = "nasdaq"
    df["name"] = df["Security Name"].fillna("")
    df["etf"] = df["ETF"].fillna("N").astype(str).str.upper().eq("Y")
    df["test_issue"] = df["Test Issue"].fillna("N").astype(str).str.upper().eq("Y")
    return df[["Symbol", "name", "etf", "test_issue", "source"]]


def parse_other_listed(text: str) -> pd.DataFrame:
    df = pd.read_csv(StringIO(text), sep="|")
    df = df[df["ACT Symbol"].notna()]
    df = df[df["ACT Symbol"] != "File Creation Time"]
    df["source"] = "other"
    df["name"] = df["Security Name"].fillna("")
    df["etf"] = df["ETF"].fillna("N").astype(str).str.upper().eq("Y")
    df["test_issue"] = df["Test Issue"].fillna("N").astype(str).str.upper().eq("Y")
    return df.rename(columns={"ACT Symbol": "Symbol"})[["Symbol", "name", "etf", "test_issue", "source"]]


def load_known_bad_symbols(path: Path | None = None) -> set[str]:
    target = Path(path) if path else DEFAULT_BAD_SYMBOLS_FILE
    if not target.exists():
        return set()
    out = set()
    for raw in target.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        upper = line.upper()
        out.add(upper)
        out.add(upper.replace('.', '-'))
    return out


KNOWN_BAD_SYMBOLS = load_known_bad_symbols()


def is_probably_yahoo_friendly_symbol(symbol: str) -> bool:
    sym = str(symbol or '').upper().strip()
    if not sym:
        return False
    yahoo_sym = yahoo_symbol(sym)
    if sym in KNOWN_BAD_SYMBOLS or yahoo_sym in KNOWN_BAD_SYMBOLS:
        return False
    if any(ch in sym for ch in ["$", "+", "*"]):
        return False
    if any(token in sym for token in BAD_SYMBOL_SUBSTRINGS):
        return False
    if any(sym.endswith(suffix) for suffix in BAD_SYMBOL_SUFFIXES):
        return False
    if any(yahoo_sym.endswith(suffix.replace('.', '-')) for suffix in BAD_SYMBOL_SUFFIXES):
        return False
    return True


def is_regular_security(symbol: str, name: str, is_etf: bool, test_issue: bool) -> bool:
    if not symbol or test_issue:
        return False
    sym = symbol.upper()
    if not is_probably_yahoo_friendly_symbol(sym):
        return False
    lname = f" {str(name).lower()} "
    if is_etf:
        if any(x in lname for x in ["etn", "exchange traded note", "nextshares", "trust preferred"]):
            return False
        return True
    if any(p in lname for p in BAD_PATTERNS):
        return False
    if " fund" in lname or " trust" in lname or " acquisition" in lname or " acquisition corp" in lname:
        return False
    if any(p in lname for p in GOOD_STOCK_PATTERNS):
        return True
    if any(token in lname for token in [" class a", " class b", " class c", " ordinary", " common"]):
        return True
    return False


def yahoo_symbol(sym: str) -> str:
    return sym.replace('.', '-')


def chunked(seq, n):
    n = max(1, int(n))
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def split_into_shards(seq, shard_count, round_robin: bool = True):
    """切分片。round_robin=True 时交错分配，避免某个分片独占某个交易所的大市值股。"""
    seq = list(seq)
    if shard_count <= 1 or len(seq) <= 1:
        return [seq] if seq else []
    shard_count = max(1, min(int(shard_count), len(seq)))
    if round_robin:
        return [seq[i::shard_count] for i in range(shard_count) if seq[i::shard_count]]
    base = len(seq) // shard_count
    extra = len(seq) % shard_count
    out, start = [], 0
    for idx in range(shard_count):
        size = base + (1 if idx < extra else 0)
        end = start + size
        if start < len(seq):
            out.append(seq[start:end])
        start = end
    return out


def append_log(stderr_path: str, message: str):
    ts = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
    with open(stderr_path, 'a', encoding='utf-8') as f:
        f.write(f"[{ts}] {message}\n")


# --------------------------------------------------------------------------
# 纯判定逻辑（可单测，无网络）
# --------------------------------------------------------------------------

REASON_MARKET_CAP = "market_cap_below"
REASON_PRICE = "price_below"
REASON_QUOTE_MISSING = "quote_missing"
REASON_QUOTE_ERROR = "quote_error"
REASON_SMALLCAP = "avg_dollar_volume_below_15m"
REASON_STALE = "stale_bars"
REASON_INSUFFICIENT = "insufficient_bars"
REASON_MISSING_CONFIRMED = "download_missing_confirmed"
REASON_MANUAL = "manual_exclusion"

MARKET_REASONS = (REASON_MARKET_CAP, REASON_PRICE, REASON_QUOTE_MISSING, REASON_QUOTE_ERROR)
EXCLUSION_REASONS = MARKET_REASONS + (
    REASON_SMALLCAP, REASON_STALE, REASON_INSUFFICIENT, REASON_MISSING_CONFIRMED, REASON_MANUAL,
)


def decide_market_gate(*, status: str, market_cap, price, is_etf: bool, cfg: dict):
    """市值/股价门槛。返回 (decision, detail)，decision='kept' 或某个 reason。

    status: 'ok' / 'missing' / 'error'（取数结果）
    """
    uni = cfg["universe"]
    etf_cfg = uni["etf"]
    min_cap = uni["market"]["min_market_cap_usd"]
    min_price = uni["market"]["min_price_usd"]

    if status == "error":
        return REASON_QUOTE_ERROR, "quote exception"
    skip_cap = bool(etf_cfg.get("skip_market_cap_for_etf")) and bool(is_etf)
    if not skip_cap:
        if market_cap is None:
            # 取不到市值：是取数问题，不是「不合格」
            return REASON_QUOTE_MISSING, "no market_cap"
        if float(market_cap) < float(min_cap):
            return REASON_MARKET_CAP, f"market_cap={float(market_cap):.0f} < {float(min_cap):.0f}"
    if price is None:
        return REASON_QUOTE_MISSING, "no price"
    if float(price) < float(min_price):
        return REASON_PRICE, f"price={float(price):.4f} < {float(min_price):.2f}"
    return "kept", ""


def bar_age_days(last_date, asof: datetime | None = None):
    """最后一根 bar 距今天数（自然日）。"""
    if last_date is None:
        return None
    asof = asof or datetime.now(timezone.utc)
    try:
        ts = pd.Timestamp(last_date)
    except Exception:
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return max(0.0, (asof - ts.tz_convert("UTC")).total_seconds() / 86400.0)


def classify_liquidity(*, avg_dollar_volume, valid_days: int, age_days, cfg: dict):
    """流动性/新鲜度判定。返回 (decision, detail)。"""
    liq = cfg["universe"]["liquidity"]
    max_age = float(liq["max_bar_age_days"])
    min_days = int(liq["min_valid_days"])
    min_dv = float(liq["min_avg_dollar_volume_30d_usd"])

    if age_days is not None and age_days > max_age:
        return REASON_STALE, f"last_bar={age_days:.0f}d_ago > {max_age:.0f}d"
    if valid_days < min_days:
        return REASON_INSUFFICIENT, f"valid_days={valid_days} < {min_days}"
    if avg_dollar_volume is None:
        return REASON_INSUFFICIENT, "no dollar volume"
    if float(avg_dollar_volume) < min_dv:
        return REASON_SMALLCAP, f"adv30d={float(avg_dollar_volume):.0f} < {min_dv:.0f}"
    return "kept", ""


def trailing_avg_dollar_volume(df, idx, days=30):
    if idx < 0 or idx >= len(df):
        return None
    left = max(0, idx - days + 1)
    seg = df.iloc[left:idx + 1].dropna(subset=['Close', 'Volume'])
    if len(seg) == 0:
        return None
    dv = seg['Close'].astype(float) * seg['Volume'].astype(float)
    if len(dv) == 0:
        return None
    return float(dv.mean())


def valid_days_in_window(df, days=30):
    if df is None or len(df) == 0:
        return 0
    left = max(0, len(df) - days)
    seg = df.iloc[left:].dropna(subset=['Close', 'Volume'])
    return int(len(seg))


def assert_funnel(counts: dict) -> None:
    """manifest 漏斗自洽断言：任何一段对不上就 fail。"""
    reg = int(counts["regular_securities"])
    etf_ex = int(counts["etf_excluded"])
    gate_total = int(counts["market_gate_total"])
    gate_kept = int(counts["market_gate_kept"])
    # 取不到行情（missing / error）的档不是「排除」，是「这轮不知道」：
    # 它们不进任何排除桶，全部挂 quote_pending 下轮重判。
    quote_no_data = int(counts[REASON_QUOTE_MISSING]) + int(counts[REASON_QUOTE_ERROR])
    market_excluded = int(counts[REASON_MARKET_CAP]) + int(counts[REASON_PRICE])
    if etf_ex + gate_total != reg:
        raise AssertionError(f"funnel: etf_excluded({etf_ex}) + gate_total({gate_total}) != regular({reg})")
    if gate_kept + market_excluded + quote_no_data != gate_total:
        raise AssertionError(
            f"funnel: gate_kept({gate_kept}) + market_cap({counts[REASON_MARKET_CAP]}) "
            f"+ price({counts[REASON_PRICE]}) + quote_no_data({quote_no_data}) != gate_total({gate_total})")
    after = sum(int(counts[k]) for k in (
        REASON_SMALLCAP, REASON_STALE, REASON_INSUFFICIENT, REASON_MISSING_CONFIRMED, REASON_MANUAL))
    tradeable = int(counts["tradeable"])
    pending = int(counts["download_missing_pending"])
    if tradeable + after + pending != gate_kept:
        raise AssertionError(
            f"funnel: tradeable({tradeable}) + excluded({after}) + pending({pending}) != gate_kept({gate_kept})")
    if int(counts.get("quote_pending", quote_no_data)) != quote_no_data:
        raise AssertionError(
            f"funnel: quote_pending({counts.get('quote_pending')}) != quote_no_data({quote_no_data})")


# --------------------------------------------------------------------------
# yfinance 取数（延迟 import；带重试与分类）
# --------------------------------------------------------------------------

def _yf():
    import yfinance as yf
    return yf


def quote_metrics_yf(ysym: str):
    """单档取市值与价格。fast_info 优先，取不到再退回 .info。"""
    yf = _yf()
    t = yf.Ticker(ysym)
    market_cap = None
    price = None
    try:
        fi = t.fast_info
        market_cap = fi.get("market_cap") if hasattr(fi, "get") else None
        price = fi.get("last_price") if hasattr(fi, "get") else None
        if market_cap in (0,):
            market_cap = None
    except Exception:
        pass
    if market_cap is None or price is None:
        info = t.info  # 可能抛异常，由上层捕获并计入 error
        if market_cap is None:
            market_cap = info.get("marketCap")
        if price is None:
            price = info.get("regularMarketPrice") or info.get("currentPrice") or info.get("previousClose")
    return market_cap, price


def _quote_pass(pending: list[str], workers: int, provider, out: dict) -> list[str]:
    """跑一轮并发取数，返回这轮仍失败的档（error 或 missing）。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(provider, s): s for s in pending}
        for fut in as_completed(futs):
            sym = futs[fut]
            rec = out[sym]
            rec["attempts"] = int(rec.get("attempts", 0)) + 1
            try:
                mc, px = fut.result()
            except Exception as e:  # noqa: BLE001 - 记下后重试
                rec["status"] = "error"
                rec["last_error"] = f"{type(e).__name__}: {e}"
                failed.append(sym)
                continue
            rec["market_cap"], rec["price"] = mc, px
            rec["status"] = "ok" if (mc is not None or px is not None) else "missing"
            if rec["status"] != "ok":
                failed.append(sym)
    return failed


def fetch_quotes(symbols: list[str], cfg: dict, log_path: str, provider=None) -> dict:
    """并发取市值/价格：小并发 + 指数退避 + 限流救援轮。

    返回 {yahoo_symbol: {"market_cap","price","status","attempts"}}，
    status ∈ ok / missing / error。

    Yahoo 是按 IP 限流的：4 个 shard job 同时各开 8 并发，很容易把 30% 请求打成
    429/空响应。所以这里不靠加大并发抢时间，而是「并发失败 → 指数退避 → 单线程慢速
    重扫」；一整轮 rescue 之后仍失败，才由上层按成功率熔断。
    """
    q = cfg["universe"]["quality"]
    retries = int(q["quote_retries"])
    workers = max(1, int(q["quote_concurrency"]))
    backoff = [float(x) for x in (q.get("quote_backoff_s") or [5, 20, 60])] or [5.0]
    rescue_attempts = int(q.get("quote_rescue_attempts", 0))
    rescue_pause = max(0.0, float(q.get("quote_rescue_pause_s", 0.0)))
    provider = provider or quote_metrics_yf
    out: dict = {s: {"market_cap": None, "price": None, "status": "error", "attempts": 0} for s in symbols}
    if not symbols:
        return out

    pending = list(symbols)
    for attempt in range(retries + 1):
        if not pending:
            break
        failed = _quote_pass(pending, workers, provider, out)
        if not failed:
            break
        sleep_s = backoff[min(attempt, len(backoff) - 1)] + random.uniform(0.0, 1.5)
        append_log(log_path, f"QUOTE_RETRY attempt={attempt + 1} workers={workers} "
                             f"failed={len(failed)} sleep={sleep_s:.1f}s sample={failed[:5]}")
        time.sleep(sleep_s)
        pending = failed

    # 救援轮：并发退避后还剩一片 error，基本就是撞上 IP 级限流窗口，
    # 这时继续加并发只会更糟，改成单线程慢速重扫。
    errors_left = [s for s in pending if out[s]["status"] == "error"]
    if errors_left and rescue_attempts > 0:
        append_log(log_path, f"QUOTE_RESCUE start failed={len(errors_left)} "
                             f"pause={rescue_pause}s attempts={rescue_attempts}")
        for attempt in range(rescue_attempts):
            still = []
            for sym in errors_left:
                rec = out[sym]
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                try:
                    mc, px = provider(sym)
                except Exception as e:  # noqa: BLE001
                    rec["status"] = "error"
                    rec["last_error"] = f"{type(e).__name__}: {e}"
                    still.append(sym)
                else:
                    rec["market_cap"], rec["price"] = mc, px
                    rec["status"] = "ok" if (mc is not None or px is not None) else "missing"
                if rescue_pause:
                    time.sleep(rescue_pause)
            append_log(log_path, f"QUOTE_RESCUE attempt={attempt + 1} "
                                 f"recovered={len(errors_left) - len(still)} still_error={len(still)}")
            errors_left = still
            if not errors_left:
                break
            time.sleep(5.0 * (attempt + 1))

    ok = sum(1 for r in out.values() if r["status"] == "ok")
    miss = sum(1 for r in out.values() if r["status"] == "missing")
    err = sum(1 for r in out.values() if r["status"] == "error")
    append_log(log_path, f"QUOTE_SUMMARY total={len(symbols)} ok={ok} missing={miss} error={err} "
                         f"concurrency={workers} rescue_attempts={rescue_attempts}")
    return out


def _hard_timeout_handler(signum, frame):
    raise TimeoutError('hard timeout waiting for yfinance download')


def run_with_hard_timeout(seconds, fn):
    if not hasattr(signal, "SIGALRM"):  # Windows 本地无 SIGALRM
        return fn()
    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _hard_timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _extract_frames(data, group):
    """把 yfinance 返回拆成 (frames, missing, reason)。reason 非空表示整批失败。"""
    frames: list[tuple[str, pd.DataFrame]] = []
    missing: set[str] = set()
    if data is None or len(data) == 0:
        return [], set(group), "empty"
    if isinstance(data.columns, pd.MultiIndex):
        if data.columns.nlevels == 2:
            first = data.columns[0][0]
            if first in ("Adj Close", "Close", "High", "Low", "Open", "Volume"):
                if len(group) == 1:
                    df = data.copy()
                    df.columns = [c[0] for c in df.columns]
                    frames.append((group[0], df.reset_index()))
                else:
                    for sym in group:
                        try:
                            frames.append((sym, data[sym].reset_index()))
                        except Exception:
                            missing.add(sym)
                return frames, missing, None
            for sym in group:
                try:
                    sdf = data[sym].copy().reset_index()
                    if len(sdf.dropna(how='all')) == 0:
                        missing.add(sym)
                    else:
                        frames.append((sym, sdf))
                except Exception:
                    missing.add(sym)
            return frames, missing, None
        return [], set(group), "multiindex_depth"
    if len(group) == 1:
        return [(group[0], data.reset_index())], set(), None
    return [], set(group), "single_level"


def normalize_frame(df: pd.DataFrame):
    cols = {c.lower(): c for c in df.columns}
    needed = [cols.get('date'), cols.get('open'), cols.get('high'), cols.get('low'), cols.get('close'), cols.get('volume')]
    if any(c is None for c in needed):
        return None
    sdf = df[[cols['date'], cols['open'], cols['high'], cols['low'], cols['close'], cols['volume']]].copy()
    sdf.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    sdf = sdf.dropna(subset=['Date']).sort_values('Date')
    if len(sdf) == 0 or sdf[['Open', 'High', 'Low', 'Close']].dropna(how='all').empty:
        return None
    sdf['Date'] = pd.to_datetime(sdf['Date']).dt.tz_localize(None)
    return sdf.reset_index(drop=True)


def download_batch(group: list[str], *, period: str, cfg: dict, stderr_path: str, phase: str,
                   tag: str = ""):
    """下一批。返回 (bars, missing, reason)；reason 非空 = 整批失败（empty/timeout/error）。"""
    q = cfg["universe"]["quality"]
    inner_timeout = int(q["bars_inner_timeout_s"])
    hard_timeout = int(q["bars_hard_timeout_s"])
    yf = _yf()
    tickers = ' '.join(group)
    data, last_kind = None, None
    for attempt in (1, 2):
        try:
            data = run_with_hard_timeout(
                hard_timeout,
                lambda: yf.download(
                    tickers=tickers, period=period, interval='1d', auto_adjust=False,
                    group_by='ticker', progress=False, threads=False, prepost=False,
                    timeout=inner_timeout,
                ),
            )
            if data is not None and len(data) != 0:
                break
            last_kind = "empty"
        except TimeoutError:
            last_kind = "timeout"
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            last_kind = "timeout" if "timeout" in msg.lower() else "error"
        append_log(stderr_path, f"{phase}_RETRY{tag} attempt={attempt} size={len(group)} kind={last_kind} sample={group[:3]}")
        time.sleep(0.8 * attempt + random.uniform(0.3, 1.2))

    if data is None or len(data) == 0:
        append_log(stderr_path, f"{phase}_BATCH_FAIL{tag} size={len(group)} kind={last_kind} sample={group[:5]}")
        return {}, set(group), (last_kind or "empty")

    frames, missing, reason = _extract_frames(data, group)
    if reason:
        append_log(stderr_path, f"{phase}_BATCH_FAIL{tag} size={len(group)} kind={reason}")
        return {}, set(group), reason
    bars: dict = {}
    for sym, df in frames:
        nd = normalize_frame(df)
        if nd is None:
            missing.add(sym)
        else:
            bars[sym] = nd
    return bars, missing, None


def download_with_retry(symbols: list[str], period: str, stderr_path: str, cfg: dict, phase: str):
    """两段式下载：整批 → 失败批拆成 10 档重试 → 仍缺的才记 missing。

    返回 (bars, misses, stats)。缺失比例是否可接受由上层熔断决定。
    """
    q = cfg["universe"]["quality"]
    batch = int(q["bars_batch"])
    total = len(symbols)
    bars: dict = {}
    misses: set[str] = set()
    failed_idx: list[int] = []
    failed_kinds: list[dict] = []
    recovered = 0

    groups = list(chunked(symbols, batch))
    for idx, group in enumerate(groups, start=1):
        append_log(stderr_path, f"{phase}_BATCH_START batch={idx}/{len(groups)} size={len(group)}")
        b, m, reason = download_batch(group, period=period, cfg=cfg, stderr_path=stderr_path,
                                      phase=phase, tag=f" batch={idx}")
        if reason:
            failed_idx.append(idx - 1)
            failed_kinds.append({"batch": idx, "size": len(group), "kind": reason, "sample": group[:5]})
        else:
            bars.update(b)
            misses |= m
        time.sleep(0.15 + random.uniform(0.0, 0.25))

    if failed_idx:
        retry_symbols = [s for i in failed_idx for s in groups[i]]
        append_log(stderr_path, f"{phase}_RETRY_PASS symbols={len(retry_symbols)} batches={len(failed_idx)}")
        for group in chunked(retry_symbols, 10):
            b, m, reason = download_batch(group, period=period, cfg=cfg, stderr_path=stderr_path,
                                          phase=phase, tag=" retry")
            if reason:
                misses |= set(group)
                continue
            recovered += len(b)
            bars.update(b)
            misses |= m

    misses = {m for m in misses if m not in bars}
    stats = {
        "requested": total,
        "ok": len(bars),
        "missing": len(misses),
        "failed_batches": failed_kinds,
        "recovered_in_retry": recovered,
        "missing_ratio": (len(misses) / total) if total else 0.0,
    }
    return bars, misses, stats
