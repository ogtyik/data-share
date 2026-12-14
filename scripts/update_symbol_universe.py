#!/usr/bin/env python3
"""美股股票池月度更新（唯一真源：ogtyik/data-share）。

流水线：prepare（抓 Nasdaq 表 → 剔非普通股 → 按 etf 开关处理 → 分片）
        → shard（市值/价门槛 + 流动性/新鲜度门槛，逐档留痕）
        → aggregate（汇总、两轮确认 missing、写 us_symbols.csv 与排除清单、漏斗断言）

原则：
1. 任何一档被剔除都必须有 reason，写进月度排除清单与 filter_decisions.csv。
2. 取数失败（quote_error / quote_missing / download_missing）不等于「不合格」，也不等于「退市」。
3. 质量闸不过（取数成功率不足、下载缺失比例过高、漏斗对不上）就整轮失败，不产出新池子。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import us_universe_utils as base  # noqa: E402

DEFAULT_PERIOD = '2mo'
MANUAL_EXCLUSION_FILENAME = 'exclude_symbols.txt'
MONTHLY_EXCLUSION_FILENAME = 'monthly_excluded_symbols.json'
PENDING_FILENAME = 'pending_missing.json'
DECISIONS_FILENAME = 'filter_decisions.csv'
ETF_EXCLUDED_FILENAME = 'etf_excluded.txt'

REQUIRED_CACHE_FILES = (
    'nasdaqlisted.txt',
    'otherlisted.txt',
    'us_symbols.csv',
    'monthly_excluded_symbols.json',
    'monthly_excluded_symbols.csv',
    'monthly_excluded_symbols.txt',
    'manifest.json',
)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_config_dir(root: Path) -> Path:
    return root / 'config'


def ensure_manual_exclusion_file(root: Path) -> Path:
    config_dir = default_config_dir(root)
    config_dir.mkdir(parents=True, exist_ok=True)
    manual_exclude_path = config_dir / MANUAL_EXCLUSION_FILENAME
    if not manual_exclude_path.exists():
        manual_exclude_path.write_text('# One symbol per line, e.g. AAPL or BRK.B\n', encoding='utf-8')
    return manual_exclude_path


def load_manual_exclusions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip().upper()
        if not line or line.startswith('#'):
            continue
        out.add(line)
        out.add(line.replace('-', '.'))
        out.add(line.replace('.', '-'))
    return out


def cache_is_fresh(out_dir: Path, *, skip_if_fresh_days: float) -> tuple[bool, str]:
    if skip_if_fresh_days <= 0:
        return False, 'skip disabled'
    manifest_path = out_dir / 'manifest.json'
    if not manifest_path.exists():
        return False, 'manifest missing'
    missing = [name for name in REQUIRED_CACHE_FILES if not (out_dir / name).exists()]
    if missing:
        return False, f'missing required cache files: {", ".join(missing)}'
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
        updated = payload.get('updated_at_utc', '')
        updated_dt = datetime.fromisoformat(str(updated).replace('Z', '+00:00'))
    except Exception as e:  # noqa: BLE001
        return False, f'invalid manifest timestamp: {e}'
    age = now_utc() - updated_dt.astimezone(timezone.utc)
    threshold = timedelta(days=skip_if_fresh_days)
    if age <= threshold:
        return True, f'cache age {age} <= {threshold}'
    return False, f'cache age {age} > {threshold}'


def workspace_dir_from_arg(raw: str | None) -> Path:
    if raw:
        return Path(raw)
    return ROOT / '.tmp' / 'universe_update'


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------

def build_universe_frame(nasdaq_text: str, other_text: str, cfg: dict):
    """构造初始池：只保留普通证券；ETF 按开关处理。不含市值/价/流动性过滤。"""
    nasdaq = base.parse_nasdaq_listed(nasdaq_text)
    other = base.parse_other_listed(other_text)
    uni = pd.concat([nasdaq, other], ignore_index=True)
    uni = uni.drop_duplicates(subset=['Symbol']).reset_index(drop=True)
    uni['keep'] = uni.apply(
        lambda r: base.is_regular_security(r['Symbol'], r['name'], bool(r['etf']), bool(r['test_issue'])), axis=1)
    regular = uni[uni['keep']].copy().reset_index(drop=True)
    regular['Symbol'] = regular['Symbol'].map(lambda x: str(x).upper())
    regular['yahoo_symbol'] = regular['Symbol'].map(lambda s: base.yahoo_symbol(str(s)))

    include_etf = bool(cfg['universe']['etf']['include'])
    etf_rows = regular[regular['etf']].copy()
    df = regular if include_etf else regular[~regular['etf']].copy()
    df = df.reset_index(drop=True)

    stats = {
        'raw_symbols': int(len(uni)),
        'regular_securities': int(len(regular)),
        'etf_in_regular': int(len(etf_rows)),
        'etf_excluded': 0 if include_etf else int(len(etf_rows)),
        'etf_policy_include': include_etf,
    }
    cols = ['Symbol', 'yahoo_symbol', 'name', 'etf', 'test_issue', 'source']
    return df[cols], stats, etf_rows[cols]


def run_prepare(args, cfg: dict) -> dict:
    out_dir = ROOT / 'data' / 'universe'
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = workspace_dir_from_arg(args.workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    ensure_manual_exclusion_file(ROOT)

    if not args.force_refresh:
        fresh, reason = cache_is_fresh(out_dir, skip_if_fresh_days=args.skip_if_fresh_days)
        if fresh:
            payload = {
                'status': 'skipped_fresh_cache',
                'reason': reason,
                'skip_if_fresh_days': args.skip_if_fresh_days,
                'force_refresh': args.force_refresh,
                'out_dir': str(out_dir),
                'workspace_dir': str(workspace_dir),
                'matrix': [],
            }
            write_json(workspace_dir / 'prepare.json', payload)
            return payload

    source_dir = workspace_dir / 'source'
    source_dir.mkdir(parents=True, exist_ok=True)
    nasdaq_text = base.fetch_text(base.NASDAQ_LISTED_URL)
    other_text = base.fetch_text(base.OTHER_LISTED_URL)
    (source_dir / 'nasdaqlisted.txt').write_text(nasdaq_text, encoding='utf-8')
    (source_dir / 'otherlisted.txt').write_text(other_text, encoding='utf-8')

    df, stats, etf_rows = build_universe_frame(nasdaq_text, other_text, cfg)
    if args.max_symbols and args.max_symbols > 0:
        df = df.head(args.max_symbols).copy()
        stats['max_symbols_applied'] = int(args.max_symbols)

    us_symbols_csv = source_dir / 'us_symbols_raw.csv'
    df.to_csv(us_symbols_csv, index=False, encoding='utf-8')

    etf_list_path = source_dir / ETF_EXCLUDED_FILENAME
    if len(etf_rows):
        etf_list_path.write_text('\n'.join(sorted(etf_rows['Symbol'].tolist())) + '\n', encoding='utf-8')
    else:
        etf_list_path.write_text('', encoding='utf-8')

    assignment = str(cfg['universe']['shards'].get('assignment', 'round_robin'))
    shard_count = int(args.shard_count or cfg['universe']['shards']['count'])
    shard_lists = base.split_into_shards(df['Symbol'].astype(str).tolist(), shard_count,
                                        round_robin=(assignment == 'round_robin'))
    shards_dir = workspace_dir / 'shards'
    shards_dir.mkdir(parents=True, exist_ok=True)
    by_symbol = {str(row['Symbol']): row for row in df.to_dict('records')}
    shards_meta = []
    for idx, symbols in enumerate(shard_lists, start=1):
        rows = [by_symbol[s] for s in symbols if s in by_symbol]
        shard_df = pd.DataFrame(rows, columns=['Symbol', 'yahoo_symbol', 'name', 'etf', 'test_issue', 'source'])
        shard_path = shards_dir / f'shard_{idx:02d}.csv'
        shard_df.to_csv(shard_path, index=False, encoding='utf-8')
        shards_meta.append({
            'shard_index': idx,
            'symbol_count': int(len(shard_df)),
            'path': str(shard_path.relative_to(workspace_dir)),
        })

    payload = {
        'status': 'prepared',
        'generated_at_utc': now_utc().isoformat(),
        'period': args.period,
        'shard_count': len(shards_meta),
        'shard_assignment': assignment,
        'symbols': int(len(df)),
        'stats': stats,
        'config': cfg,
        'skip_if_fresh_days': args.skip_if_fresh_days,
        'force_refresh': args.force_refresh,
        'workspace_dir': str(workspace_dir),
        'source_files': {
            'nasdaqlisted.txt': str((source_dir / 'nasdaqlisted.txt').relative_to(workspace_dir)),
            'otherlisted.txt': str((source_dir / 'otherlisted.txt').relative_to(workspace_dir)),
            'us_symbols_raw.csv': str(us_symbols_csv.relative_to(workspace_dir)),
            'etf_excluded.txt': str(etf_list_path.relative_to(workspace_dir)),
        },
        'shards': shards_meta,
        'matrix': [{'shard_index': item['shard_index']} for item in shards_meta],
    }
    write_json(workspace_dir / 'prepare.json', payload)
    return payload


# --------------------------------------------------------------------------
# shard
# --------------------------------------------------------------------------

def run_shard(args, cfg: dict) -> dict:
    """单个分片：市值/价门槛 → 流动性/新鲜度门槛。两份结果都逐档留痕。"""
    workspace_dir = workspace_dir_from_arg(args.workspace_dir)
    prepare_payload = json.loads((workspace_dir / 'prepare.json').read_text(encoding='utf-8'))
    shard_index = int(args.shard_index)
    shard_path = workspace_dir / 'shards' / f'shard_{shard_index:02d}.csv'
    if not shard_path.exists():
        raise FileNotFoundError(f'shard file not found: {shard_path}')

    results_dir = workspace_dir / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)
    for stale in results_dir.glob(f'shard_{shard_index:02d}.*'):
        stale.unlink()

    df = pd.read_csv(shard_path)
    period = args.period or prepare_payload['period']
    if df.empty:
        payload = {
            'status': 'completed', 'generated_at_utc': now_utc().isoformat(),
            'shard_index': shard_index, 'symbols': 0, 'period': period,
            'counts': {}, 'rows': [], 'missing_symbols': [],
            'gate_total': 0, 'gate_kept': [], 'max_last_bar_date': None,
        }
        write_json(results_dir / f'shard_{shard_index:02d}.json', payload)
        return payload

    # ---- 第一步：市值 / 股价门槛（并发 + 重试 + 记账）----
    filter_log = results_dir / f'shard_{shard_index:02d}_filter.log'
    yahoo_symbols = df['yahoo_symbol'].astype(str).tolist()
    quotes = base.fetch_quotes(yahoo_symbols, cfg, str(filter_log))

    decision_rows = []
    gate_kept_symbols: list[str] = []
    reason_counts: dict[str, int] = {}
    for rec in df.to_dict('records'):
        ys = str(rec['yahoo_symbol'])
        q = quotes.get(ys, {'status': 'error', 'market_cap': None, 'price': None})
        decision, detail = base.decide_market_gate(
            status=q.get('status', 'error'),
            market_cap=q.get('market_cap'),
            price=q.get('price'),
            is_etf=bool(rec.get('etf')),
            cfg=cfg,
        )
        reason_counts[decision] = reason_counts.get(decision, 0) + 1
        decision_rows.append({
            'symbol': rec['Symbol'], 'yahoo_symbol': ys, 'name': rec.get('name', ''),
            'etf': bool(rec.get('etf')), 'source': rec.get('source', ''),
            'market_cap': q.get('market_cap'), 'price': q.get('price'),
            'status': q.get('status', 'error'),
            'decision': decision, 'detail': detail,
        })
        if decision == 'kept':
            gate_kept_symbols.append(str(rec['Symbol']))

    total = len(decision_rows)
    bad = sum(reason_counts.get(k, 0) for k in (base.REASON_QUOTE_MISSING, base.REASON_QUOTE_ERROR))
    # 取不到数的档不是「排除」，是「这轮不知道」，全部挂 pending 下轮重判；
    # 这里只把它们的符号带出去，aggregate 统一做两轮确认之外的挂账。
    quote_pending_symbols = [str(r['symbol']) for r in decision_rows
                             if r['decision'] in (base.REASON_QUOTE_MISSING, base.REASON_QUOTE_ERROR)]
    min_rate = float(cfg['universe']['quality']['min_quote_success_rate'])
    ok_rate = (total - bad) / total if total else 1.0
    if ok_rate < min_rate:
        raise RuntimeError(
            f'shard {shard_index:02d}: quote success rate {ok_rate:.3%} < {min_rate:.2%} '
            f'(missing={reason_counts.get(base.REASON_QUOTE_MISSING, 0)}, '
            f'error={reason_counts.get(base.REASON_QUOTE_ERROR, 0)}, total={total}); '
            f'详见 {filter_log.name} 的 QUOTE_RETRY / QUOTE_RESCUE / QUOTE_SUMMARY')

    decisions_csv = results_dir / f'shard_{shard_index:02d}_decisions.csv'
    pd.DataFrame(decision_rows).to_csv(decisions_csv, index=False, encoding='utf-8')

    kept_df = df[df['Symbol'].astype(str).isin(set(gate_kept_symbols))].copy()

    # ---- 第二步：流动性 / 新鲜度 ----
    stderr_path = results_dir / f'shard_{shard_index:02d}.stderr.log'
    rows, buckets, missing_symbols, liq_stats, max_last = build_exclusion_rows(
        kept_df, period=period, cfg=cfg, stderr_path=str(stderr_path),
        phase=f'LIQ_SHARD_{shard_index:02d}')

    max_missing_ratio = float(cfg['universe']['quality']['max_missing_ratio'])
    if liq_stats['missing_ratio'] > max_missing_ratio and liq_stats['requested'] >= 20:
        raise RuntimeError(
            f'shard {shard_index:02d}: download missing ratio {liq_stats["missing_ratio"]:.2%} '
            f'> {max_missing_ratio:.2%} ({liq_stats["missing"]}/{liq_stats["requested"]}); '
            f'failed_batches={len(liq_stats["failed_batches"])}')

    payload = {
        'status': 'completed',
        'generated_at_utc': now_utc().isoformat(),
        'shard_index': shard_index,
        'symbols': int(len(df)),
        'period': period,
        'gate_total': total,
        'gate_kept': gate_kept_symbols,
        'reason_counts': reason_counts,
        'counts': {
            'gate_total': total,
            'gate_kept': len(gate_kept_symbols),
            **{k: reason_counts.get(k, 0) for k in base.MARKET_REASONS},
            **{k: len(v) for k, v in buckets.items()},
            'download_missing': len(missing_symbols),
        },
        'rows': rows,
        'missing_symbols': missing_symbols,
        'quote_pending_symbols': quote_pending_symbols,
        'liquidity_stats': liq_stats,
        'max_last_bar_date': max_last,
        'filter_log': str(filter_log.relative_to(workspace_dir)),
        'decisions_file': str(decisions_csv.relative_to(workspace_dir)),
        'stderr_file': str(stderr_path.relative_to(workspace_dir)),
    }
    write_json(results_dir / f'shard_{shard_index:02d}.json', payload)
    if rows:
        pd.DataFrame(rows).to_csv(results_dir / f'shard_{shard_index:02d}_exclusions.csv', index=False, encoding='utf-8')
    return payload


def build_exclusion_rows(df: pd.DataFrame, *, period: str, cfg: dict, stderr_path: str, phase: str):
    """对已通过市值门槛的标的做流动性/新鲜度判定，返回逐档剔除行。"""
    liq = cfg['universe']['liquidity']
    window = int(liq['window_days'])
    if df is None or len(df) == 0:
        empty_stats = {'requested': 0, 'ok': 0, 'missing': 0, 'failed_batches': [], 'missing_ratio': 0.0,
                       'recovered_in_retry': 0}
        empty_buckets = {k: [] for k in (base.REASON_SMALLCAP, base.REASON_STALE, base.REASON_INSUFFICIENT)}
        return [], empty_buckets, [], empty_stats, None

    mapped: dict[str, str] = {}
    meta: dict[str, dict] = {}
    for rec in df.to_dict('records'):
        sym = str(rec['Symbol'])
        mapped[str(rec['yahoo_symbol'])] = sym
        meta[sym] = rec

    bars, misses, stats = base.download_with_retry(
        list(mapped.keys()), period, stderr_path, cfg, phase)

    rows: list[dict] = []
    buckets: dict[str, list[str]] = {
        base.REASON_SMALLCAP: [], base.REASON_STALE: [], base.REASON_INSUFFICIENT: []}
    missing_symbols: list[str] = []
    max_last = None

    for ys, sym in mapped.items():
        m = meta[sym]
        price_df = bars.get(ys)
        if price_df is None:
            missing_symbols.append(sym)
            continue
        x = price_df.dropna(subset=['Close', 'Volume']).reset_index(drop=True)
        if len(x) == 0:
            missing_symbols.append(sym)
            continue
        last_date = x['Date'].iloc[-1]
        last_iso = str(pd.Timestamp(last_date).date())
        if max_last is None or last_iso > max_last:
            max_last = last_iso
        age = base.bar_age_days(last_date)
        valid_days = base.valid_days_in_window(x, days=window)
        adv = base.trailing_avg_dollar_volume(x, len(x) - 1, days=window)
        decision, detail = base.classify_liquidity(
            avg_dollar_volume=adv, valid_days=valid_days, age_days=age, cfg=cfg)
        if decision == 'kept':
            continue
        buckets.setdefault(decision, []).append(sym)
        rows.append({
            'symbol': sym,
            'yahoo_symbol': ys,
            'name': m.get('name', ''),
            'reason': decision,
            'avg_dollar_volume_30d_usd': None if adv is None else round(float(adv), 2),
            'valid_days': int(valid_days),
            'last_bar_date': last_iso,
            'detail': detail,
        })

    return rows, buckets, missing_symbols, stats, max_last


# --------------------------------------------------------------------------
# aggregate
# --------------------------------------------------------------------------

def _load_pending(out_dir: Path) -> dict:
    p = out_dir / PENDING_FILENAME
    if not p.exists():
        return {}
    try:
        payload = json.loads(p.read_text(encoding='utf-8'))
        return payload.get('pending', {}) or {}
    except Exception:  # noqa: BLE001
        return {}


def run_aggregate(args, cfg: dict) -> dict:
    out_dir = ROOT / 'data' / 'universe'
    out_dir.mkdir(parents=True, exist_ok=True)
    manual_exclude_path = ensure_manual_exclusion_file(ROOT)
    workspace_dir = workspace_dir_from_arg(args.workspace_dir)
    prepare_payload = json.loads((workspace_dir / 'prepare.json').read_text(encoding='utf-8'))
    results_dir = workspace_dir / 'results'

    shard_files = sorted(results_dir.glob('shard_*.json'))
    shard_files = [p for p in shard_files if p.stem.count('_') == 1]
    expected = int(prepare_payload.get('shard_count', 0))
    if expected and len(shard_files) != expected:
        raise RuntimeError(f'expected {expected} shard results, found {len(shard_files)}: '
                           f'{[p.name for p in shard_files]}')

    rows: list[dict] = []
    gate_kept: set[str] = set()
    missing_symbols: set[str] = set()
    quote_pending_symbols: set[str] = set()
    reason_counts: dict[str, int] = {}
    gate_total = 0
    decision_frames = []
    shards_summary = []
    max_last = None

    for shard_file in shard_files:
        payload = json.loads(shard_file.read_text(encoding='utf-8'))
        shard_index = int(payload.get('shard_index', 0))
        rows.extend(payload.get('rows', []))
        gate_kept.update(payload.get('gate_kept', []) or [])
        missing_symbols.update(payload.get('missing_symbols', []) or [])
        quote_pending_symbols.update(payload.get('quote_pending_symbols', []) or [])
        gate_total += int(payload.get('gate_total', 0))
        for k, v in (payload.get('reason_counts') or {}).items():
            reason_counts[k] = reason_counts.get(k, 0) + int(v)
        dec = results_dir / f'shard_{shard_index:02d}_decisions.csv'
        if dec.exists():
            decision_frames.append(pd.read_csv(dec))
        last = payload.get('max_last_bar_date')
        if last and (max_last is None or last > max_last):
            max_last = last
        shards_summary.append({
            'shard_index': shard_index,
            'symbols': int(payload.get('symbols', 0)),
            'gate_kept': int(payload.get('counts', {}).get('gate_kept', 0)),
            'tradeable': int(payload.get('counts', {}).get('gate_kept', 0))
                          - sum(int(payload.get('counts', {}).get(k, 0)) for k in (
                              base.REASON_SMALLCAP, base.REASON_STALE, base.REASON_INSUFFICIENT))
                          - len(payload.get('missing_symbols', []) or []),
            'excluded': sum(int(payload.get('counts', {}).get(k, 0)) for k in (
                base.REASON_SMALLCAP, base.REASON_STALE, base.REASON_INSUFFICIENT)),
            'missing': len(payload.get('missing_symbols', []) or []),
        })

    if decision_frames:
        all_decisions = pd.concat(decision_frames, ignore_index=True)
    else:
        all_decisions = pd.DataFrame(columns=['symbol', 'yahoo_symbol', 'name', 'etf', 'source',
                                              'market_cap', 'price', 'status', 'decision', 'detail'])
    all_decisions.to_csv(out_dir / DECISIONS_FILENAME, index=False, encoding='utf-8')

    # ---- 手动排除真正生效（优先级最高）----
    # 一个标的只能出现在排除清单里一次：命中手动排除的，就不再保留它的流动性行、
    # 也不进 pending（手动排除本来就该立即生效，没必要等两轮确认）。
    # 否则 counts 会把同一档算两遍，assert_funnel 的
    # tradeable + excluded + pending == gate_kept 立刻对不上。
    manual = load_manual_exclusions(manual_exclude_path)
    manual_hit = sorted({s for s in gate_kept if s.upper() in manual or s.upper().replace('.', '-') in manual})
    manual_set = set(manual_hit)
    superseded: dict[str, list[str]] = {}
    pending_hit_set: set[str] = set()
    if manual_set:
        for r in rows:
            if r.get('symbol') in manual_set:
                superseded.setdefault(r['symbol'], []).append(str(r.get('reason', '')))
        rows = [r for r in rows if r.get('symbol') not in manual_set]
        pending_hit_set = set(missing_symbols) & manual_set
        missing_symbols = {s for s in missing_symbols if s not in manual_set}
        if pending_hit_set:
            base.append_log(str(workspace_dir / 'results' / 'aggregate_manual.log'),
                            f'MANUAL_OVERRIDE_PENDING {sorted(pending_hit_set)}')
    for s in manual_hit:
        bits = sorted(set(superseded.get(s, [])))
        if s in pending_hit_set:
            bits.append('download_missing_pending')
        detail = 'in config/exclude_symbols.txt'
        if bits:
            detail += f' (override: {", ".join(bits)})'
        rows.append({'symbol': s, 'yahoo_symbol': base.yahoo_symbol(s), 'name': '', 'reason': base.REASON_MANUAL,
                     'avg_dollar_volume_30d_usd': None, 'valid_days': 0, 'last_bar_date': '',
                     'detail': detail})

    # ---- 缺失两轮确认 ----
    confirm_runs = int(cfg['universe']['missing']['confirm_runs'])
    old_pending = _load_pending(out_dir)
    new_pending: dict[str, dict] = {}
    confirmed_missing: set[str] = set()
    for sym in sorted(missing_symbols):
        prev = old_pending.get(sym, {})
        runs = int(prev.get('runs', 0)) + 1
        if runs >= confirm_runs:
            confirmed_missing.add(sym)
        else:
            new_pending[sym] = {
                'runs': runs,
                'kind': 'download',
                'first_seen': prev.get('first_seen', now_utc().isoformat()),
                'last_seen': now_utc().isoformat(),
            }
    # 取不到行情（quote_missing / quote_error）的档：我们连「它有多大」都不知道，
    # 不能当排除处理，只能一直挂着等下一轮；这里不做轮次确认，避免把限流当成退市。
    quote_pending: dict[str, dict] = {}
    for sym in sorted(quote_pending_symbols):
        prev = old_pending.get(sym, {})
        quote_pending[sym] = {
            'runs': int(prev.get('runs', 0)) + 1,
            'kind': 'quote',
            'first_seen': prev.get('first_seen', now_utc().isoformat()),
            'last_seen': now_utc().isoformat(),
        }
    new_pending.update(quote_pending)
    for sym in sorted(confirmed_missing):
        rows.append({'symbol': sym, 'yahoo_symbol': base.yahoo_symbol(sym), 'name': '', 'reason':
                     base.REASON_MISSING_CONFIRMED, 'avg_dollar_volume_30d_usd': None, 'valid_days': 0,
                     'last_bar_date': '', 'detail': f'missing in {confirm_runs} consecutive runs'})
    write_json(out_dir / PENDING_FILENAME, {
        'updated_at_utc': now_utc().isoformat(),
        'confirm_runs': confirm_runs,
        'pending': new_pending,
        'quote_pending': sorted(quote_pending),
    })

    # 防呆：一个标的在排除清单里只能出现一次，否则 counts 双算、漏斗必炸。
    # 与其让 assert_funnel 报一句看不懂的等式，不如在这里指名道姓。
    dup_counter: dict[str, int] = {}
    for row in rows:
        dup_counter[row['symbol']] = dup_counter.get(row['symbol'], 0) + 1
    dupes = {k: v for k, v in dup_counter.items() if v > 1}
    if dupes:
        raise RuntimeError(f'排除清单里同一标的出现多次（会让漏斗双算）: {dict(sorted(dupes.items())[:10])}')

    rows.sort(key=lambda row: (row.get('reason', ''), row.get('symbol', '')))
    excluded_all = {row['symbol'] for row in rows}
    # pending 未确认：不进排除清单，但也不进可扫池（没有数据可扫，下轮再判）
    tradeable = sorted(gate_kept - excluded_all - set(new_pending))

    # ---- 写 us_symbols.csv（可扫池）----
    raw_csv = workspace_dir / 'source' / 'us_symbols_raw.csv'
    raw_df = pd.read_csv(raw_csv) if raw_csv.exists() else pd.DataFrame()
    if len(raw_df):
        final_df = raw_df[raw_df['Symbol'].astype(str).isin(set(tradeable))].copy()
        final_df = final_df.sort_values('Symbol').reset_index(drop=True)
    else:
        final_df = pd.DataFrame(columns=['Symbol', 'yahoo_symbol', 'name', 'etf', 'test_issue', 'source'])
    final_df.to_csv(out_dir / 'us_symbols.csv', index=False, encoding='utf-8')

    (out_dir / 'nasdaqlisted.txt').write_text(
        (workspace_dir / 'source' / 'nasdaqlisted.txt').read_text(encoding='utf-8'), encoding='utf-8')
    (out_dir / 'otherlisted.txt').write_text(
        (workspace_dir / 'source' / 'otherlisted.txt').read_text(encoding='utf-8'), encoding='utf-8')

    etf_src = workspace_dir / 'source' / ETF_EXCLUDED_FILENAME
    (out_dir / ETF_EXCLUDED_FILENAME).write_text(
        etf_src.read_text(encoding='utf-8') if etf_src.exists() else '', encoding='utf-8')

    # ---- 排除清单 ----
    generated_symbols_sorted = sorted(excluded_all)
    counts = {
        'raw_symbols': int(prepare_payload.get('stats', {}).get('raw_symbols', 0)),
        'regular_securities': int(prepare_payload.get('stats', {}).get('regular_securities', 0)),
        'etf_excluded': int(prepare_payload.get('stats', {}).get('etf_excluded', 0)),
        'market_gate_total': gate_total,
        'market_gate_kept': len(gate_kept),
        **{k: int(reason_counts.get(k, 0)) for k in base.MARKET_REASONS},
        **{k: int(sum(1 for r in rows if r['reason'] == k)) for k in (
            base.REASON_SMALLCAP, base.REASON_STALE, base.REASON_INSUFFICIENT,
            base.REASON_MISSING_CONFIRMED, base.REASON_MANUAL)},
        'download_missing_pending': int(len(new_pending) - len(quote_pending)),
        'quote_pending': int(len(quote_pending)),
        'tradeable': int(len(tradeable)),
        'generated_exclusions': int(len(generated_symbols_sorted)),
    }
    base.assert_funnel(counts)

    thresholds = {
        'min_market_cap_usd': cfg['universe']['market']['min_market_cap_usd'],
        'min_price_usd': cfg['universe']['market']['min_price_usd'],
        'min_avg_dollar_volume_30d_usd': cfg['universe']['liquidity']['min_avg_dollar_volume_30d_usd'],
        'min_valid_days': cfg['universe']['liquidity']['min_valid_days'],
        'max_bar_age_days': cfg['universe']['liquidity']['max_bar_age_days'],
        'etf_include': bool(cfg['universe']['etf']['include']),
        'market_data_period': args.period or prepare_payload.get('period'),
    }
    exclusion_payload = {
        'updated_at_utc': now_utc().isoformat(),
        'thresholds': thresholds,
        'counts': counts,
        # by_reason 只统计「真的被写进排除清单」的行；quote_* 是挂账，不在其中
        'by_reason': {k: int(sum(1 for r in rows if r['reason'] == k)) for k in base.EXCLUSION_REASONS},
        'generated_symbols': generated_symbols_sorted,
        'rows': rows,
    }
    exclusion_json_path = out_dir / MONTHLY_EXCLUSION_FILENAME
    exclusion_json_path.write_text(json.dumps(exclusion_payload, ensure_ascii=False, indent=2), encoding='utf-8')
    exclusion_csv_path = out_dir / 'monthly_excluded_symbols.csv'
    pd.DataFrame(rows).to_csv(exclusion_csv_path, index=False, encoding='utf-8')
    exclusion_txt_path = out_dir / 'monthly_excluded_symbols.txt'
    exclusion_txt_path.write_text('\n'.join(generated_symbols_sorted) + ('\n' if generated_symbols_sorted else ''),
                                 encoding='utf-8')

    updater_details = {
        'mode': 'matrix_prepare_shard_aggregate',
        'shard_count': int(prepare_payload.get('shard_count', len(shard_files))),
        'shard_assignment': prepare_payload.get('shard_assignment', 'round_robin'),
        'period': args.period or prepare_payload.get('period'),
        'shards': sorted(shards_summary, key=lambda x: x['shard_index']),
        'last_bar_date_max': max_last,
        'pending_missing': int(len(new_pending) - len(quote_pending)),
        'quote_pending': int(len(quote_pending)),
    }

    manifest = build_manifest(
        out_dir=out_dir,
        nasdaq_text=(workspace_dir / 'source' / 'nasdaqlisted.txt').read_text(encoding='utf-8'),
        other_text=(workspace_dir / 'source' / 'otherlisted.txt').read_text(encoding='utf-8'),
        us_symbols_csv=out_dir / 'us_symbols.csv',
        exclusion_json_path=exclusion_json_path,
        exclusion_csv_path=exclusion_csv_path,
        exclusion_txt_path=exclusion_txt_path,
        generated_symbols=generated_symbols_sorted,
        counts=counts,
        thresholds=thresholds,
        updater_details=updater_details,
        extra_files={'filter_decisions.csv': out_dir / DECISIONS_FILENAME,
                     'etf_excluded.txt': out_dir / ETF_EXCLUDED_FILENAME,
                     'pending_missing.json': out_dir / PENDING_FILENAME},
    )
    write_json(out_dir / 'manifest.json', manifest)
    payload = {
        'status': 'aggregated',
        'manifest': manifest,
        'manual_exclude_path': str(manual_exclude_path),
        'workspace_dir': str(workspace_dir),
    }
    write_json(workspace_dir / 'aggregate.json', payload)
    return payload


def build_manifest(*, out_dir: Path, nasdaq_text: str, other_text: str, us_symbols_csv: Path,
                   exclusion_json_path: Path, exclusion_csv_path: Path, exclusion_txt_path: Path,
                   generated_symbols: list[str], counts: dict, thresholds: dict,
                   updater_details: dict, extra_files: dict) -> dict:
    def f_entry(p: Path):
        return {'sha256': sha256_bytes(p.read_bytes()), 'bytes': p.stat().st_size}

    files = {
        'nasdaqlisted.txt': {'sha256': sha256_bytes(nasdaq_text.encode('utf-8')),
                             'bytes': len(nasdaq_text.encode('utf-8'))},
        'otherlisted.txt': {'sha256': sha256_bytes(other_text.encode('utf-8')),
                            'bytes': len(other_text.encode('utf-8'))},
        'us_symbols.csv': f_entry(us_symbols_csv),
        'monthly_excluded_symbols.json': f_entry(exclusion_json_path),
        'monthly_excluded_symbols.csv': f_entry(exclusion_csv_path),
        'monthly_excluded_symbols.txt': f_entry(exclusion_txt_path),
    }
    for name, p in extra_files.items():
        if p.exists():
            files[name] = f_entry(p)
    return {
        'updated_at_utc': now_utc().isoformat(),
        'sources': {
            'nasdaqlisted': base.NASDAQ_LISTED_URL,
            'otherlisted': base.OTHER_LISTED_URL,
            'yahoo_finance_daily_bars': 'yfinance',
        },
        'rules': {
            'universe_filter': 'Nasdaq Trader regular securities + Yahoo-friendly filter',
            'pre_scan_generated_exclusions': '市值/股价门槛、30日平均成交額、bar 新鲜度、最少有效天数、取数失败',
            'market_cap_threshold_usd': thresholds['min_market_cap_usd'],
            'price_threshold_usd': thresholds['min_price_usd'],
            'min_avg_dollar_volume_30d_usd': thresholds['min_avg_dollar_volume_30d_usd'],
            'etf_include': thresholds['etf_include'],
            'thresholds_source': 'config/universe.yaml',
        },
        'counts': counts,
        'updater': updater_details,
        'files': files,
    }


# --------------------------------------------------------------------------
# full / main
# --------------------------------------------------------------------------

def run_full(args, cfg: dict) -> dict:
    prepare_payload = run_prepare(args, cfg)
    if prepare_payload.get('status') == 'skipped_fresh_cache':
        return prepare_payload
    for item in prepare_payload.get('matrix', []):
        shard_args = argparse.Namespace(
            workspace_dir=args.workspace_dir,
            shard_index=int(item['shard_index']),
            period=args.period,
            max_symbols=args.max_symbols,
        )
        run_shard(shard_args, cfg)
    agg_args = argparse.Namespace(workspace_dir=args.workspace_dir, period=args.period)
    return run_aggregate(agg_args, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description='Update US universe cache and monthly exclusion list.')
    parser.add_argument('--mode', choices=['full', 'prepare', 'shard', 'aggregate'], default='full')
    parser.add_argument('--workspace-dir', default='')
    parser.add_argument('--config', default=str(ROOT / 'config' / 'universe.yaml'))
    parser.add_argument('--shard-count', type=int, default=0)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--max-symbols', type=int, default=0, help='Optional cap for smoke tests.')
    parser.add_argument('--period', default=DEFAULT_PERIOD)
    parser.add_argument('--skip-if-fresh-days', type=float, default=0,
                        help='Skip rebuild if manifest/cache files are newer than this many days.')
    parser.add_argument('--force-refresh', action='store_true', help='Ignore freshness guard.')
    args = parser.parse_args()

    cfg = base.load_config(args.config)

    if args.mode == 'prepare':
        payload = run_prepare(args, cfg)
    elif args.mode == 'shard':
        payload = run_shard(args, cfg)
    elif args.mode == 'aggregate':
        payload = run_aggregate(args, cfg)
    else:
        payload = run_full(args, cfg)

    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


if __name__ == '__main__':
    main()
