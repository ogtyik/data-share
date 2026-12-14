#!/usr/bin/env python3
"""离线自测：不需要网络、不需要 yfinance。

覆盖：
1) 纯判定逻辑（市值/价门槛、流动性/新鲜度分类、漏斗断言、分片）
2) 取数并发/重试/状态分类（注入假 provider）
3) 端到端：prepare → shard → aggregate（伪造 Nasdaq 表 + 伪造行情），
   验证 10 段漏斗、排除清单、手动排除、pending → confirmed 两轮确认
4) 质量闸：取数成功率不足时整轮失败
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import us_universe_utils as base  # noqa: E402
import update_symbol_universe as upd  # noqa: E402

NASDAQ_HEADER = "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
OTHER_HEADER = "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"

NASDAQ_ROWS = [
    "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N",
    "TINY|Tiny Corp - Common Stock|Q|N|N|100|N|N",
    "MICRO|Micro Corp - Common Stock|Q|N|N|100|N|N",
    "ILLQ|Illiquid Corp - Common Stock|Q|N|N|100|N|N",
    "STALE|Stale Corp - Common Stock|Q|N|N|100|N|N",
    "NEWCO|Newco Inc - Common Stock|Q|N|N|100|N|N",
    "GONE|Gone Corp - Common Stock|Q|N|N|100|N|N",
    "ERRX|Err Corp - Common Stock|Q|N|N|100|N|N",
    "SPY|SPDR S&P 500 ETF Trust|Q|N|N|100|Y|N",
    "WARR|Warrant Co - Warrant|Q|N|N|100|N|N",
]
OTHER_ROWS = [
    "IBM|IBM Common Stock|N|IBM|N|100|N|IBM",
]


def nasdaq_text() -> str:
    return NASDAQ_HEADER + "\n".join(NASDAQ_ROWS) + "\nFile Creation Time|20261201||N|N|100|N|N"


def other_text() -> str:
    return OTHER_HEADER + "\n".join(OTHER_ROWS) + "\nFile Creation Time|20261201|N||N|100|N|"


def make_bars(*, days_ago: int, n: int, close: float, volume: float) -> pd.DataFrame:
    end = datetime.now(timezone.utc).date() - timedelta(days=days_ago)
    dates = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({
        "Date": dates, "Open": close, "High": close, "Low": close, "Close": close, "Volume": volume,
    })


QUOTES = {
    "AAPL": (3e12, 200.0),
    "TINY": (5e9, 5.0),
    "MICRO": (1e9, 100.0),
    "ILLQ": (5e9, 20.0),
    "STALE": (5e9, 30.0),
    "NEWCO": (5e9, 25.0),
    "GONE": (5e9, 40.0),
    "IBM": (1e11, 150.0),
}

BARS = {
    "AAPL": make_bars(days_ago=1, n=40, close=200.0, volume=1e8),
    "ILLQ": make_bars(days_ago=1, n=40, close=20.0, volume=1e4),
    "STALE": make_bars(days_ago=60, n=40, close=30.0, volume=1e7),
    "NEWCO": make_bars(days_ago=1, n=5, close=25.0, volume=5e7),
    "IBM": make_bars(days_ago=1, n=40, close=150.0, volume=5e6),
}


def fake_quote(ysym: str):
    if ysym == "ERRX":
        raise RuntimeError("boom")
    return QUOTES.get(ysym, (None, None))


def fake_download_with_retry(symbols, period, stderr_path, cfg, phase):
    bars = {s: BARS[s] for s in symbols if s in BARS}
    misses = {s for s in symbols if s not in BARS}
    stats = {
        "requested": len(symbols), "ok": len(bars), "missing": len(misses),
        "failed_batches": [], "recovered_in_retry": 0,
        "missing_ratio": (len(misses) / len(symbols)) if symbols else 0.0,
    }
    return bars, misses, stats


def fake_fetch_text(url: str) -> str:
    return nasdaq_text() if "nasdaqlisted" in url else other_text()


class PureLogicTests(unittest.TestCase):
    def setUp(self):
        self.cfg = base.load_config(None)

    def test_market_gate_reasons(self):
        c = self.cfg
        self.assertEqual(base.decide_market_gate(status="ok", market_cap=5e9, price=20, is_etf=False, cfg=c)[0], "kept")
        self.assertEqual(base.decide_market_gate(status="ok", market_cap=1e9, price=20, is_etf=False, cfg=c)[0],
                         base.REASON_MARKET_CAP)
        self.assertEqual(base.decide_market_gate(status="ok", market_cap=5e9, price=5, is_etf=False, cfg=c)[0],
                         base.REASON_PRICE)
        self.assertEqual(base.decide_market_gate(status="ok", market_cap=None, price=20, is_etf=False, cfg=c)[0],
                         base.REASON_QUOTE_MISSING)
        self.assertEqual(base.decide_market_gate(status="ok", market_cap=5e9, price=None, is_etf=False, cfg=c)[0],
                         base.REASON_QUOTE_MISSING)
        self.assertEqual(base.decide_market_gate(status="error", market_cap=None, price=None, is_etf=False, cfg=c)[0],
                         base.REASON_QUOTE_ERROR)

    def test_etf_skips_market_cap_when_enabled(self):
        c = json.loads(json.dumps(self.cfg))
        c["universe"]["etf"]["include"] = True
        decision, _ = base.decide_market_gate(status="ok", market_cap=None, price=200, is_etf=True, cfg=c)
        self.assertEqual(decision, "kept")
        # 正股仍然要市值
        decision, _ = base.decide_market_gate(status="ok", market_cap=None, price=200, is_etf=False, cfg=c)
        self.assertEqual(decision, base.REASON_QUOTE_MISSING)

    def test_liquidity_classification(self):
        c = self.cfg
        self.assertEqual(base.classify_liquidity(avg_dollar_volume=5e8, valid_days=30, age_days=1, cfg=c)[0], "kept")
        self.assertEqual(base.classify_liquidity(avg_dollar_volume=1e6, valid_days=30, age_days=1, cfg=c)[0],
                         base.REASON_SMALLCAP)
        self.assertEqual(base.classify_liquidity(avg_dollar_volume=5e8, valid_days=30, age_days=60, cfg=c)[0],
                         base.REASON_STALE)
        self.assertEqual(base.classify_liquidity(avg_dollar_volume=5e8, valid_days=5, age_days=1, cfg=c)[0],
                         base.REASON_INSUFFICIENT)
        self.assertEqual(base.classify_liquidity(avg_dollar_volume=None, valid_days=30, age_days=1, cfg=c)[0],
                         base.REASON_INSUFFICIENT)

    def test_funnel_assert(self):
        ok = {
            "regular_securities": 10, "etf_excluded": 1, "market_gate_total": 9, "market_gate_kept": 6,
            base.REASON_MARKET_CAP: 1, base.REASON_PRICE: 1, base.REASON_QUOTE_MISSING: 1,
            base.REASON_QUOTE_ERROR: 0, base.REASON_SMALLCAP: 1, base.REASON_STALE: 1,
            base.REASON_INSUFFICIENT: 1, base.REASON_MISSING_CONFIRMED: 0, base.REASON_MANUAL: 1,
            "tradeable": 1, "download_missing_pending": 1, "quote_pending": 1,
        }
        base.assert_funnel(ok)  # 不抛
        bad = dict(ok)
        bad["tradeable"] = 2
        with self.assertRaises(AssertionError):
            base.assert_funnel(bad)
        # 取不到行情的档若被算进「排除」，漏斗就必须报错
        bad2 = dict(ok)
        bad2["quote_pending"] = 0
        with self.assertRaises(AssertionError):
            base.assert_funnel(bad2)

    def test_round_robin_shards(self):
        seq = [f"S{i:03d}" for i in range(10)]
        shards = base.split_into_shards(seq, 4, round_robin=True)
        self.assertEqual(len(shards), 4)
        self.assertEqual(sorted(x for s in shards for x in s), seq)
        self.assertEqual(shards[0], ["S000", "S004", "S008"])
        sizes = [len(s) for s in shards]
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_build_universe_frame_etf_switch(self):
        df, stats, etf_rows = upd.build_universe_frame(nasdaq_text(), other_text(), self.cfg)
        self.assertNotIn("SPY", set(df["Symbol"]))
        self.assertIn("SPY", set(etf_rows["Symbol"]))
        self.assertEqual(stats["etf_excluded"], 1)
        self.assertNotIn("WARR", set(df["Symbol"]))  # warrant 被 is_regular_security 剔掉

        c = json.loads(json.dumps(self.cfg))
        c["universe"]["etf"]["include"] = True
        df2, stats2, _ = upd.build_universe_frame(nasdaq_text(), other_text(), c)
        self.assertIn("SPY", set(df2["Symbol"]))
        self.assertEqual(stats2["etf_excluded"], 0)


class ConfigContractTests(unittest.TestCase):
    """仓里的 config/universe.yaml 与 requirements.txt 必须真的能用。

    2026-12-14 事故：仓里 requirements.txt 是老的（yfinance/pandas/numpy，没有 PyYAML），
    prepare 跑到 load_config() 才炸 ModuleNotFoundError，前面所有步骤都白跑。
    这一组用例就是把这种「依赖缺一行」提前到 10 秒内的自测里。
    """

    def test_repo_config_parses_with_pyyaml(self):
        path = ROOT / "config" / "universe.yaml"
        self.assertTrue(path.exists(), "config/universe.yaml 不存在")
        cfg = base.load_config(path)  # 缺 PyYAML 会抛 RuntimeError（带安装提示）
        self.assertFalse(cfg["universe"]["etf"]["include"])
        self.assertEqual(cfg["universe"]["market"]["min_market_cap_usd"], 3_000_000_000)
        self.assertEqual(cfg["universe"]["market"]["min_price_usd"], 12.0)
        self.assertEqual(cfg["universe"]["liquidity"]["min_avg_dollar_volume_30d_usd"], 15_000_000)
        self.assertEqual(cfg["universe"]["shards"]["count"], 4)

    def test_repo_config_has_no_unknown_keys(self):
        import yaml

        raw = yaml.safe_load((ROOT / "config" / "universe.yaml").read_text(encoding="utf-8")) or {}

        def walk(node, ref, path=""):
            for k, v in (node or {}).items():
                here = f"{path}.{k}" if path else k
                self.assertIn(k, ref, f"config/universe.yaml 里的 {here} 在默认配置里不存在（拼错就会静默失效）")
                if isinstance(v, dict):
                    walk(v, ref[k], here)

        walk(raw, base.DEFAULT_CONFIG)

    def test_missing_config_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            base.load_config(ROOT / "config" / "does-not-exist.yaml")

    def test_load_config_does_not_share_state(self):
        a = base.load_config(None)
        a["universe"]["quality"]["quote_retries"] = 99
        b = base.load_config(None)
        self.assertNotEqual(b["universe"]["quality"]["quote_retries"], 99)

    def test_requirements_include_pyyaml(self):
        req = ROOT / "requirements.txt"
        self.assertTrue(req.exists(), "requirements.txt 不存在")
        deps = [ln.strip().lower() for ln in req.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
        self.assertTrue(any(d.startswith("pyyaml") for d in deps), f"requirements.txt 缺 PyYAML：{deps}")
        for need in ("yfinance", "pandas", "numpy"):
            self.assertTrue(any(d.startswith(need) for d in deps), f"requirements.txt 缺 {need}：{deps}")


class QuoteFetchTests(unittest.TestCase):
    def setUp(self):
        self.cfg = base.load_config(None)
        self.cfg["universe"]["quality"]["quote_retries"] = 1
        self.cfg["universe"]["quality"]["quote_concurrency"] = 2
        # 测试里不要真的睡：退避/救援暂停一律归零，救援轮数默认关掉（需要的用例自己开）
        self.cfg["universe"]["quality"]["quote_backoff_s"] = [0]
        self.cfg["universe"]["quality"]["quote_rescue_attempts"] = 0
        self.cfg["universe"]["quality"]["quote_rescue_pause_s"] = 0
        self.tmp = tempfile.mkdtemp()
        self.log = str(Path(self.tmp) / "quote.log")

    def test_retry_recovers(self):
        calls = {"n": 0}

        def flaky(sym):
            if sym == "BADFIRST" and calls["n"] == 0:
                calls["n"] += 1
                raise RuntimeError("temporary")
            return 5e9, 20.0

        out = base.fetch_quotes(["BADFIRST", "OK"], self.cfg, self.log, provider=flaky)
        self.assertEqual(out["BADFIRST"]["status"], "ok")
        self.assertEqual(out["BADFIRST"]["attempts"], 2)
        self.assertEqual(out["OK"]["status"], "ok")

    def test_persistent_error(self):
        def broken(sym):
            raise RuntimeError("nope")

        out = base.fetch_quotes(["X"], self.cfg, self.log, provider=broken)
        self.assertEqual(out["X"]["status"], "error")
        self.assertIn("last_error", out["X"])

    def test_missing_fields(self):
        out = base.fetch_quotes(["Y"], self.cfg, self.log, provider=lambda s: (None, None))
        self.assertEqual(out["Y"]["status"], "missing")

    def test_rescue_pass_recovers_after_rate_limit(self):
        """并发阶段一直报错（模拟 IP 限流），救援慢扫才成功。"""
        self.cfg["universe"]["quality"]["quote_backoff_s"] = [0, 0]
        self.cfg["universe"]["quality"]["quote_rescue_attempts"] = 2
        self.cfg["universe"]["quality"]["quote_rescue_pause_s"] = 0
        state = {"concurrent_done": False}
        calls = {"n": 0}

        def throttled(sym):
            calls["n"] += 1
            # 前 4 次（1 次首轮 + 1 次重试 + 2 次救援里第一次）全部 429
            if calls["n"] <= 3:
                raise RuntimeError("429 Too Many Requests")
            return 5e9, 20.0

        out = base.fetch_quotes(["AAA"], self.cfg, self.log, provider=throttled)
        self.assertEqual(out["AAA"]["status"], "ok")
        self.assertGreaterEqual(out["AAA"]["attempts"], 4)
        log_text = Path(self.log).read_text(encoding="utf-8")
        self.assertIn("QUOTE_RETRY", log_text)
        self.assertIn("QUOTE_RESCUE", log_text)
        self.assertIn("QUOTE_SUMMARY", log_text)

    def test_rescue_gives_up_and_reports_error(self):
        self.cfg["universe"]["quality"]["quote_backoff_s"] = [0]
        self.cfg["universe"]["quality"]["quote_rescue_attempts"] = 1
        self.cfg["universe"]["quality"]["quote_rescue_pause_s"] = 0

        def always_429(sym):
            raise RuntimeError("429 Too Many Requests")

        out = base.fetch_quotes(["AAA", "BBB"], self.cfg, self.log, provider=always_429)
        self.assertEqual(out["AAA"]["status"], "error")
        self.assertEqual(out["BBB"]["status"], "error")
        log_text = Path(self.log).read_text(encoding="utf-8")
        self.assertIn("QUOTE_SUMMARY total=2 ok=0", log_text)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        (self.root / "config").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "universe").mkdir(parents=True, exist_ok=True)
        self.workspace = self.root / ".tmp" / "universe_update"
        self.cfg = base.load_config(None)
        self.cfg["universe"]["quality"]["min_quote_success_rate"] = 0.5   # 端到端放行 ERRX
        self.cfg["universe"]["quality"]["max_missing_ratio"] = 0.5
        self.patches = [
            mock.patch.object(upd, "ROOT", self.root),
            mock.patch.object(base, "fetch_text", side_effect=fake_fetch_text),
            mock.patch.object(base, "fetch_quotes", side_effect=lambda syms, cfg, log, provider=None: {
                s: {"market_cap": QUOTES.get(s, (None, None))[0],
                    "price": QUOTES.get(s, (None, None))[1],
                    "status": "error" if s == "ERRX" else ("ok" if s in QUOTES else "missing"),
                    "attempts": 1} for s in syms}),
            mock.patch.object(base, "download_with_retry", side_effect=fake_download_with_retry),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmpdir.cleanup()

    def _prepare(self, cfg=None):
        args = upd.argparse.Namespace(
            workspace_dir=str(self.workspace), shard_count=2, max_symbols=0,
            period="2mo", skip_if_fresh_days=0, force_refresh=True)
        return upd.run_prepare(args, cfg or self.cfg)

    def _run_shard(self, idx, cfg=None):
        args = upd.argparse.Namespace(workspace_dir=str(self.workspace), shard_index=idx,
                                      period="2mo", max_symbols=0)
        return upd.run_shard(args, cfg or self.cfg)

    def _aggregate(self, cfg=None):
        args = upd.argparse.Namespace(workspace_dir=str(self.workspace), period="2mo")
        return upd.run_aggregate(args, cfg or self.cfg)

    def test_pipeline_and_two_run_confirmation(self):
        prep = self._prepare()
        self.assertEqual(prep["status"], "prepared")
        self.assertEqual(prep["stats"]["etf_excluded"], 1)

        for idx in (1, 2):
            self._run_shard(idx)

        out = self._aggregate()
        counts = out["manifest"]["counts"]
        base.assert_funnel(counts)  # aggregate 内部也断言了，这里再确认

        self.assertEqual(counts["regular_securities"], 10)
        self.assertEqual(counts["etf_excluded"], 1)
        self.assertEqual(counts["market_gate_total"], 9)
        self.assertEqual(counts[base.REASON_MARKET_CAP], 1)     # MICRO
        self.assertEqual(counts[base.REASON_PRICE], 1)          # TINY
        self.assertEqual(counts[base.REASON_QUOTE_ERROR], 1)    # ERRX
        self.assertEqual(counts[base.REASON_SMALLCAP], 1)       # ILLQ
        self.assertEqual(counts[base.REASON_STALE], 1)          # STALE
        self.assertEqual(counts[base.REASON_INSUFFICIENT], 1)   # NEWCO
        self.assertEqual(counts["download_missing_pending"], 1)  # GONE，第一轮
        self.assertEqual(counts["quote_pending"], 1)             # ERRX：取不到数，挂账不排除
        self.assertEqual(counts[base.REASON_MANUAL], 0)
        self.assertEqual(counts["tradeable"], 2)                # AAPL + IBM

        pool = pd.read_csv(self.root / "data" / "universe" / "us_symbols.csv")
        self.assertEqual(set(pool["Symbol"]), {"AAPL", "IBM"})

        decisions = pd.read_csv(self.root / "data" / "universe" / "filter_decisions.csv")
        self.assertEqual(len(decisions), 9)
        self.assertEqual(
            decisions.loc[decisions["symbol"] == "MICRO", "decision"].iloc[0], base.REASON_MARKET_CAP)
        self.assertEqual(
            decisions.loc[decisions["symbol"] == "ERRX", "decision"].iloc[0], base.REASON_QUOTE_ERROR)

        etf_txt = (self.root / "data" / "universe" / "etf_excluded.txt").read_text(encoding="utf-8")
        self.assertIn("SPY", etf_txt)

        excl = json.loads((self.root / "data" / "universe" / "monthly_excluded_symbols.json").read_text(encoding="utf-8"))
        self.assertEqual(excl["counts"][base.REASON_SMALLCAP], 1)
        self.assertIn("ILLQ", excl["generated_symbols"])

        # 第二轮：GONE 由 pending 转 confirmed
        out2 = self._aggregate()
        c2 = out2["manifest"]["counts"]
        self.assertEqual(c2["download_missing_pending"], 0)
        self.assertEqual(c2[base.REASON_MISSING_CONFIRMED], 1)
        self.assertEqual(c2["tradeable"], 2)

        # ERRX（取不到行情）两轮之后也不会被写成排除，只会一直挂 quote_pending
        pending = json.loads((self.root / "data" / "universe" / "pending_missing.json").read_text(encoding="utf-8"))
        self.assertEqual(pending["quote_pending"], ["ERRX"])
        self.assertEqual(pending["pending"]["ERRX"]["kind"], "quote")
        self.assertEqual(pending["pending"]["ERRX"]["runs"], 2)
        excl2 = json.loads(
            (self.root / "data" / "universe" / "monthly_excluded_symbols.json").read_text(encoding="utf-8"))
        self.assertNotIn("ERRX", excl2["generated_symbols"])

    def test_manual_exclusion_takes_effect(self):
        (self.root / "config" / "exclude_symbols.txt").write_text("# manual\nIBM\n", encoding="utf-8")
        self._prepare()
        for idx in (1, 2):
            self._run_shard(idx)
        out = self._aggregate()
        counts = out["manifest"]["counts"]
        self.assertEqual(counts[base.REASON_MANUAL], 1)
        self.assertEqual(counts["tradeable"], 1)
        pool = pd.read_csv(self.root / "data" / "universe" / "us_symbols.csv")
        self.assertEqual(set(pool["Symbol"]), {"AAPL"})

    def test_quote_quality_gate_raises(self):
        strict = json.loads(json.dumps(self.cfg))
        strict["universe"]["quality"]["min_quote_success_rate"] = 0.99
        self._prepare(strict)
        with self.assertRaises(RuntimeError):
            self._run_shard(2, strict)

    def test_manual_overrides_liquidity_and_pending(self):
        """手动排除命中「已被流动性剔」或「已在 download pending」的标的时不得双算。

        ILLQ 本来会写成 avg_dollar_volume_below_15m；GONE 本来会进 download pending。
        两者都在 config/exclude_symbols.txt 里 → 只留 manual 一条，漏斗等式必须成立。
        """
        (self.root / "config" / "exclude_symbols.txt").write_text("# manual\nILLQ\nGONE\n", encoding="utf-8")
        self._prepare()
        for idx in (1, 2):
            self._run_shard(idx)

        out = self._aggregate()
        counts = out["manifest"]["counts"]
        base.assert_funnel(counts)  # 修前这里会炸：tradeable(2)+excluded(3)+pending(1) != kept(4)
        self.assertEqual(counts[base.REASON_MANUAL], 2)          # ILLQ + GONE
        self.assertEqual(counts[base.REASON_SMALLCAP], 0)        # ILLQ 改记 manual，不再叠加
        self.assertEqual(counts["download_missing_pending"], 0)  # GONE 立即生效，不等两轮
        self.assertEqual(counts["tradeable"], 2)                 # AAPL + IBM

        excl = json.loads(
            (self.root / "data" / "universe" / "monthly_excluded_symbols.json").read_text(encoding="utf-8"))
        symbols = [r["symbol"] for r in excl["rows"]]
        self.assertEqual(sorted(symbols), ["GONE", "ILLQ", "NEWCO", "STALE"])  # 每档只有一行
        self.assertEqual(len(symbols), len(set(symbols)))
        by_sym = {r["symbol"]: r["reason"] for r in excl["rows"]}
        self.assertEqual(by_sym["ILLQ"], base.REASON_MANUAL)          # 手动顶掉流动性
        self.assertEqual(by_sym["GONE"], base.REASON_MANUAL)          # 手动顶掉 pending
        self.assertEqual(by_sym["STALE"], base.REASON_STALE)          # 其余不受影响
        self.assertEqual(by_sym["NEWCO"], base.REASON_INSUFFICIENT)
        detail = {r["symbol"]: r["detail"] for r in excl["rows"]}
        self.assertIn("override", detail["ILLQ"])
        self.assertIn(base.REASON_SMALLCAP, detail["ILLQ"])
        self.assertIn("override", detail["GONE"])

        txt = (self.root / "data" / "universe" / "monthly_excluded_symbols.txt").read_text(encoding="utf-8").split()
        self.assertEqual(sorted(txt), ["GONE", "ILLQ", "NEWCO", "STALE"])

        pool = pd.read_csv(self.root / "data" / "universe" / "us_symbols.csv")
        self.assertEqual(set(pool["Symbol"]), {"AAPL", "IBM"})

        # 再跑一轮：手动排除不会因为「两轮确认」被改记成 download_missing_confirmed
        out2 = self._aggregate()
        c2 = out2["manifest"]["counts"]
        base.assert_funnel(c2)
        self.assertEqual(c2[base.REASON_MANUAL], 2)
        self.assertEqual(c2[base.REASON_MISSING_CONFIRMED], 0)
        self.assertEqual(c2["tradeable"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
