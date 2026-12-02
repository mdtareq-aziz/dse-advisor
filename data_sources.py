"""data_sources.py - extra, OPTIONAL data sources for share_advisor.

Every source fails soft: a slow or broken website never stops the analysis,
it just shows up as "unavailable" in the source list.

Sources
  * DSE (through bdshare): DSEX index history, dividend declarations with
    record dates, price-sensitive news and corporate announcements.
  * StockNow (public pages): an independent price to cross-check against DSE,
    plus category (A/B/N/Z/SME), sector, 52-week range and index moves.

Not included on purpose: AmarStock. It is a JavaScript app with paid
features and no public data interface, so scraping it would break its terms
and could not be tested here.

Politeness for the scraped site: robots.txt is read first and respected
(if it cannot be read, the site is skipped), requests are spaced at least a
second apart, results are cached for minutes, and failures trigger a
cool-down instead of retries.
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable
from urllib import robotparser
from urllib.parse import unquote, urlparse

import lxml.html
import pandas as pd
import requests

STOCKNOW_BASE = "https://stocknow.com.bd"
_UA = "dse-share-advisor/1.0 (personal research; low volume)"
_HEADERS = {"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml"}
MIN_GAP_SECONDS = 1.0       # minimum spacing between requests to one website
BOARD_TTL = 600             # price board is reused for 10 minutes
PAGE_TTL = 300              # a share's page is reused for 5 minutes
INDEX_TTL = 3 * 3600        # DSEX history changes once a day
FAIL_COOLDOWN = 120         # after a failure, do not retry for 2 minutes
GATHER_TIMEOUT = 30         # seconds to wait for each parallel source


# ------------------------------------------------------------------- types --
@dataclass
class SourceStatus:
    """One line in the 'where did this data come from' list."""
    name: str
    ok: bool
    detail: str = ""
    price: float | None = None
    updated: str | None = None


@dataclass
class ExternalSnapshot:
    """What StockNow shows for one share (all fields optional)."""
    symbol: str
    price: float | None = None
    change_pct: float | None = None
    open: float | None = None
    high: float | None = None
    low: float | None = None
    ycp: float | None = None
    week52_high: float | None = None
    week52_low: float | None = None
    sector: str | None = None
    category: str | None = None          # A / B / N / Z / SME
    instrument: str | None = None        # Listed stock / SME listing / Index or instrument
    trades: int | None = None
    volume: int | None = None
    value_bdt: float | None = None
    updated: datetime | None = None
    dsex_value: float | None = None
    dsex_change_pct: float | None = None
    sector_change_pct: float | None = None


@dataclass
class Context:
    """Everything the engine may use beyond the price history. All optional."""
    index_hist: pd.DataFrame | None = None        # columns: date, dsex
    ext: ExternalSnapshot | None = None
    dividends: list[dict] = field(default_factory=list)   # newest first
    news: list[dict] = field(default_factory=list)        # newest first
    sources: list[SourceStatus] = field(default_factory=list)


@dataclass
class BoardEntry:
    symbol: str
    path: str
    change_pct: float | None
    price: float | None
    updated: datetime | None
    category: str | None
    instrument: str | None


# ------------------------------------------------------- polite HTTP client --
_http_lock = threading.Lock()
_last_hit: dict[str, float] = {}
_robots: dict[str, tuple[float, robotparser.RobotFileParser | None]] = {}


def _http_get(url: str, timeout: float = 15.0) -> str:
    """GET with a minimum gap between calls to the same host."""
    host = urlparse(url).netloc
    with _http_lock:
        wait = MIN_GAP_SECONDS - (time.time() - _last_hit.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last_hit[host] = time.time()
    resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def robots_allows(base: str, path: str) -> bool:
    """True only if the site's robots.txt lets us fetch `path`.

    No robots.txt (404) means no restrictions. If robots.txt cannot be read
    for any other reason we do NOT fetch, to be safe.
    """
    now = time.time()
    cached = _robots.get(base)
    if cached is None or now - cached[0] > 6 * 3600:
        parser: robotparser.RobotFileParser | None = None
        try:
            resp = requests.get(base + "/robots.txt", headers=_HEADERS, timeout=10)
            if resp.status_code == 200 or resp.status_code in (404, 410):
                parser = robotparser.RobotFileParser()
                parser.parse(resp.text.splitlines() if resp.status_code == 200 else [])
                parser.modified()
        except requests.RequestException:
            parser = None
        _robots[base] = cached = (now, parser)
    parser = cached[1]
    return bool(parser and parser.can_fetch(_UA, base + path))


# --------------------------------------------------------- StockNow parsing --
_MULT = {"thousand": 1e3, "lakh": 1e5, "million": 1e6, "crore": 1e7, "billion": 1e9}
_TS = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"


def _to_float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(text.replace(",", "").strip())
    except ValueError:
        return None


def _blob(html: str) -> str:
    """All visible text of a page as one whitespace-normalised string."""
    root = lxml.html.fromstring(html)
    for bad in root.xpath("//script|//style|//noscript|//template"):
        bad.drop_tree()
    return " ".join(" ".join(root.itertext()).split()).replace("\u2212", "-")


def _ts(text: str | None) -> datetime | None:
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S") if text else None
    except ValueError:
        return None


def _value_bdt(blob: str) -> float | None:
    m = re.search(r"\bValue\s+([\d,]+(?:\.\d+)?)\s*(thousand|lakh|million|crore|billion)?\s*BDT",
                  blob)
    if not m:
        return None
    base = _to_float(m.group(1))
    return base * _MULT.get(m.group(2) or "", 1.0) if base is not None else None


def parse_stock_page(html: str) -> dict:
    """Pull the facts out of a StockNow stock page. Missing facts are None."""
    blob = _blob(html)

    def labelled(label: str, pattern: str = r"[\d,]+(?:\.\d+)?") -> float | None:
        m = re.search(rf"(?<!\w){re.escape(label)}\s+({pattern})", blob)
        return _to_float(m.group(1)) if m else None

    out: dict = {k: None for k in (
        "price", "change", "change_pct", "open", "high", "low", "ycp",
        "week52_high", "week52_low", "sector", "category", "instrument",
        "trades", "volume", "value_bdt", "updated")}

    m = re.search(r"Market snapshot\s+([\d,]+(?:\.\d+)?)\s*BDT\s+([+-]?[\d,.]+)\s*"
                  r"\(\s*([+-]?[\d.,]+)\s*%\s*\)", blob)
    if m:
        out["price"], out["change"], out["change_pct"] = (
            _to_float(m.group(1)), _to_float(m.group(2)), _to_float(m.group(3)))
    out.update(open=labelled("Open"), high=labelled("High"), low=labelled("Low"),
               ycp=labelled("YCP"), week52_high=labelled("52 week high"),
               week52_low=labelled("52 week low"), value_bdt=_value_bdt(blob))
    trades, volume = labelled("Trades", r"[\d,]+"), labelled("Volume", r"[\d,]+")
    out["trades"] = int(trades) if trades is not None else None
    out["volume"] = int(volume) if volume is not None else None

    tail = blob.split("at a glance", 1)[-1]
    m = re.search(r"\bSector\s+(?P<sector>.+?)\s+Category\s+(?P<cat>[A-Za-z0-9/]+)\s+"
                  r"Type\s+(?P<type>.+?)\s+Trades\s", tail)
    if m:
        out["sector"], out["category"], out["instrument"] = (
            m.group("sector").strip(), m.group("cat"), m.group("type").strip())
    m = re.search(rf"Source updated:\s*{_TS}", blob)
    out["updated"] = _ts(m.group(1)) if m else None
    return out


def parse_price_board(html: str) -> dict[str, BoardEntry]:
    """Parse StockNow's price board: one entry per symbol (shares, funds,
    bonds, sector indices, DSEX ...)."""
    root = lxml.html.fromstring(html)
    entries: dict[str, BoardEntry] = {}
    for a in root.xpath("//a[@href]"):
        href = a.get("href", "")
        m = re.search(r"/stocks/([^/?#]+)/", href)
        if not m:
            continue
        symbol = unquote(m.group(1))
        text = " ".join(" ".join(a.itertext()).split()).replace("\u2212", "-")
        rest = text[len(symbol):].lstrip() if text.startswith(symbol) else text

        chg = re.match(r"([+-]?\d[\d,]*(?:\.\d+)?|N/A)\s*%", rest)
        price = re.search(r"([\d,]+(?:\.\d+)?|N/A)\s*BDT\s+Source updated:\s*" + _TS, text)
        cat = re.search(r"Category\s+([A-Za-z0-9/]+)", text)
        inst = re.search(r"(Listed stock|SME listing|Index or instrument)", text)
        entries[symbol] = BoardEntry(
            symbol=symbol,
            path=urlparse(href).path,
            change_pct=_to_float(chg.group(1)) if chg else None,
            price=_to_float(price.group(1)) if price else None,
            updated=_ts(price.group(2)) if price else None,
            category=cat.group(1) if cat else None,
            instrument=inst.group(1) if inst else None)
    return entries


# ---------------------------------------------------------- StockNow fetch --
_board_cache: dict = {"at": 0.0, "entries": None, "failed_at": 0.0}
_page_cache: dict[str, tuple[float, ExternalSnapshot]] = {}


def _get_board() -> dict[str, BoardEntry]:
    now = time.time()
    if _board_cache["entries"] is not None and now - _board_cache["at"] < BOARD_TTL:
        return _board_cache["entries"]
    if now - _board_cache["failed_at"] < FAIL_COOLDOWN:
        raise RuntimeError("StockNow did not respond a moment ago; waiting before retrying")
    try:
        entries = parse_price_board(_http_get(STOCKNOW_BASE + "/price-board", timeout=25))
    except Exception:
        _board_cache["failed_at"] = now
        raise
    if len(entries) < 20:
        _board_cache["failed_at"] = now
        raise RuntimeError("StockNow price board looked empty or changed layout")
    _board_cache.update(at=now, entries=entries, failed_at=0.0)
    return entries


def fetch_stocknow(symbol: str) -> tuple[ExternalSnapshot | None, SourceStatus]:
    """StockNow facts for one share, or (None, status) explaining why not."""
    name, sym = "StockNow", symbol.strip().upper()
    hit = _page_cache.get(sym)
    if hit and time.time() - hit[0] < PAGE_TTL:
        snap = hit[1]
        return snap, SourceStatus(name, True, "cached", snap.price,
                                  snap.updated.strftime("%Y-%m-%d %H:%M") if snap.updated else None)
    try:
        if not robots_allows(STOCKNOW_BASE, "/price-board"):
            return None, SourceStatus(name, False, "skipped: robots.txt does not allow "
                                      "automated access (or could not be read)")
        board = _get_board()
        entry = board.get(sym)
        if entry is None:
            return None, SourceStatus(name, False, "symbol not found on StockNow")

        snap = ExternalSnapshot(sym, entry.price, entry.change_pct, category=entry.category,
                                instrument=entry.instrument, updated=entry.updated)
        detail = "price board"
        if robots_allows(STOCKNOW_BASE, entry.path):
            try:
                page = parse_stock_page(_http_get(STOCKNOW_BASE + entry.path))
                for key in ("open", "high", "low", "ycp", "week52_high", "week52_low", "sector",
                            "trades", "volume", "value_bdt"):
                    setattr(snap, key, page[key])
                snap.price = page["price"] or snap.price
                snap.change_pct = page["change_pct"] if page["change_pct"] is not None else snap.change_pct
                snap.category = page["category"] or snap.category
                snap.instrument = page["instrument"] or snap.instrument
                snap.updated = page["updated"] or snap.updated
                detail = "stock page"
            except Exception:
                detail = "price board only (stock page unavailable)"
        dsex = board.get("DSEX")
        if dsex:
            snap.dsex_value, snap.dsex_change_pct = dsex.price, dsex.change_pct
        if snap.sector and snap.sector in board:
            snap.sector_change_pct = board[snap.sector].change_pct
        _page_cache[sym] = (time.time(), snap)
        return snap, SourceStatus(name, True, detail, snap.price,
                                  snap.updated.strftime("%Y-%m-%d %H:%M") if snap.updated else None)
    except Exception as exc:  # optional source: never break the analysis
        return None, SourceStatus(name, False, f"unavailable ({str(exc)[:110]})")


# ------------------------------------------------------ DSE extras (bdshare) --
_index_cache: dict = {"at": 0.0, "df": None, "failed_at": 0.0}


def normalize_index_history(raw: pd.DataFrame) -> pd.DataFrame | None:
    """bdshare's market summary -> a clean frame with columns date, dsex."""
    if raw is None or raw.empty:
        return None
    cols = {str(c).strip().lower(): c for c in raw.columns}
    date_col, idx_col = cols.get("date"), cols.get("dsex index")
    if date_col is None or idx_col is None:
        return None
    df = pd.DataFrame({
        "date": pd.to_datetime(raw[date_col], errors="coerce"),
        "dsex": pd.to_numeric(raw[idx_col].astype(str).str.replace(",", ""), errors="coerce"),
    }).dropna()
    df = df[df["dsex"] > 0].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df if len(df) >= 30 else None


def fetch_index_history(days: int = 150) -> tuple[pd.DataFrame | None, SourceStatus]:
    name, now = "DSE market index (bdshare)", time.time()
    if _index_cache["df"] is not None and now - _index_cache["at"] < INDEX_TTL:
        df = _index_cache["df"]
        return df, SourceStatus(name, True, f"cached, {len(df)} days")
    if now - _index_cache["failed_at"] < FAIL_COOLDOWN:
        return None, SourceStatus(name, False, "did not respond a moment ago")
    try:
        from bdshare import get_market_info_more_data
        end = date.today()
        df = normalize_index_history(
            get_market_info_more_data(str(end - timedelta(days=days)), str(end)))
        if df is None:
            raise ValueError("index history was empty or in an unexpected layout")
    except Exception as exc:
        _index_cache["failed_at"] = now
        return None, SourceStatus(name, False, f"unavailable ({str(exc)[:110]})")
    _index_cache.update(at=now, df=df, failed_at=0.0)
    return df, SourceStatus(name, True, f"{len(df)} days",
                            updated=df["date"].iloc[-1].strftime("%Y-%m-%d"))


def _clean(value):
    """NaN / NaT / empty -> None; everything else as plain text or number."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NaT:
        return None
    text = str(value).strip()
    return text or None


def normalize_dividends(df: pd.DataFrame | None, limit: int = 3) -> list[dict]:
    """bdshare dividend declarations (symbol, company, yearEnd, dividend,
    agmDate, recordDate, venue, time, date), newest first."""
    if df is None or df.empty:
        return []
    keep = ["yearEnd", "dividend", "agmDate", "recordDate", "date"]
    return [{k: _clean(row.get(k)) for k in keep} for _, row in df.head(limit).iterrows()]


def normalize_news(frames: list[tuple[str, pd.DataFrame | None]], limit: int = 6) -> list[dict]:
    """bdshare news rows (code, title, news, date) -> one list, newest first."""
    seen: set[str] = set()
    rows: list[dict] = []
    for kind, df in frames:
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            title = _clean(r.get("title"))
            if not title or title in seen:
                continue
            seen.add(title)
            rows.append({"kind": kind, "title": title, "date": _clean(r.get("date")),
                         "text": (_clean(r.get("news")) or "")[:400]})
    rows.sort(key=lambda x: pd.to_datetime(x["date"], errors="coerce")
              if x["date"] else pd.Timestamp.min, reverse=True)
    return rows[:limit]


def fetch_dividends(symbol: str) -> tuple[list[dict], SourceStatus]:
    name = "DSE dividend declarations (bdshare)"
    try:
        from bdshare import get_dividend_declarations
        rows = normalize_dividends(get_dividend_declarations(code=symbol))
        return rows, SourceStatus(name, True, f"{len(rows)} declaration(s) in the last 180 days")
    except Exception as exc:
        return [], SourceStatus(name, False, f"unavailable ({str(exc)[:110]})")


def fetch_news(symbol: str) -> tuple[list[dict], SourceStatus]:
    name = "DSE news (bdshare)"
    frames: list[tuple[str, pd.DataFrame | None]] = []
    errors = 0
    try:
        from bdshare import BDShareError, get_corporate_announcements, get_price_sensitive_news
    except Exception as exc:
        return [], SourceStatus(name, False, f"unavailable ({str(exc)[:110]})")
    for kind, func in (("Price sensitive", get_price_sensitive_news),
                       ("Announcement", get_corporate_announcements)):
        try:
            frames.append((kind, func(code=symbol)))
        except BDShareError as exc:
            if "no " not in str(exc).lower() or "found" not in str(exc).lower():
                errors += 1            # "No ... found" just means nothing to report
        except Exception:
            errors += 1
    rows = normalize_news(frames)
    if errors == 2:
        return [], SourceStatus(name, False, "unavailable (both news feeds failed)")
    return rows, SourceStatus(name, True, f"{len(rows)} item(s)")


# ------------------------------------------------------------- orchestrator --
def gather_context(symbol: str, use_stocknow: bool = True) -> Context:
    """Fetch every optional source in parallel; each one fails soft."""
    tasks: dict[str, Callable] = {
        "index": fetch_index_history,
        "dividends": lambda: fetch_dividends(symbol),
        "news": lambda: fetch_news(symbol),
    }
    if use_stocknow:
        tasks["stocknow"] = lambda: fetch_stocknow(symbol)

    ctx = Context()
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = {k: pool.submit(fn) for k, fn in tasks.items()}
        for key, fut in futures.items():
            try:
                data, status = fut.result(timeout=GATHER_TIMEOUT)
            except Exception as exc:
                label = {"index": "DSE market index (bdshare)", "dividends": "DSE dividend "
                         "declarations (bdshare)", "news": "DSE news (bdshare)",
                         "stocknow": "StockNow"}[key]
                ctx.sources.append(SourceStatus(label, False, f"unavailable ({str(exc)[:90] or 'timed out'})"))
                continue
            ctx.sources.append(status)
            if key == "index":
                ctx.index_hist = data
            elif key == "dividends":
                ctx.dividends = data
            elif key == "news":
                ctx.news = data
            else:
                ctx.ext = data
    if not use_stocknow:
        ctx.sources.append(SourceStatus("StockNow", False, "turned off"))
    return ctx
