"""Notebook dashboard for adaptive range search and fixed-grid training."""

import csv
import json
import time
from html import escape
from pathlib import Path

from experiments.adaptive import _grid
from infrastructure.storage import atomic_json


def duration(seconds) -> str:
    if seconds is None:
        return "—"
    if 0 < seconds < 1:
        return "менее 1 с"
    hours, rem = divmod(round(seconds), 3600)
    return f"{hours:02}:{rem // 60:02}:{rem % 60:02}"


def _bar(label, value, total) -> str:
    count = "" if value is None else f" {value:,} / {total:,}"
    attr = "" if value is None else f'value="{value}"'
    return f'<div><progress style="width:35%" max="{total}" {attr}></progress> {label}{count}</div>'


def dashboard(data):
    rows = data["rows"]
    pilot = data["pilot"]
    title = "Подбор диапазонов" if pilot else "Основная сетка"
    parts = [
        f"<b>{title} · {escape(data['status'])}</b> · {data['updated']}",
        _bar("Готово H", sum(r["finished"] for r in rows), len(rows)),
    ]
    rate = data.get("throughput")
    if rate:
        parts.append(f"<div>{60 / rate:.2f} пар/мин · занято процессов {len(data['running'])} из {data['workers']}")
        if data.get("baseline"):
            parts.append(f" · ускорение ×{data['baseline'] / rate:.2f}")
        parts.append("</div>")
    current = data["current"]
    if current:
        row = next(r for r in rows if r["H"] == current["H"])
        parts.append(
            _bar(f"μ при H={row['H']:g} [{row['lower']:g}, {row['upper']:g}]", row["done"], row["total"])
            + f"До конца диапазона ≈ {duration(data['eta_h'])}"
        )
        if "mu" in current:
            stage = "Обучение и валидация" if current["stage"] == "training" else "Тест"
            label = f"{stage} · H={row['H']:g}, μ={current['mu']:g} · {duration(current['seconds'])}"
            parts.append(_bar(label, current.get("n"), data["M_test"]))
        elif not row["finished"] and row["done"] == row["total"]:
            parts.append("Проверка границ")
    count = f"{sum(r['done'] for r in rows):,}"
    if not pilot:
        count += f" / {sum(r['total'] for r in rows):,}"
    avg = data["mean"]
    speed = "—" if avg is None else f"{avg:.2f} с"
    if avg is not None and not any(r["timed"] for r in rows):
        speed += " (по подбору)"
    parts.append(
        f"<p>Готово пар {count} · С начала запуска {duration(data['session_seconds'])}"
        f" · Время расчёта пар {duration(data['elapsed'])}"
        f" · Среднее на пару {speed} · Осталось ≈ {duration(data['eta'])}</p>"
    )
    if pilot and data["status"] != "Готово":
        parts.append(
            "Прогноз учитывает среднее число узлов по завершённым H. "
            "До первого готового H учитываются только известные диапазоны."
        )
    parts.append(
        '<div style="max-height:360px;overflow:auto"><table><thead><tr>'
        "<th>H</th><th>Диапазон μ</th><th>Готово</th><th>Расширений</th>"
        "<th>Последняя μ</th><th>Секунд на неё</th><th>Среднее, с</th>"
        "<th>Время пар</th><th>Статус</th></tr></thead><tbody>"
    )
    for r in sorted(rows, key=lambda x: x["H"] != current.get("H")):
        status = "Готово" if r["finished"] else "Ожидает"
        if current.get("H") == r["H"] and not r["finished"]:
            status = escape(data["status"])
        mean = f"{r['seconds'] / r['timed']:.2f}" if r["timed"] else "—"
        parts.append(
            f"<tr><td>{r['H']:g}</td><td>[{r['lower']:g}, {r['upper']:g}]</td>"
            f"<td>{r['done']}/{r['total']}</td><td>{r['expansions']}</td>"
            f"<td>{r['last_mu']}</td><td>{r['last_seconds']}</td>"
            f"<td>{mean}</td><td>{duration(r['seconds'])}</td><td>{status}</td></tr>"
        )
    return "".join(parts) + "</tbody></table></div>"


class GridProgress:
    def __init__(self, directory, cfg, *, search=None, saved=None, display=True, n_workers=1, baseline=None) -> None:
        self.directory = Path(directory)
        self.n_workers = n_workers
        self.baseline = baseline
        self.running = {}
        self.path = self.directory / "progress.json"
        self.csv = self.directory / "timings.csv"
        self.pilot = search is not None
        self.M_test = cfg.M_test
        self.display = display
        self.handle = None
        self.current = {}
        self.last_draw = 0
        self.rows = {}
        self.done = set()
        self.previous = {}
        self.fallback = None
        if self.path.exists():
            self.previous = json.loads(self.path.read_text())
        if self.pilot:
            initial = _grid(search.initial_min, search.initial_max, search.pilot_step)
            for path in (self.directory / "pilot/nodes").glob("*.json"):
                node = json.loads(path.read_text())
                self.done.add((node["H"], node["mu"]))
        else:
            if saved is not None:
                self.done.update(saved.loc[saved.complete, ["H", "mu"]].itertuples(index=False, name=None))
            pilot_path = self.directory / "preflight/progress.json"
            if pilot_path.exists():
                pilot = json.loads(pilot_path.read_text())
                self.fallback = pilot.get("throughput") or pilot["mean"]
        for h in cfg.H_grid:
            mus = initial if self.pilot else cfg.mu_values(h)
            self.rows[h] = {
                "H": float(h),
                "lower": mus[0],
                "upper": mus[-1],
                "total": len(mus),
                "done": 0,
                "timed": 0,
                "seconds": 0.0,
                "expansions": 0,
                "finished": False,
                "last_mu": "—",
                "last_seconds": "—",
            }
        for h, _mu in self.done:
            self.rows[h]["done"] += 1
        if self.pilot:
            for old in self.previous.get("rows", []):
                row = self.rows[old["H"]]
                self._range(row, old)
                row["finished"] = old["finished"] and row["done"] == row["total"]
        else:
            for row in self.rows.values():
                row["finished"] = row["done"] == row["total"]
        if self.csv.exists():
            seen = set()
            with self.csv.open() as stream:
                for item in csv.DictReader(stream):
                    key = float(item["H"]), float(item["mu"])
                    if key in self.done and key not in seen:
                        self._add_time(*key, float(item["seconds"]))
                        seen.add(key)

    @staticmethod
    def _range(row, event) -> None:
        for field in ("lower", "upper", "total", "expansions"):
            row[field] = event[field]

    def _add_time(self, h, mu, seconds) -> None:
        row = self.rows[h]
        row["timed"] += 1
        row["seconds"] += seconds
        row.update(last_mu=f"{mu:g}", last_seconds=f"{seconds:.2f}")

    def __enter__(self):
        self.session_start = time.monotonic()
        self.prior_wall = self.previous.get("wall_seconds", 0)
        self.start_count = len(self.done)
        self.throughput = self.previous.get("throughput") or self.fallback
        self.directory.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.current = {}
            self._draw("Готово")
        elif self.current:
            self._draw("Остановлено" if kind is KeyboardInterrupt else "Ошибка")

    def __call__(self, event):
        stage, h = event["stage"], event["H"]
        row = self.rows[h]
        now = time.monotonic()
        if stage in ("range", "range_done"):
            # A resumed search replays earlier, smaller ranges from cache.
            if stage == "range" and event["total"] >= row["total"]:
                self._range(row, event)
            if stage == "range_done":
                row["finished"] = True
            self.current = {"H": h}
        else:
            mu = event["mu"]
            key = h, mu
            if key in self.done:
                return
            if key not in self.running:
                previous = self.previous.get("running", [self.previous.get("current", {})])
                paused = next((e["seconds"] for e in previous if (e.get("H"), e.get("mu")) == key), 0)
                self.running[key] = (now - paused, {})
            started = self.running[key][0]
            if stage == "node":
                seconds = now - started
                del self.running[key]
                with self.csv.open("a", newline="") as stream:
                    writer = csv.writer(stream)
                    if not stream.tell():
                        writer.writerow(["H", "mu", "seconds"])
                    writer.writerow([h, mu, seconds])
                self.done.add(key)
                self._add_time(h, mu, seconds)
                row["done"] += 1
                row["finished"] = not self.pilot and row["done"] == row["total"]
                self.current = next((e for _, e in self.running.values()), {"H": h})
            else:
                self.current = dict(event)
                self.running[key] = started, self.current
                if stage == "test" and now - self.last_draw < 0.5 and event["n"] != self.M_test:
                    return
        self._draw("В работе")

    def _draw(self, status) -> None:
        self.last_draw = time.monotonic()
        rows = list(self.rows.values())
        for start, event in self.running.values():
            event["seconds"] = self.last_draw - start
        wall = self.prior_wall + self.last_draw - self.session_start
        if len(self.done) > self.start_count and wall > 0:
            self.throughput = wall / len(self.done)
        seconds = sum(r["seconds"] for r in rows)
        timed = sum(r["timed"] for r in rows)
        mean = seconds / timed if timed else self.fallback
        # Include setup and overlap between workers in wall time per completed pair.
        rate_all = self.throughput or mean
        self.throughput = rate_all
        finished = [r["total"] for r in rows if r["finished"]]
        typical = sum(finished) / len(finished) if self.pilot and finished else 0
        remaining = sum(max(typical, r["total"]) - r["done"] for r in rows if not r["finished"])
        active = self.rows.get(self.current.get("H"))
        eta_h = None
        if active and mean and active["done"] < active["total"]:
            rate = active["seconds"] / active["timed"] if active["timed"] else mean
            eta_h = (active["total"] - active["done"]) * (rate_all if self.n_workers > 1 else rate)
        data = {
            "wall_seconds": wall,
            "throughput": rate_all,
            "workers": self.n_workers,
            "baseline": self.baseline,
            "running": [event for _, event in self.running.values()],
            "session_seconds": self.last_draw - self.session_start,
            "rows": rows,
            "current": self.current,
            "pilot": self.pilot,
            "M_test": self.M_test,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "mean": mean,
            "elapsed": seconds + sum(e["seconds"] for _, e in self.running.values()),
            "eta_h": eta_h,
            "eta": remaining * rate_all if rate_all and remaining else None,
        }
        atomic_json(self.path, data)
        if self.display:
            self.handle = _show(data, self.handle)


def _show(data, handle):
    from IPython.display import HTML, display

    html = HTML(dashboard(data))
    if handle is None:
        return display(html, display_id=True)
    handle.update(html)
    return handle


def watch_progress(directory, interval=2) -> None:
    """Read only the selected phase. Interrupting this loop never stops training."""
    path = Path(directory) / "progress.json"
    handle = None
    while True:
        data = json.loads(path.read_text())
        handle = _show(data, handle)
        if data["status"] != "В работе":
            return
        time.sleep(interval)
