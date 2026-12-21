import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from config import Config
from experiments.adaptive import RangeSearchConfig
from experiments.progress import GridProgress, dashboard, duration
from experiments.statistics import load_experiment
from experiments.training import run_experiment


class GridProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = Config(
            n_fine=4, n_exercise=2, M_train=32, M_test=64, K=1, H_grid=(0.3, 0.5), mu_grid=(-1.0, 0.0, 1.0)
        )

    def snapshot(self):
        data = json.loads((self.root / "progress.json").read_text())
        assert "Готово H" in dashboard(data)
        return data

    def test_expansion_and_resume(self) -> None:
        def pilot():
            return GridProgress(self.root, self.cfg, search=RangeSearchConfig(), display=False)

        with patch("experiments.progress.time.monotonic") as clock:
            clock.return_value = 10
            with self.assertRaises(KeyboardInterrupt), pilot() as report:
                report({"stage": "range", "H": 0.3, "lower": -6, "upper": 4, "total": 41, "expansions": 1})
                report({"stage": "training", "H": 0.3, "mu": -6})
                clock.return_value = 15
                raise KeyboardInterrupt
            assert self.snapshot()["status"] == "Остановлено"
            clock.return_value = 500
            with self.assertRaises(KeyboardInterrupt), pilot() as report:
                report({"stage": "range", "H": 0.3, "lower": -4, "upper": 4, "total": 33, "expansions": 0})
                report({"stage": "testing", "H": 0.3, "mu": -6, "n": 16})
                clock.return_value = 502
                report({"stage": "node", "H": 0.3, "mu": -6})
                report({"stage": "node", "H": 0.3, "mu": -6})
                data = self.snapshot()
                assert data["eta_h"] == 40 * 7
                assert data["eta"] == 73 * 7
                assert data["rows"][0]["expansions"] == 1
                raise KeyboardInterrupt
        assert duration(90000) == "25:00:00"

    def test_main_cache(self) -> None:
        def run(saved) -> None:
            with GridProgress(self.root, self.cfg, saved=saved, display=False) as report:
                run_experiment(self.cfg, self.root, batch_size=16, M_validation=32, progress=report)

        run(None)
        before = self.snapshot()
        assert all(r["finished"] for r in before["rows"])
        run(load_experiment(self.root, epsilon=None)[1])
        assert before["rows"] == self.snapshot()["rows"]
        with (self.root / "timings.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 6
