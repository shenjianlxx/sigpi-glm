# CLAUDE.md

Fast GLM engine (Rust core + PyO3) for insurance pricing; goal: Emblem-class speed.
Read README.md first — it holds the agreed design targets, progress, key decisions and the roadmap.
The user communicates in Chinese; reply in Chinese.

## Commands

- Setup (once): `uv venv --python 3.12 .venv && uv pip install --python .venv numpy pandas scipy statsmodels glum maturin pytest`
- Build + install extension: `VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --uv --release`
  (plain `cargo build` of glm-py fails to link on macOS — use maturin; `cargo build -p glm-core` is fine)
- Tests: `.venv/bin/python -m pytest tests -q` (auto-generates data/small if missing)
- Bench: `bench/gen_data.py --n 10000000 --out data/large --seed 11`, then `bench/quick_bench.py data/large`

## Rules

- Performance numbers only count when measured on the user's Apple M5. A cloud/Linux session may
  develop and run tests, but must not report its timings as the benchmark result.
- Every change to fitting math must keep `tests/test_vs_statsmodels.py` passing (coef atol 1e-7).
- Optimize only with profiling evidence; keep the simple path working.
- `data/` is gitignored (10M-row data is ~0.8GB); regenerate with the script, fixed seeds.
- Update README.md "当前进展 / 下一步计划" when a milestone lands.
