# Contributing

Bug reports, questions and pull requests are welcome. For a larger change, please open an issue
first so we can agree on the behavior.

## Setup

```bash
git clone https://github.com/Spartan2516/Temvian
cd Temvian
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Checks

CI runs these on every pull request:

```bash
ruff check
ruff format --check
mypy
pytest
```

`pytest -m "not slow"` skips the tests that train models. To search harder for counterexamples, set
`HYPOTHESIS_PROFILE=thorough`.

## Changing the engine

1. Describe the rule in [docs/semantics.md](docs/semantics.md).
2. Implement it in [tests/reference.py](tests/reference.py) with plain Python. Do not import
   Temvian there. The reference is only useful while it stays independent.
3. Change the engine and make sure the property tests agree.
4. Add a small example with a hand-checked answer to `tests/test_engine.py`.

A new kind of finding should cite the source rows that prove it. If it cannot, report it as
suspicious or unverifiable.

## Reporting a wrong result

The most useful report has a few rows of made-up data, the configuration, the result you got and
the result you expected. Please do not post private data.
