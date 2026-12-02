# Contributing to SnowIn

Install Python 3.12 or newer, then set up the package and development tools:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[nisar,geometry,dask]" --group dev
pytest -q
ruff check .
ruff format --check .
```

Add tests and docstring updates with public behavior. Keep notebooks as examples,
not as the home of core logic. Scientific changes should follow the
[testing policy](maintainer/testing.md) and preserve the documented
[scientific conventions](docs/scientific_conventions.md).

A pull request should address one focused change, describe the behavior, and
report relevant validation. Do not commit generated caches, plots, local data,
or credentials.

## Contribution licensing

Unless explicitly stated otherwise, contributions intentionally submitted for
inclusion in SnowIn are licensed under Apache-2.0 (see section 5 of the
[license](LICENSE)). Contributors must have the rights and any necessary
institutional authorization to submit their contributions. Do not submit
third-party code or data unless its terms permit inclusion; identify its
source, license, and required attribution in the pull request. If ownership
or release authorization is uncertain, resolve it before submission.
