# Release workflow

The package version is `0.1.0`. Keep `pyproject.toml` and `atomicrag_agent.__version__` aligned.

The `tests.yml` workflow tests Python 3.10, 3.12 and 3.13 without optional dependencies, then tests the AtomicRAG integration on Python 3.12. The manual `release.yml` workflow tests the package, builds wheel/sdist, checks metadata, and runs the offline example from fresh wheel and source-archive installations before publishing those exact artifacts.

Configure a PyPI pending/trusted publisher with:

- project: `atomicrag-agent`
- GitHub owner: `Rahuljangs`
- repository: `atomicrag-agent`
- workflow filename: `release.yml`
- environment: `pypi`

Create the matching GitHub environment and dispatch `release.yml` from `main` with the expected version. The publish job alone receives `id-token: write`; it uses Trusted Publishing, not a stored upload token. This workflow does not create tags or GitHub releases.

See [PyPI's Trusted Publishing setup](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) and [the Python Packaging workflow guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/). Registering the publisher and actually publishing are separate steps from creating this source repository.

