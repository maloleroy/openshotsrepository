# Contributing to the Open Shots Repository

Thanks for your interest! There are two ways to contribute: **code** and **data**. This guide covers both. The project has two repositories:

- [openshotsrepository](https://github.com/maloleroy/openshotsrepository): the Python client (this one)
- [openshotsrepository-server](https://github.com/maloleroy/openshotsrepository-server): the Rust server, with its own [setup and test commands](https://github.com/maloleroy/openshotsrepository-server/blob/main/CONTRIBUTING.md)

For anything larger than a small fix, please open an issue first so we can agree on the approach.

## Contributing code

### Getting started

1. Install Python 3.13 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone the repository and install its dependencies:
   ```bash
   git clone https://github.com/maloleroy/openshotsrepository.git
   cd openshotsrepository
   uv sync --locked --all-extras
   ```
3. Install the Git hooks (Pyright before commits, pytest before pushes):
   ```bash
   uv run pre-commit install --hook-type pre-commit --hook-type pre-push
   ```

### Before you open a pull request

```bash
uv run pytest
uv run pyright
uv run ruff check src tests snippets
uv run ruff format src tests snippets
```

- Add or update tests with every behaviour change. A bug fix should come with a test that fails without it.
- Update `API.md` when you change the public API.
- Follow the code style in [AGENTS.md](AGENTS.md). It applies to people as well as coding agents.
- Never commit credentials, API tokens or unpublished data.

Changes that affect how the client talks to the server also need the integration tests, against a server running locally:

```bash
OSR_INTEGRATION_TESTS=1 OSR_SERVER_URL=http://localhost:8000 \
  OSR_API_KEY=... OSR_OTHER_API_KEY=... OSR_MODERATOR_API_KEY=... \
  uv run pytest tests/test_integration.py
```

They need the keys of three accounts, which the [top of the file](tests/test_integration.py) explains how to create. Never run them against a shared server: they publish test records, and published records cannot be deleted.

### Commits and pull requests

- Use Conventional Commit prefixes (`feat:`, `fix:`, `docs:`, `chore:`, `test:`) and keep each commit focused. The titles alone should tell the story of your change.
- Work on a branch named `<issue number>-<title>`. One issue, one branch, one pull request, merged without squashing or rebasing.
- Explain what changed and why, and link the issue. State any check you did not run or that failed.

### Changes that affect results

Code can run without errors and still return wrong numbers. For changes to circuit fingerprints, bit ordering, sampling, caching or result conversion:

- Justify the expected result independently of the code you changed: an analytic result, a small exact calculation or a trusted reference implementation.
- Give enough detail to reproduce numerical evidence: seeds, shots, software versions and compilation settings. Account for sampling noise in statistical checks.
- Say whether existing records or fingerprints keep their meaning.

### Using AI tools

AI tools are welcome, and the bar stays the same: a person must understand the change, check it and answer for it. Add a short `AI use:` note to your pull request naming the tools and models and what they did, or `AI use: none`. Never submit fabricated measurements, test output or references.

## Contributing data

There is no public server accepting submissions yet. If you have results to share, open an issue describing them, without attaching the data.

On a server where you have an account, what you upload [becomes public](API.md#making-your-data-public) once a moderator has checked what follows. You can use it before without asking anyone. Use `private=True` for what should stay yours.

### What we are looking for

- Counts measured on quantum hardware, with the exact circuit that was run.
- Simulated, mitigated or otherwise processed results, as long as they are labelled as such. They must never be presented as raw hardware counts.

We do not accept results from undocumented or made-up devices.

### What to provide

| Information | Needed? |
| --- | --- |
| Counts, and the bit ordering they use (up to 256 measured bits) | Required |
| Type of result: hardware, simulation, mitigated, probabilities... | Required |
| Provider and backend name | Required for hardware results |
| Exact circuit submitted, after compilation, with all parameters bound | Required for hardware results |
| Execution date | Strongly recommended |
| Sampler options, such as dynamical decoupling and twirling | Strongly recommended |
| Qubit layout, calibration data, job ID | Recommended |
| Problem definition and known solutions | If applicable |
| Related paper or dataset | If applicable |

If you don't know something, say so. A missing value is fine; a guessed one is not.

### Before you submit

- **Check that you have the right to publish the data.** Your employer, your co-authors, your hardware provider's terms or a pending patent may restrict it.
- **Remove anything private.** Metadata is public too, including file names, paths and job tags. So are the circuits, jobs and source files of your results.
- **Treat publication as permanent.** Published records cannot be edited or deleted. Corrections are added as new versions, and the old ones stay visible. If something should not have been published, a moderator can withdraw it, but others may already have copied it.

## Licensing

- **Code:** contributions are made under the [Apache License 2.0](LICENSE), as described in its section 5.
- **Data:** submissions are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You accept it when you upload something without `private=True`, or ask for its publication. The data credit your public name.

## Questions and security

Open an issue for questions and ideas. If you find a security problem, don't post the details publicly: open an issue that only asks for a private contact.

## Credits

Adapted, with changes, from the [contributing guide](https://github.com/unitaryfoundation/metriq-gym/blob/main/CONTRIBUTING.md) and [AI policy](https://github.com/unitaryfoundation/metriq-gym/blob/main/AI_POLICY.md) of metriq-gym (Apache-2.0) and the [upload policy](https://github.com/unitaryfoundation/metriq-data#dataset-scope-and-upload-policy) of metriq-data (CC BY 4.0), by the Unitary Foundation and contributors.
