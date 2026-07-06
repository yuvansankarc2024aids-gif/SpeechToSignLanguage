# Contributing

Thank you for considering a contribution to Sign-Speech Translator.

## Getting Started

1. Fork the repository and clone your fork.
2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   pip install -e .
   pip install pytest flake8
   ```

3. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Guidelines

- Follow [PEP 8](https://peps.python.org/pep-0008/) style conventions;
  `flake8` is run in CI with a max line length of 100.
- Write docstrings (Google style) for all public functions, classes, and
  modules.
- Add or update unit tests in `tests/` for any behavioral change. Run the
  full suite before opening a PR:

  ```bash
  pytest tests/ -v
  ```

- Keep pipeline stages (capture, inference, output) decoupled — avoid adding
  cross-module dependencies that make components harder to test in
  isolation.
- Avoid committing large binary artifacts (trained models, datasets, sign
  video/image assets) directly to the repository; use `.gitignore` entries
  and document how to obtain/generate them instead.

## Submitting a Pull Request

1. Ensure tests and linting pass locally.
2. Update relevant documentation (`README.md`, `docs/`) if behavior or
   configuration options change.
3. Write a clear PR description covering what changed and why.
4. Link any related issues.

## Reporting Issues

Please include:

- Steps to reproduce
- Expected vs. actual behavior
- Python version, OS, and relevant package versions
- Log output from `logs/app.log` if applicable
