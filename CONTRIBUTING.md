# Contributing to HardPick

Thanks for your interest. Bug reports, questions and pull requests are welcome.

## Set up a development copy

Follow the quick start in the [README](README.md): `hardpick setup`, then `hardpick setup --ml auto` if you will touch the
model steps. The runtimes are the same ones users get, so a test that passes for you passes for them.

| Task | Command |
|---|---|
| Run the app | `hardpick start` |
| Run the app's tests | `hardpick test` (extra arguments go to pytest, e.g. `hardpick test -k labels -x`) |
| Work on the UI with hot reload | `cd webapp/frontend && npm run dev`, with `hardpick start` running for the API |
| Build the UI | `cd webapp/frontend && npm run build` |
| Check a task by hand | `<runtime python> -m hardsel.worker --list` (set `PYTHONPATH=src`) |

Tests that need the model runtime, a GPU, or the BDD100K data skip themselves when those are missing.

## How the code is organised

- **`src/hardsel/`** is the method. Each pipeline step is a module in `src/hardsel/tasks/` with a `main(argv)` that speaks the
  `@@hp` JSON event lines of `hardsel.protocol`. The app starts every step as `python -m hardsel.worker <task>` in the
  runtime that step needs (`core` without PyTorch, or an `ml-*` runtime).
- **`webapp/backend/`** is the server: projects, the job queue (`jobs.py`), the pipeline (`pipeline.py`), runtimes and the
  hardware probe.
- **`webapp/frontend/`** is the React UI.
- **`research/`** is the BDD100K study. Its documents are a record and are not rewritten; in particular
  `research/docs/preregistration.md` only ever gets amendments appended at the end.

## Changing dependencies

Runtimes are installed only from hashed lockfiles. To change a package:

1. edit `envs/runtime/core.in` or `envs/runtime/ml.in`;
2. run `python scripts/lock_runtimes.py --all` (needs uv and network access);
3. commit the `.in` and the regenerated `envs/lock/runtime-*.txt` together.

Installed runtimes see that their lockfile changed and offer an update in Settings.

## Pull requests

- Keep a pull request to one change, with a test when behaviour changes.
- Run `hardpick test` before you open it.
- Never commit images, labels, model weights, or anything from BDD100K.
- Write code, comments and UI text in English.

By contributing you agree that your contribution is licensed under the Apache License 2.0.
