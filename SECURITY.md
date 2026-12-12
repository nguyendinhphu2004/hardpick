# Security

## Reporting a problem

Please report security problems privately through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**. Do not open a public issue for them. You should get an answer within a week.

## How HardPick protects your computer

HardPick is a local app. Its server is meant to be reached only from the browser on the same computer.

- **Local address only.** The server listens on `127.0.0.1` and refuses to start on any other address.
- **No other websites.** The server answers only requests whose `Host` is `127.0.0.1`, `localhost` or `[::1]`, which blocks
  DNS rebinding. Requests that change something are refused when they come from another website (`Origin` or
  `Sec-Fetch-Site`), and the server sends no CORS headers.
- **Verified downloads.**
  - Runtimes are installed from lockfiles pinned with hashes (`uv pip sync --require-hashes`).
  - Model weights are checked against a SHA-256 in `configs/models/catalog.json` before they are loaded.
  - Set `HARDPICK_OFFLINE=1` to forbid all downloads.
- **Your data stays local.** Images, labels and results stay in the project folders on your computer. HardPick sends no
  telemetry.

## What not to do

- **Never expose the server to a network.** Do not put it behind a public tunnel or a reverse proxy. It has no login, and anyone
  who can reach it can read your images and start jobs.
- **Only load weights you trust.** Model checkpoints are Python pickles. Only use weights from the catalog, or ones you trained
  yourself.
