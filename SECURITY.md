# Security

## Report a vulnerability in private

Use GitHub's private vulnerability reporting: open the **Security** tab of this repository and
choose **Report a vulnerability**. The report goes to the maintainer only and stays private until a
fix is released. Please do not open a public issue for a vulnerability.

Say what you found, how to reproduce it, and which release you used. A small script helps most.

## Which versions get a fix

The latest release only. A fix ships as a new release commit on `main`; nothing is backported.

## What to know before you report

These are documented behaviours, not vulnerabilities. A way around one of them is worth a report.

- **A model-written candidate runs inside your process.** Its source is limited to a short list of
  Python features, but that is not a sandbox. The
  [known limits](https://github.com/pyultrasync/ai-crystallization/blob/main/docs/safety.md#known-limits)
  say to read the stored source before you restart your application. A candidate that gets past the
  listed limits is a vulnerability.
- **The store is plain text.** Inputs and answers are kept in `state.db` on your machine, redacted
  only if you supply a redaction function. An original value that reaches a stored row, a log line
  or a builder prompt in spite of a redaction function is a vulnerability.
- **Keys.** If you pass `base_url` in code, the key from the environment is not sent to that
  endpoint; you pass the key in code too. A key that reaches an endpoint it was not meant for is a
  vulnerability.

This is a young project with one maintainer. There is no bounty and no promised response time.
