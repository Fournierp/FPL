# Scrapers (deprecated)

These scripts are no longer maintained. They are kept for reference, to show how the files in `data/` were collected.

- They are not guaranteed to run on the current Python version or packages, and some of the sites they read have changed or closed.
- Their GitHub workflows no longer run on a schedule. They can still be started by hand.
- `schedule.py` writes workflows that install from `requirements.txt`, which no longer exists. Do not run it: it would also bring the schedules back.
- The packages only these scripts need are in the `scraping` group: `uv sync --group scraping`.
