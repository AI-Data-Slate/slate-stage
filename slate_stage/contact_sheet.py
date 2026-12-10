"""Shim so `python -m slate_stage.contact_sheet` works."""

from slate_stage.qa.contact_sheet import *  # noqa: F401,F403
from slate_stage.qa.contact_sheet import main

if __name__ == "__main__":
    raise SystemExit(main())
