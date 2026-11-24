"""UTC quarter-hour timestamps at the data and service boundary."""
from __future__ import annotations

import pandas as pd

from src.data.contracts import ContractError

STEP = pd.Timedelta(minutes=15)


def timestamp(value, *, explicit=False, grid=True):
    moment = pd.Timestamp(value)
    if pd.isna(moment):
        raise ContractError("timestamp must not be missing")
    if explicit and moment.tzinfo is None:
        raise ContractError("API timestamps require Z or an explicit UTC offset")
    if moment.tzinfo is not None:
        moment = moment.tz_convert("UTC").tz_localize(None)
    if grid and moment.value % STEP.value:
        raise ContractError("timestamp must be on the 15-minute UTC grid")
    return moment


def iso(value):
    return timestamp(value, grid=False).isoformat() + "Z"
