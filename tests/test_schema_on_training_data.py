import csv
import json
from pathlib import Path

import pytest

from barista import Order

DATA_DIR = Path(__file__).parent.parent / "input"


def load_expected_json(filename):
    rows = []
    with open(DATA_DIR / filename) as f:
        for row in csv.DictReader(f):
            rows.append(pytest.param(row["expected_json"], id=f'{filename}:id={row["id"]}'))
    return rows


@pytest.mark.parametrize("expected_json", load_expected_json("train.csv"))
def test_train_csv_schema(expected_json):
    Order(**json.loads(expected_json))


@pytest.mark.parametrize("expected_json", load_expected_json("train_simplified.csv"))
def test_train_simplified_csv_schema(expected_json):
    Order(**json.loads(expected_json))
