"""Rerun the full study from data/ and check it reproduces every committed table in results/."""
from pathlib import Path

import pandas as pd
import pytest

from fed_signals import pipeline
from fed_signals.config import DATA_DIR, RESULTS_DIR


@pytest.fixture(scope='module')
def rerun():
    return pipeline.run(DATA_DIR, verbose=False)


def test_every_committed_table_is_produced(rerun):
    committed = {p.stem for p in Path(RESULTS_DIR).glob('*.csv')}
    assert committed == set(rerun)


@pytest.mark.parametrize('name', sorted(p.stem for p in Path(RESULTS_DIR).glob('*.csv')))
def test_table_matches_committed_results(rerun, name):
    committed = pd.read_csv(Path(RESULTS_DIR) / f'{name}.csv')
    fresh = rerun[name].reset_index(drop=True)
    fresh = pd.read_csv(pd.io.common.StringIO(fresh.to_csv(index=False)))   # same dtypes as the saved file
    pd.testing.assert_frame_equal(fresh, committed, rtol=1e-6, atol=1e-9)
