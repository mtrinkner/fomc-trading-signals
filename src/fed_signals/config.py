"""Fixed research choices and default paths. Every path is relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
RESULTS_DIR = ROOT / 'results'
FIGURES_DIR = ROOT / 'figures'

# sample and outcome
SAMPLE_START = '1994-02-04'      # first scheduled FOMC announcement in the sample
HORIZON = 5                      # trading days over which a signal is scored
MIN_HISTORY = 252                # trading days of history before a baseline is used
POST_START = '2016-01-01'        # start of the post period in the pre/post comparison
FED_WINDOWS = [1, 3, 5, 10]      # trading days before an announcement; 5 is the main window
DUPLICATE_FOMC_DATE = '2003-09-15'   # listed twice in the calendar; the meeting ended on 9/16

# out of sample test for the models
TEST_START = '2015-01-01'

# inference
N_BOOTSTRAP = 50_000
SEED = 0
