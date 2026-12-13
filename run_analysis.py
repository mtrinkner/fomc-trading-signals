"""Reproduce every table and figure in the study.

    python run_analysis.py                      # data/ -> results/ and figures/
    python run_analysis.py --data data/latest   # rerun on a fresh download (see scripts/download_data.py)
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from fed_signals import figures, pipeline  # noqa: E402
from fed_signals.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=DATA_DIR, help='folder with the three input CSV files')
    parser.add_argument('--results', default=RESULTS_DIR, help='where to write the results tables')
    parser.add_argument('--figures', default=FIGURES_DIR, help='where to write the figures')
    args = parser.parse_args()

    for folder in (args.results, args.figures):
        Path(folder).mkdir(parents=True, exist_ok=True)

    results = pipeline.run(args.data)
    pipeline.save(results, args.results)
    figures.make_all(results, args.figures)
    print(f'wrote {len(results)} tables to {args.results} and 5 figures to {args.figures}')


if __name__ == '__main__':
    main()
