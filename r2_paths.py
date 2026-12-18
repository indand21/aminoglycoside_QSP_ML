"""Location of the current revision's submission package.

The package (Manuscript_AAPS_Journal/Revision<N>_Submission/) is git-ignored. The
figure scripts write into it, and r2_run_all.py runs its manuscript build from
<package>/_source/build_r<N>.py. To start the next revision, copy the package's
_source/ to a new Revision<N+1>_Submission folder and change REVISION here.

Standard library only: r2_figure2_popk.py imports this from the PyMC environment.
"""

from pathlib import Path

REVISION = 3

REPO = Path(__file__).resolve().parent
SUBMISSION_DIR = REPO / 'Manuscript_AAPS_Journal' / f'Revision{REVISION}_Submission'
FIGURE_DIR = SUBMISSION_DIR / 'Figures'
SUPP_FIGURE_DIR = SUBMISSION_DIR / 'Supplementary' / 'figure_png'
SOURCE_DIR = SUBMISSION_DIR / '_source'
BUILD_SCRIPT = f'build_r{REVISION}.py'
