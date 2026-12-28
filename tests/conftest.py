"""Keep tests independent of any Word-SDR model fitted on this machine."""

import os

os.environ["MONTY_WORD_SDR_MODEL"] = "none"
