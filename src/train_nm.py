"""train.py with m and avail channels zeroed (src/nomask_common.py). Same CLI as train.py; env PF_HALLYM_RATES=<json> supplies the
Hallym per-hospital observation-rate profile when the data dir has no Hallym tensor."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nomask_common as NC
import train as T

NC.install()
if os.environ.get("PF_HALLYM_RATES"):
    NC.load_rate_profile(os.environ["PF_HALLYM_RATES"])
T.main()
