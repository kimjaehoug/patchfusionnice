import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nomask_common as NC
import train as T

NC.install()
if os.environ.get("PF_HALLYM_RATES"):
    NC.load_rate_profile(os.environ["PF_HALLYM_RATES"])
T.main()
