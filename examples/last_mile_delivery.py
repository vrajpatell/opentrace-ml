"""Plan, track and audit one fictional delivery, offline.

    python examples/last_mile_delivery.py
    python examples/last_mile_delivery.py --scenario u_turn_blocked --json

The same demo is available after installation as ``opentrace-ml lastmile-demo``.
"""

import sys

from opentrace_ml.cli import main

if __name__ == "__main__":
    main(["lastmile-demo", *sys.argv[1:]])
