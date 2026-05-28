"""Allow running as `python -m src.ui` or `python -m src.api`."""

import sys

if len(sys.argv) > 1 and sys.argv[1] == "api":
    from src.api import run
    run()
else:
    from src.ui import main
    main()
