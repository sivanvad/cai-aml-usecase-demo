"""Start the EDD review app. Use this file as the script for a Cloudera AI Application.

Cloudera AI Applications must listen on 127.0.0.1 at the port in CDSW_APP_PORT.
"""

import os
import subprocess
import sys

APP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_app.py")

subprocess.run(
    [
        sys.executable, "-m", "streamlit", "run", APP_PATH,
        "--server.port", os.environ.get("CDSW_APP_PORT", "8100"),
        "--server.address", "127.0.0.1",
        "--server.headless", "true",
    ],
    check=True,
)
