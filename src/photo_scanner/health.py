"""Asks the running app whether all its parts are alive, for the health check of Docker."""

import http.client
import os
import sys

PORT = 8330
EVERYWHERE = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}


def main() -> None:
    host = os.environ.get("HOST", "")
    connection = http.client.HTTPConnection(EVERYWHERE.get(host, host), PORT, timeout=8)
    try:
        connection.request("GET", "/api/health", headers={"Host": "localhost"})
        answer = connection.getresponse()
        sys.exit(None if answer.status == 200 else answer.read().decode())
    except OSError as error:
        sys.exit(f"The app does not answer: {error}")


if __name__ == "__main__":
    main()
