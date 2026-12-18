#!/usr/bin/env python3
"""Generate the openAPI compliant API spec as a .yaml file."""

from datetime import datetime
from sys import argv

import yaml

from api import app

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"API_spec_{timestamp}.yaml" if len(argv) < 2 else argv[1]
    # https://fastapi.tiangolo.com/how-to/extending-openapi/#the-normal-process
    spec = app.openapi()
    with open(output_file, "w") as f:
        yaml.dump(spec, f)
    print(output_file)
