# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run a single image request through the standalone HTTP client."""

import argparse
import json

import numpy as np
from PIL import Image

from .client import ActionEnvironmentClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--domain-name", default="libero")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    client = ActionEnvironmentClient(args.server_url, args.domain_name, args.prompt, args.image_size, args.timeout)
    with Image.open(args.image) as image:
        observation = np.asarray(image.convert("RGB"))
    if args.stream:

        def on_ready(indices, actions):
            print(json.dumps({"type": "partial", "action_indices": indices, "actions": actions}), flush=True)

        result = client.predict_stream(observation, on_ready)
    else:
        result = client.predict(observation)
    print(json.dumps({"type": "final", **result}), flush=True)


if __name__ == "__main__":
    main()
