"""Deprecated entry point retained for compatibility with the original repository.

The React application uses externally trained, frozen Hamerly K-Means
assignments and Script 08b historical patterns. Train those artifacts using
the separate research pipeline; never train a supervised RandomForest here.
"""


def train(*args, **kwargs):
    raise RuntimeError(
        "Supervised training was removed. Run 03 → 06 → 07 → 08b "
        "in financial_fraud_codes_fixed, then restart the Flask app."
    )


if __name__ == "__main__":
    train()
