"""Deprecated dataset generator retained to preserve the original filename.

This application never creates fake historical transactions or labels.
Import existing research CSVs using the browser's upload/local CSV controls.
"""


def generate(*args, **kwargs):
    raise RuntimeError(
        "Automatic dataset generation is disabled. Upload or import an existing CSV."
    )


if __name__ == "__main__":
    generate()
