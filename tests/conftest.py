"""Apply isolation before the test modules or ML libraries are imported."""

import os
import socket

for key in tuple(os.environ):
    if key.upper().startswith(("AWS_", "GOOGLE_", "GCLOUD_", "AZURE_", "HF_", "WANDB_")) or (
        key.upper().endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIALS"))
    ):
        os.environ.pop(key)
os.environ.update(
    AWS_EC2_METADATA_DISABLED="true",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    PYTHON_DOTENV_DISABLED="1",
    WANDB_MODE="disabled",
)


def deny_network(*args, **kwargs):
    raise RuntimeError("Tests must run offline")


socket.socket.connect = deny_network
socket.socket.connect_ex = deny_network
socket.socket.sendto = deny_network
socket.getaddrinfo = deny_network
socket.gethostbyname = deny_network
socket.gethostbyname_ex = deny_network
