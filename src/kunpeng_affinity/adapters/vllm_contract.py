# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared constants and validators for the vLLM affinity transaction contract."""

from kunpeng_affinity.core.errors import AffinityDiscoveryError

TRANSACTION_MARKER = "_kunpeng_affinity_transaction"
CONTRACT_VERSION = "1"
CAPABILITY_PROFILE = "vllm.configure_subprocess.v1"


def invalid_transaction(
    message: str,
    *,
    code: str = "INHERITED_RESULT_INVALID",
) -> AffinityDiscoveryError:
    return AffinityDiscoveryError(message, code=code)


def require_transaction(condition: bool, message: str) -> None:
    if not condition:
        raise invalid_transaction(message)
