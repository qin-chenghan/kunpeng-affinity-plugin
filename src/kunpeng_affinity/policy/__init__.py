# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Policies that turn device mappings into commit-ready results."""

from kunpeng_affinity.policy.batch import GenericAffinityProvider

__all__ = ["GenericAffinityProvider"]
