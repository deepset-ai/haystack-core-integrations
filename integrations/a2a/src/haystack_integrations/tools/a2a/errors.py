# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from haystack.tools.errors import ToolInvocationError


class A2AError(Exception):
    """Base class for errors raised by the A2A integration."""


class A2AConnectionError(A2AError):
    """Raised when the Agent Card of a remote agent can't be loaded or names no usable interface."""


class A2AInvocationError(ToolInvocationError, A2AError):
    """Raised when a call to a remote A2A agent fails."""
