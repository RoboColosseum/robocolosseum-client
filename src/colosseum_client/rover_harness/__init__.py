"""AI drivers: LLMs that drive the Earth Rover from the operator page, one short move at a time (local test drives).

- ``base``: the shared stop-and-look loop (when to send a picture, the tools, how a call moves the rover),
  ``ModelSpec`` and the ``Harness`` adapter interface.
- ``anthropic_harness`` / ``openai_harness`` / ``gemini_harness``: one adapter per provider API.
- ``models``: the models offered (``MODELS``), each with its own model ID, key variable, effort and notes.

These runs are not evaluations: nothing is sent to the Router.
"""
from .anthropic_harness import AnthropicHarness
from .base import LIMITS, Decision, Harness, HarnessError, HarnessRun, ModelSpec, tool_specs, validate
from .gemini_harness import GeminiHarness
from .models import ADAPTERS, MODELS, find, make_harness
from .openai_harness import OpenAIHarness

__all__ = ['ADAPTERS', 'LIMITS', 'MODELS', 'AnthropicHarness', 'Decision', 'GeminiHarness', 'Harness', 'HarnessError',
           'HarnessRun', 'ModelSpec', 'OpenAIHarness', 'find', 'make_harness', 'tool_specs', 'validate']
