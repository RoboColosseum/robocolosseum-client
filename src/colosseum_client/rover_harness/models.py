"""The models the operator page offers as AI drivers, and the provider adapters that talk to them.

To add a model:
- its provider already has an adapter (anthropic, openai, google): add one ModelSpec to MODELS;
- a new provider: write a Harness subclass (``make_client`` and ``decide``, see anthropic_harness.py) and add it to
  ADAPTERS, then add its ModelSpecs.

Each model keeps its own model ID, API key variable, effort and prompt notes; the stop-and-look loop, the tools
and the limits are shared (base.py). For now the list is hard-coded here.
"""
from __future__ import annotations

from .anthropic_harness import AnthropicHarness
from .base import ModelSpec
from .gemini_harness import GeminiHarness
from .openai_harness import OpenAIHarness

ADAPTERS = {adapter.provider: adapter for adapter in (AnthropicHarness, OpenAIHarness, GeminiHarness)}

MODELS = (
    # First round: Neon, Fable, Astra.
    ModelSpec(id='gemini-4-neon', label='Gemini 4 Neon', provider='google', model='gemini-4-neon',
              env_key='GEMINI_API_KEY'),
    ModelSpec(id='claude-fable-5-2', label='Claude Fable 5.2', provider='anthropic', model='claude-fable-5-2',
              env_key='ANTHROPIC_API_KEY'),
    ModelSpec(id='gpt-6.2-astra', label='GPT-6.2 Astra', provider='openai', model='gpt-6.2-astra',
              env_key='OPENAI_API_KEY'),
    # Second round: Hydrogen, Opus, Sol.
    ModelSpec(id='gemini-4-hydrogen', label='Gemini 4 Hydrogen', provider='google', model='gemini-4-hydrogen',
              env_key='GEMINI_API_KEY'),
    ModelSpec(id='claude-opus-5-5', label='Claude Opus 5.5', provider='anthropic', model='claude-opus-5-5',
              env_key='ANTHROPIC_API_KEY'),
    # Not yet confirmed with OpenAI (the key had expired): the page's key check shows it if the ID is wrong.
    ModelSpec(id='gpt-6-sol', label='GPT-6 Sol', provider='openai', model='gpt-6-sol', env_key='OPENAI_API_KEY'),
)


def check(models):
    """Every model names a known adapter and a unique id; returns the models as a tuple."""
    models = tuple(models)
    ids = [spec.id for spec in models]
    if len(set(ids)) != len(ids):
        raise ValueError('AI driver ids must be unique')
    unknown = sorted({spec.provider for spec in models} - set(ADAPTERS))
    if unknown:
        raise ValueError(f'No adapter for provider(s) {", ".join(unknown)}; known: {", ".join(ADAPTERS)}')
    return models


def find(model_id, models=MODELS):
    spec = next((spec for spec in models if spec.id == model_id), None)
    if spec is None:
        raise ValueError(f'Unknown AI driver {model_id!r}; offered: {", ".join(s.id for s in models)}')
    return spec


def make_harness(spec, client=None):
    return ADAPTERS[spec.provider](spec, client=client)


check(MODELS)
