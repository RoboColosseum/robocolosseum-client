"""The Anthropic adapter: Claude models drive the rover through the Messages API (official ``anthropic`` SDK).

Per step: one stand-alone request (no earlier turns, so Claude's thinking blocks are never replayed into an
edited history), pictures first as base64 JPEG image blocks and the step text after them, the four tools with
``strict: true``. Opus 5.5 rejects a forced ``tool_choice``, so the choice stays ``auto`` and the harness
re-asks when a reply has no tool call. Thinking is always on for this model; ``effort: low`` keeps a step to a
few seconds. Server-side fallbacks (``fallbacks: "default"``) let another Claude model answer a step that
Claude declines; a reply still declined stops the run. The model ID, key and effort come from the ModelSpec.
"""
from __future__ import annotations

import base64

from .base import Decision, Harness, HarnessError

MAX_TOKENS = 8000
FALLBACK_BETA = 'server-side-fallback-2026-07-01'
TIMEOUT_S = 90.0


class AnthropicHarness(Harness):
    provider = 'anthropic'
    provider_label = 'Anthropic'
    prompt_notes = ('Keep any text outside the tool call to a sentence or none: the `note` is what the operator '
                    'reads.')

    def make_client(self, api_key):
        import anthropic
        return anthropic.Anthropic(api_key=api_key, timeout=TIMEOUT_S, max_retries=2)

    @staticmethod
    def tools(specs):
        return [{'name': spec['name'], 'description': spec['description'], 'input_schema': spec['parameters'],
                 'strict': True} for spec in specs]

    @staticmethod
    def content(text, pictures):
        blocks = []
        for picture in pictures:
            blocks.append({'type': 'text', 'text': f'{picture.label}:'})
            blocks.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                                       'data': base64.standard_b64encode(picture.jpeg).decode()}})
        blocks.append({'type': 'text', 'text': text})
        return blocks

    def check(self):
        import anthropic
        try:
            self.client.models.retrieve(self.model)
        except anthropic.AuthenticationError as exc:
            raise HarnessError(f'Anthropic rejected {self.env_key}: {exc.message}'[:300]) from exc
        except anthropic.NotFoundError as exc:
            raise HarnessError(f'Anthropic has no model {self.model} for this key') from exc
        except anthropic.APIError as exc:
            raise HarnessError(f'Anthropic API error: {type(exc).__name__}: {exc}'[:300]) from exc

    def decide(self, system, text, pictures, tools):
        import anthropic
        try:
            response = self.client.beta.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=system, tools=self.tools(tools),
                messages=[{'role': 'user', 'content': self.content(text, pictures)}],
                output_config={'effort': self.spec.effort}, betas=[FALLBACK_BETA], fallbacks='default')
        except anthropic.AuthenticationError as exc:
            raise HarnessError(f'Anthropic rejected {self.env_key}: {exc.message}'[:300]) from exc
        except anthropic.PermissionDeniedError as exc:
            raise HarnessError(f'Anthropic denied the request: {exc.message}'[:300]) from exc
        except anthropic.BadRequestError as exc:
            raise HarnessError(f'Anthropic rejected the request: {exc.message}'[:300]) from exc
        except anthropic.RateLimitError as exc:
            raise HarnessError('Anthropic rate limit or credits exhausted: stopped (no retry loop).') from exc
        except anthropic.APIError as exc:
            raise HarnessError(f'Anthropic API error: {type(exc).__name__}: {exc}'[:300]) from exc
        usage = {}
        if response.usage is not None:
            usage = {'input_tokens': response.usage.input_tokens or 0, 'output_tokens': response.usage.output_tokens or 0}
        if response.stop_reason == 'refusal':
            details = getattr(response, 'stop_details', None)
            category = getattr(details, 'category', None) if details is not None else None
            raise HarnessError(f'Claude declined this step{f" ({category})" if category else ""}; the run stopped.')
        calls = [block for block in response.content if block.type == 'tool_use']
        text_out = ' '.join(block.text for block in response.content if block.type == 'text').strip()
        if response.stop_reason == 'max_tokens' and not calls:
            return Decision(None, {}, 'The reply hit max_tokens before a tool call.', usage, response.model)
        if not calls:
            return Decision(None, {}, text_out, usage, response.model)
        first = calls[0]
        return Decision(first.name, dict(first.input or {}), text_out, usage, response.model, len(calls) - 1)
