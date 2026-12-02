"""The OpenAI adapter: GPT models drive the rover through the Responses API (official ``openai`` SDK).

Per step: one stand-alone request with ``store=False`` (nothing kept on OpenAI's side), the system prompt as
``instructions``, the step text then the pictures as ``input_image`` data URLs, and the four tools as strict
function tools. OpenAI accepts a forced choice, so ``tool_choice="required"`` and ``parallel_tool_calls=False``
make every reply exactly one call. The model ID, key and ``reasoning.effort`` come from the ModelSpec.
"""
from __future__ import annotations

import base64

from .base import Decision, Harness, HarnessError, parse_arguments

MAX_OUTPUT_TOKENS = 8000
IMAGE_DETAIL = 'high'  # the rover's view is small and low; kerbs and people need the detail
TIMEOUT_S = 90.0


class OpenAIHarness(Harness):
    provider = 'openai'
    provider_label = 'OpenAI'
    prompt_notes = 'Call exactly one function per reply; the `note` is what the operator reads.'

    def make_client(self, api_key):
        import openai
        return openai.OpenAI(api_key=api_key, timeout=TIMEOUT_S, max_retries=2)

    @staticmethod
    def tools(specs):
        return [{'type': 'function', 'name': spec['name'], 'description': spec['description'],
                 'parameters': spec['parameters'], 'strict': True} for spec in specs]

    @staticmethod
    def content(text, pictures):
        parts = [{'type': 'input_text', 'text': text}]
        for picture in pictures:
            parts.append({'type': 'input_text', 'text': f'{picture.label}:'})
            parts.append({'type': 'input_image', 'detail': IMAGE_DETAIL,
                          'image_url': 'data:image/jpeg;base64,' + base64.b64encode(picture.jpeg).decode()})
        return parts

    def check(self):
        import openai
        try:
            self.client.models.retrieve(self.model)
        except openai.AuthenticationError as exc:
            raise HarnessError(f'OpenAI rejected {self.env_key}: {exc.message}'[:300]) from exc
        except openai.NotFoundError as exc:
            raise HarnessError(f'OpenAI has no model {self.model} for this key') from exc
        except openai.APIError as exc:
            raise HarnessError(f'OpenAI API error: {type(exc).__name__}: {exc}'[:300]) from exc

    def decide(self, system, text, pictures, tools):
        import openai
        try:
            response = self.client.responses.create(
                model=self.model, instructions=system, input=[{'role': 'user', 'content': self.content(text, pictures)}],
                tools=self.tools(tools), tool_choice='required', parallel_tool_calls=False,
                reasoning={'effort': self.spec.effort}, max_output_tokens=MAX_OUTPUT_TOKENS, store=False)
        except openai.AuthenticationError as exc:
            raise HarnessError(f'OpenAI rejected {self.env_key}: {exc.message}'[:300]) from exc
        except openai.RateLimitError as exc:
            # On a 429 (rate limit or no credits), report it and stop; never top up credits from here.
            raise HarnessError('OpenAI rate limit or quota exhausted (429): stopped. Do not top up credits; '
                               'tell the team.') from exc
        except openai.BadRequestError as exc:
            raise HarnessError(f'OpenAI rejected the request: {exc.message}'[:300]) from exc
        except openai.APIError as exc:
            raise HarnessError(f'OpenAI API error: {type(exc).__name__}: {exc}'[:300]) from exc
        usage = {}
        if response.usage is not None:
            usage = {'input_tokens': response.usage.input_tokens or 0, 'output_tokens': response.usage.output_tokens or 0}
        calls = [item for item in response.output if item.type == 'function_call']
        refusals = [part.refusal for item in response.output if item.type == 'message'
                    for part in (item.content or []) if getattr(part, 'type', '') == 'refusal']
        if refusals and not calls:
            raise HarnessError(f'GPT declined this step: {refusals[0][:200]}')
        text_out = (response.output_text or '').strip()
        if not calls:
            reason = getattr(response.incomplete_details, 'reason', None) if response.incomplete_details else None
            return Decision(None, {}, text_out or (f'Incomplete reply: {reason}' if reason else ''), usage, response.model)
        first = calls[0]
        arguments = parse_arguments(first.arguments)
        return Decision(first.name, arguments if isinstance(arguments, dict) else {'_invalid': first.arguments},
                        text_out, usage, response.model, len(calls) - 1)
