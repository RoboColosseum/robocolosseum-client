"""The Google adapter: Gemini models drive the rover through the Gemini API (official ``google-genai`` SDK).

Per step: one stand-alone ``generate_content`` call. The system prompt goes in ``system_instruction``; the
step text, then each picture as JPEG bytes. The four tools are function declarations with a JSON Schema.
``FunctionCallingConfig(mode=ANY)`` makes every reply a function call, and automatic function calling is off:
the harness, not the SDK, runs the call. The model ID, key and ``thinking_level`` come from the ModelSpec.
"""
from __future__ import annotations

from .base import Decision, Harness, HarnessError

MAX_OUTPUT_TOKENS = 8000
TIMEOUT_MS = 90_000
THINKING_LEVELS = {'minimal': 'MINIMAL', 'low': 'LOW', 'medium': 'MEDIUM', 'high': 'HIGH', 'xhigh': 'XHIGH'}
BLOCKED = {'SAFETY', 'BLOCKLIST', 'PROHIBITED_CONTENT', 'SPII', 'IMAGE_SAFETY', 'IMAGE_PROHIBITED_CONTENT',
           'MODEL_ARMOR', 'JAILBREAK', 'RECITATION'}


def _name(value):
    """An SDK enum (or plain string) as its name, e.g. FinishReason.SAFETY → 'SAFETY'."""
    return str(getattr(value, 'value', value) or '')


class GeminiHarness(Harness):
    provider = 'google'
    provider_label = 'Google'
    prompt_notes = 'Call exactly one function per reply; the `note` is what the operator reads.'

    def make_client(self, api_key):
        from google import genai
        from google.genai import types
        # Three attempts in all, like the other adapters' max_retries=2; a 429 that outlasts them stops the run.
        return genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=3)))

    @staticmethod
    def tools(specs):
        from google.genai import types
        return [types.Tool(function_declarations=[
            types.FunctionDeclaration(name=spec['name'], description=spec['description'],
                                      parameters_json_schema=spec['parameters']) for spec in specs])]

    @staticmethod
    def contents(text, pictures):
        from google.genai import types
        parts = [types.Part.from_text(text=text)]
        for picture in pictures:
            parts.append(types.Part.from_text(text=f'{picture.label}:'))
            parts.append(types.Part.from_bytes(data=picture.jpeg, mime_type='image/jpeg'))
        return [types.Content(role='user', parts=parts)]

    def config(self, system, tools):
        from google.genai import types
        return types.GenerateContentConfig(
            system_instruction=system, tools=self.tools(tools), max_output_tokens=MAX_OUTPUT_TOKENS,
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode='ANY')),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVELS.get(self.spec.effort, 'LOW')))

    def check(self):
        from google.genai import errors
        try:
            self.client.models.get(model=self.model)
        except errors.APIError as exc:
            message = str(getattr(exc, 'message', '') or exc)[:200]
            if exc.code == 404:
                raise HarnessError(f'Google has no model {self.model} for this key') from exc
            if exc.code in (400, 401, 403):
                raise HarnessError(f'Google rejected {self.env_key}: {message}') from exc
            raise HarnessError(f'Gemini API error {exc.code}: {message}') from exc

    def decide(self, system, text, pictures, tools):
        from google.genai import errors
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=self.contents(text, pictures), config=self.config(system, tools))
        except errors.APIError as exc:
            message = str(getattr(exc, 'message', '') or exc)[:200]
            if exc.code in (401, 403):
                raise HarnessError(f'Google rejected {self.env_key}: {message}') from exc
            if exc.code == 429:
                raise HarnessError('Gemini rate limit or quota exhausted (429): stopped. Do not top up credits; '
                                   'tell the team.') from exc
            if exc.code == 400:
                raise HarnessError(f'Google rejected the request: {message}') from exc
            raise HarnessError(f'Gemini API error {exc.code}: {message}') from exc
        usage = {}
        meta = response.usage_metadata
        if meta is not None:
            usage = {'input_tokens': meta.prompt_token_count or 0,
                     'output_tokens': (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)}
        served_by = response.model_version or self.model
        feedback = response.prompt_feedback
        blocked = _name(getattr(feedback, 'block_reason', None)) if feedback is not None else ''
        if blocked and blocked != 'BLOCKED_REASON_UNSPECIFIED':
            raise HarnessError(f'Gemini declined this step ({blocked}); the run stopped.')
        candidate = (response.candidates or [None])[0]
        finish = _name(getattr(candidate, 'finish_reason', None))
        calls = list(response.function_calls or [])
        parts = (candidate.content.parts or []) if candidate is not None and candidate.content else []
        text_out = ' '.join(part.text for part in parts if part.text and not part.thought).strip()
        if not calls:
            if finish in BLOCKED:
                raise HarnessError(f'Gemini declined this step ({finish}); the run stopped.')
            return Decision(None, {}, text_out or (f'No function call ({finish})' if finish else ''), usage, served_by)
        first = calls[0]
        return Decision(first.name, dict(first.args or {}), text_out, usage, served_by, len(calls) - 1)
