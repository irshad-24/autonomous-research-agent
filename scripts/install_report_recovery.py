"""Apply a small source-checked change to the user's existing LLMService."""
from pathlib import Path
import ast


def transform(source):
    if 'def generate_structured(' in source:
        if 'safe_provider_error(exc)' not in source or 'response_format=response_format' not in source:
            raise RuntimeError('Unexpected pre-existing structured implementation. No changes written.')
        return source
    changes = [
        ('        system_prompt: str = DEFAULT_SYSTEM_PROMPT,\n    ) -> LLMResponse:',
         '        system_prompt: str = DEFAULT_SYSTEM_PROMPT,\n        *,\n        response_format: dict | None = None,\n    ) -> LLMResponse:'),
        ('            response = self.model.invoke(messages)',
         '            options = {"response_format": response_format} if response_format is not None else {}\n            response = self.model.invoke(messages, **options)'),
        ('            logger.error(\n                "Groq API failure | status=%s",\n                exc.status_code,\n            )',
         '            from app.services.provider_output import safe_provider_error\n            code, category = safe_provider_error(exc)\n            logger.error(\n                "Groq API failure | status=%s | code=%s | category=%s | prompt_chars=%s | system_chars=%s | structured=%s",\n                exc.status_code, code, category, len(prompt), len(system_prompt), response_format is not None,\n            )'),
        ('            raise LLMServiceError(\n                "LLM provider rejected the request."\n            ) from None',
         '            error = LLMServiceError("LLM provider rejected the request.")\n            error.provider_status = exc.status_code\n            error.provider_code = code\n            error.provider_category = category\n            raise error from None'),
        ('        return result\n',
         '        return result\n\n    def generate_structured(self, *, prompt, system_prompt, schema):\n        from app.services.provider_output import response_format_for\n        response_format = response_format_for(schema, self.settings.llm_model)\n        return self.generate(prompt, system_prompt, response_format=response_format)\n'),
    ]
    for old,new in changes:
        if source.count(old) != 1:
            raise RuntimeError('LLMService differs from inspected source; no changes written. Missing/ambiguous anchor: '+old.splitlines()[0])
        source = source.replace(old,new,1)
    ast.parse(source)
    return source


if __name__ == '__main__':
    path=Path('app/services/llm_service.py')
    source=path.read_text(encoding='utf-8-sig')
    updated=transform(source)
    if updated != source:
        backup=Path('.git/llm_service.pre_report_recovery.py') if Path('.git').is_dir() else path.with_suffix('.py.pre_report_recovery.bak')
        if not backup.exists(): backup.write_text(source,encoding='utf-8')
        path.write_text(updated,encoding='utf-8')
    print('LLMService structured-output and safe diagnostics patch installed.')
