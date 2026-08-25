# CodePolyglot

An AI-powered code translator built with Gradio. Translates code between 17
languages, optionally runs the result locally, and supports five LLM
providers.

## Features

- Multi-language code conversion: Python, JavaScript, TypeScript, Java, C,
  C++, C#, Go, Rust, Ruby, PHP, Swift, Kotlin, Scala, R, Perl, Bash.
- Provider-agnostic translation: OpenAI (GPT), Anthropic (Claude), DeepSeek,
  Groq, Gemini — switch providers/models from the UI.
- Local code execution for the source and translated snippet (best-effort;
  depends on which runtimes are installed on the host machine).
- File upload (auto-detects language from extension) and download of the
  translated file.
- Syntax-highlighted editors via Gradio's `Code` component.
- Logging to `translator.log` (provider, models, char counts, timing,
  errors), viewable from a Logs panel in the UI.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

The app opens at `http://127.0.0.1:7860`.

## API keys

Paste a key directly into the "API key" field in the UI, or set one of
these environment variables before launching so the field can stay empty:

| Provider  | Env var             |
|-----------|----------------------|
| OpenAI    | `OPENAI_API_KEY`     |
| Anthropic | `ANTHROPIC_API_KEY`  |
| DeepSeek  | `DEEPSEEK_API_KEY`   |
| Groq      | `GROQ_API_KEY`       |
| Gemini    | `GEMINI_API_KEY`     |

Keys are only used for the API call and are never written to the log.

## Notes on execution

Running code locally shells out to whatever interpreter/compiler is on the
host `PATH` (`python3`, `node`, `gcc`/`g++`, `javac`/`java`, `ruby`, `php`,
`perl`, `go`, `Rscript`, `bash`). If a runtime isn't installed, the app
reports that plainly rather than failing silently. Each run is capped at a
15-second timeout. Because this executes arbitrary generated code, only run
it in a sandboxed/disposable environment — never on a machine with access to
sensitive data or credentials.

## Extending

- Add a language: extend `LANGUAGES`, `CODE_WIDGET_LANG`, `EXT_TO_LANG`, and
  (optionally) `EXECUTORS` in `app.py`.
- Add a provider: add a `_call_<provider>` function, register it in
  `DEFAULT_MODELS`, `ENV_VAR_FOR`, and the dispatch in `call_llm`.
