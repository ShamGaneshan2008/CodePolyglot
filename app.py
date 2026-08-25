#Start of the CODE!!

import gradio as gr
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
from pathlib import Path

# Logging

LOG_PATH = Path(__file__).parent / "translator.log"
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("codepolyglot")


def tail_log(n_lines=200):
    if not LOG_PATH.exists():
        return "(no log entries yet)"
    lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:]) or "(no log entries yet)"


# Languages

LANGUAGES = [
    "Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "Go",
    "Rust", "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "Perl", "Bash",
]

# Maps a Gradio "language" (for the gr.Code widget's syntax highlighter,
# which supports a smaller set) to our full LANGUAGES list.
CODE_WIDGET_LANG = {
    "Python": "python", "JavaScript": "javascript", "TypeScript": "typescript",
    "Java": "java", "C": "c", "C++": "cpp", "C#": "csharp", "Go": "go",
    "Rust": "rust", "Ruby": "python", "PHP": "php", "Swift": "swift",
    "Kotlin": "python", "Scala": "python", "R": "r", "Perl": "python",
    "Bash": "shell",
}

EXT_TO_LANG = {
    ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript", ".java": "Java",
    ".c": "C", ".cpp": "C++", ".cc": "C++", ".cs": "C#", ".go": "Go",
    ".rs": "Rust", ".rb": "Ruby", ".php": "PHP", ".swift": "Swift",
    ".kt": "Kotlin", ".scala": "Scala", ".r": "R", ".pl": "Perl", ".sh": "Bash",
}

# Local execution support (best-effort — depends on runtimes installed
# on the host). Each entry either runs the file directly or compiles
# first. Unsupported / missing-runtime languages fail gracefully.

def _has(binary):
    return shutil.which(binary) is not None


EXECUTORS = {
    "Python": {"ext": ".py", "run": lambda f: [["python3", f]]},
    "JavaScript": {"ext": ".js", "run": lambda f: [["node", f]]},
    "TypeScript": {"ext": ".ts", "run": lambda f: [["npx", "--yes", "ts-node", f]]},
    "Bash": {"ext": ".sh", "run": lambda f: [["bash", f]]},
    "Ruby": {"ext": ".rb", "run": lambda f: [["ruby", f]]},
    "PHP": {"ext": ".php", "run": lambda f: [["php", f]]},
    "Perl": {"ext": ".pl", "run": lambda f: [["perl", f]]},
    "Go": {"ext": ".go", "run": lambda f: [["go", "run", f]]},
    "R": {"ext": ".R", "run": lambda f: [["Rscript", f]]},
    "C": {
        "ext": ".c",
        "run": lambda f: [["gcc", f, "-o", f + ".out"], [f + ".out"]],
    },
    "C++": {
        "ext": ".cpp",
        "run": lambda f: [["g++", f, "-o", f + ".out"], [f + ".out"]],
    },
    "Java": {
        "ext": ".java",
        "run": lambda f: [["javac", f], ["java", "-cp", str(Path(f).parent), Path(f).stem]],
    },
}


def run_code(language, code):
    if not code or not code.strip():
        return "Nothing to run."
    if language not in EXECUTORS:
        return f"Execution isn't supported for {language} in this demo (no local runtime wired up)."

    spec = EXECUTORS[language]
    with tempfile.TemporaryDirectory() as tmp:
        # Java requires the file name to match the public class name.
        if language == "Java":
            match = re.search(r"public\s+class\s+(\w+)", code)
            filename = (match.group(1) if match else "Main") + ".java"
        else:
            filename = "snippet" + spec["ext"]
        file_path = str(Path(tmp) / filename)
        Path(file_path).write_text(code, encoding="utf-8")

        output = []
        try:
            for cmd in spec["run"](file_path):
                if not _has(cmd[0]) and not cmd[0].startswith(str(Path(tmp))):
                    return f"'{cmd[0]}' isn't installed on this host, so {language} can't be executed here."
                result = subprocess.run(
                    cmd, cwd=tmp, capture_output=True, text=True, timeout=15,
                )
                if result.stdout:
                    output.append(result.stdout)
                if result.stderr:
                    output.append(result.stderr)
                if result.returncode != 0:
                    break
        except subprocess.TimeoutExpired:
            return "Execution timed out (15s limit)."
        except Exception as e:
            return f"Execution error: {e}"

        return "".join(output).strip() or "(no output)"

# LLM providers

DEFAULT_MODELS = {
    "OpenAI (GPT)": "gpt-4o",
    "Anthropic (Claude)": "claude-sonnet-4-6",
    "DeepSeek": "deepseek-chat",
    "Groq": "llama-3.3-70b-versatile",
    "Gemini": "gemini-2.0-flash",
}

ENV_VAR_FOR = {
    "OpenAI (GPT)": "OPENAI_API_KEY",
    "Anthropic (Claude)": "ANTHROPIC_API_KEY",
    "DeepSeek": "DEEPSEEK_API_KEY",
    "Groq": "GROQ_API_KEY",
    "Gemini": "GEMINI_API_KEY",
}


def _call_openai_compatible(base_url, model, api_key, system, user):
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def _call_anthropic(model, api_key, system, user):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in resp.content if block.type == "text")


def _call_groq(model, api_key, system, user):
    from groq import Groq
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def _call_gemini(model, api_key, system, user):
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    gmodel = genai.GenerativeModel(model, system_instruction=system)
    resp = gmodel.generate_content(user)
    return resp.text


def call_llm(provider, model, api_key, system, user):
    if provider == "OpenAI (GPT)":
        return _call_openai_compatible(None, model, api_key, system, user)
    if provider == "Anthropic (Claude)":
        return _call_anthropic(model, api_key, system, user)
    if provider == "DeepSeek":
        return _call_openai_compatible("https://api.deepseek.com", model, api_key, system, user)
    if provider == "Groq":
        return _call_groq(model, api_key, system, user)
    if provider == "Gemini":
        return _call_gemini(model, api_key, system, user)
    raise ValueError(f"Unknown provider: {provider}")


def extract_code(text):
    """Pull the code out of a ```lang ... ``` fenced block if present."""
    match = re.search(r"```[a-zA-Z0-9+#]*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


SYSTEM_PROMPT = textwrap.dedent("""\
    You are an expert software engineer specializing in cross-language code
    translation. Translate the given {source} code into idiomatic, correct,
    production-quality {target} code that preserves the original
    functionality exactly.

    Rules:
    - Use {target} naming conventions, standard library, and idioms rather
      than a literal line-by-line port.
    - Preserve comments that explain non-obvious logic; drop comments that
      only restate the code.
    - Do not add explanations, notes, or commentary outside the code.
    - Respond with ONLY a single fenced code block containing the translated
      {target} code.
""")

# Core actions

def translate(source_lang, target_lang, source_code, provider, model, api_key):
    if not source_code or not source_code.strip():
        return "", "Enter or upload some source code first."
    if source_lang == target_lang:
        return source_code, "Source and target languages are the same — nothing to translate."

    key = api_key.strip() if api_key else os.environ.get(ENV_VAR_FOR.get(provider, ""), "")
    if not key:
        msg = f"No API key provided for {provider}. Paste one, or set {ENV_VAR_FOR.get(provider)} as an env var."
        logger.warning("Translate failed: %s", msg)
        return "", msg

    system = SYSTEM_PROMPT.format(source=source_lang, target=target_lang)
    started = time.time()
    try:
        raw = call_llm(provider, model.strip() or DEFAULT_MODELS[provider], key, system, source_code)
        code = extract_code(raw)
        elapsed = time.time() - started
        logger.info(
            "OK provider=%s model=%s %s->%s chars_in=%d chars_out=%d time=%.2fs",
            provider, model, source_lang, target_lang, len(source_code), len(code), elapsed,
        )
        return code, f"Translated {source_lang} → {target_lang} with {provider} ({elapsed:.1f}s)."
    except Exception as e:
        logger.error(
            "FAIL provider=%s model=%s %s->%s error=%s",
            provider, model, source_lang, target_lang, e,
        )
        return "", f"Translation failed: {e}"


def load_uploaded_file(file_path):
    if not file_path:
        return gr.update(), gr.update()
    ext = Path(file_path).suffix.lower()
    lang = EXT_TO_LANG.get(ext)
    code = Path(file_path).read_text(encoding="utf-8", errors="replace")
    if lang:
        return code, lang
    return code, gr.update()


def make_download(code, language):
    if not code or not code.strip():
        return None
    ext = EXECUTORS.get(language, {}).get("ext", ".txt")
    tmp_dir = Path(tempfile.mkdtemp())
    out_path = tmp_dir / f"translated{ext}"
    out_path.write_text(code, encoding="utf-8")
    return str(out_path)

# UI

with gr.Blocks(title="CodePolyglot — AI Code Translator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌐 CodePolyglot\nTranslate code between 17 languages with an LLM of your choice, then run it.")

    with gr.Row():
        with gr.Column():
            with gr.Row():
                source_lang = gr.Dropdown(LANGUAGES, value="Python", label="Source language")
                upload = gr.File(label="Or upload a file", file_count="single")
            source_code = gr.Code(label="Source code", language="python", lines=18)
            run_source_btn = gr.Button("▶ Run source")
            source_output = gr.Textbox(label="Source output", lines=4)

        with gr.Column():
            with gr.Row():
                target_lang = gr.Dropdown(LANGUAGES, value="JavaScript", label="Target language")
            translated_code = gr.Code(label="Translated code", language="javascript", lines=18)
            with gr.Row():
                run_target_btn = gr.Button("▶ Run translated")
                download_btn = gr.DownloadButton("⬇ Download")
            target_output = gr.Textbox(label="Translated output", lines=4)

    with gr.Accordion("Model settings", open=True):
        with gr.Row():
            provider = gr.Dropdown(list(DEFAULT_MODELS.keys()), value="Anthropic (Claude)", label="Provider")
            model_name = gr.Textbox(value=DEFAULT_MODELS["Anthropic (Claude)"], label="Model")
            api_key = gr.Textbox(label="API key (or set the provider's env var)", type="password")

    translate_btn = gr.Button("Translate →", variant="primary", size="lg")
    status = gr.Markdown("")

    with gr.Accordion("Logs", open=False):
        log_box = gr.Textbox(value=tail_log(), lines=12, interactive=False, show_label=False)
        refresh_logs_btn = gr.Button("Refresh logs")
      
    #  wiring 
  
    def sync_widget_lang(lang):
        return gr.update(language=CODE_WIDGET_LANG.get(lang, None))

    source_lang.change(sync_widget_lang, source_lang, source_code)
    target_lang.change(sync_widget_lang, target_lang, translated_code)

    provider.change(lambda p: DEFAULT_MODELS[p], provider, model_name)

    upload.change(load_uploaded_file, upload, [source_code, source_lang])

    translate_btn.click(
        translate,
        [source_lang, target_lang, source_code, provider, model_name, api_key],
        [translated_code, status],
    )

    run_source_btn.click(run_code, [source_lang, source_code], source_output)
    run_target_btn.click(run_code, [target_lang, translated_code], target_output)

    download_btn.click(make_download, [translated_code, target_lang], download_btn)

    refresh_logs_btn.click(lambda: tail_log(), None, log_box)


if __name__ == "__main__":
    demo.launch()
