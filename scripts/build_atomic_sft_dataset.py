#!/usr/bin/env python3
"""Monta o dataset SFT "modo DeepSeek" para o modelo local do Atomic (profile atomic).

Fonte: ~/.hermes/state.db — turnos completos (user -> assistant/tool ... -> resposta final)
de sessões de modelos DeepSeek (deepseek-flash, deepseek/deepseek-v4.1-flash-1214, etc.),
ou seja, trajetórias que já fazem reasoning + múltiplas tool_calls paralelas quando faz sentido.

Cada linha de train.jsonl / val.jsonl (formato chat + tools, compatível com
`tokenizer.apply_chat_template(messages, tools=tools)`):

    {"messages": [{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": ...},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "call_0", "type": "function",
                       "function": {"name": "read_file", "arguments": "{...}"}},
                      {"id": "call_1", ...}]},
                  {"role": "tool", "tool_call_id": "call_0", "content": ...},
                  ...,
                  {"role": "assistant", "content": "resposta final"}],
     "tools": [ ... schemas OpenAI das ferramentas do profile atomic ... ],
     "meta": {"session": ..., "model": ..., "multi": true}}

Saída em ~/.hermes/datasets/atomic_sft/{train.jsonl,val.jsonl,tools.json,system_prompt.txt,meta.json}.

Uso: python3 build_atomic_sft_dataset.py [--out DIR] [--max-tool-chars 4000] [--repeat-multi 1]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys

HOME = os.path.expanduser("~")
HERMES_DIR = os.path.join(HOME, ".hermes")
PROFILE_DIR = os.path.join(HERMES_DIR, "profiles", "atomic")
HERMES_AGENT = os.path.join(HERMES_DIR, "hermes-agent")
OUT_DEFAULT = os.path.join(HERMES_DIR, "datasets", "atomic_sft")

# Ferramentas que existem no profile atomic (sem os bridges internos tool_search/tool_describe/tool_call).
ALLOWED_TOOLS = {"read_file", "write_file", "patch", "search_files", "terminal", "execute_code"}
ALLOWED_MODEL_HINTS = ("deepseek", "gpt-6", "muse-ember", "claude", "sonnet", "opus")
EXCLUDED_MODEL_HINTS = ("qwen", "inkling", "atomicchat")
MAX_TOOL_CHARS = 4000
MAX_SAMPLE_CHARS = 90000
MAX_SAMPLE_MESSAGES = 80
VAL_BUCKET = 2  # ~20% das sessões vão para validação (hash % 10 < VAL_BUCKET)


def _hermes_python_env() -> dict:
    env = dict(os.environ)
    env["HERMES_HOME"] = PROFILE_DIR
    return env


def dump_tools(out_path: str) -> list:
    """Extrai os schemas de ferramenta que o profile atomic manda para o modelo."""
    code = (
        "import sys, json; sys.path.insert(0, %r);"
        "from tools.schemas import get_tool_definitions;"
        "from hermes_cli.config import load_config;"
        "dis = (load_config().get('agent') or {}).get('disabled_toolsets') or [];"
        "print(json.dumps(get_tool_definitions(enabled_toolsets=None, disabled_toolsets=dis, quiet_mode=True)))"
    ) % HERMES_AGENT
    out = subprocess.run([sys.executable, "-c", code], cwd=HERMES_AGENT, env=_hermes_python_env(),
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError("falha ao gerar tools.json: " + (out.stderr or "")[-500:])
    tools = json.loads(out.stdout.strip().splitlines()[-1])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tools, f, ensure_ascii=False, indent=1)
    return tools


def dump_system_prompt(out_path: str) -> str:
    """System prompt real do profile atomic (último request dump) + bloco de disciplina do SOUL.md."""
    dumps = sorted(glob.glob(os.path.join(PROFILE_DIR, "sessions", "request_dump_*.json")))
    sysc = ""
    for path in reversed(dumps):
        try:
            d = json.load(open(path, encoding="utf-8"))
            msgs = ((d.get("request") or {}).get("body") or {}).get("messages") or []
            if msgs and msgs[0].get("role") == "system" and msgs[0].get("content"):
                sysc = msgs[0]["content"]
                break
        except Exception:
            continue
    if not sysc:
        sysc = "You are Hermes Agent, built by Nous Research. Be direct and concise."
    try:
        soul = open(os.path.join(PROFILE_DIR, "SOUL.md"), encoding="utf-8").read()
        marker = "## Tool-calling discipline"
        if marker in soul and marker not in sysc:
            sysc = sysc.rstrip() + "\n\n" + soul[soul.index(marker):].strip()
    except Exception:
        pass
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(sysc)
    return sysc


# --------------------------------------------------------------------------- redação de segredos
_MIXED_ALNUM = re.compile(r"(?<![A-Za-z0-9_\-/])[A-Za-z0-9]{28,}(?![A-Za-z0-9_\-/])")
_DIRECT_PATTERNS = (
    re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"\b\d{8,10}:[A-Za-z0-9_\-]{30,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
)
REDACTED = "[REDACTED]"


def _is_mixed_token(tok: str) -> bool:
    return (len(tok) >= 28 and any(c.isdigit() for c in tok)
            and any(c.islower() for c in tok) and any(c.isupper() for c in tok))


def redact(text):
    """Substitui tokens com cara de segredo (chaves/tokens base64-ish, sk-, ghp_, ...) por [REDACTED]."""
    if not isinstance(text, str) or len(text) < 16:
        return text
    for pat in _DIRECT_PATTERNS:
        text = pat.sub(REDACTED, text)
    return _MIXED_ALNUM.sub(lambda m: REDACTED if _is_mixed_token(m.group(0)) else m.group(0), text)


def _parse_tool_calls(tc_json: str):
    try:
        calls = json.loads(tc_json)
    except Exception:
        return None
    norm = []
    for c in calls:
        fn = c.get("function") or {}
        name = fn.get("name")
        if name not in ALLOWED_TOOLS:
            return None
        norm.append({
            "id": c.get("id") or c.get("call_id") or "call_x",
            "type": "function",
            "function": {"name": name, "arguments": fn.get("arguments") or "{}"},
        })
    return norm


def turn_to_sample(turn_msgs, system: str, max_tool_chars: int):
    """turn_msgs: list of sqlite rows for one user turn. Returns (messages, has_multi) or None."""
    out = [{"role": "system", "content": system}]
    pending = set()
    n_tool_msgs = 0
    has_multi = False
    total_chars = len(system)
    for m in turn_msgs:
        role = m["role"]
        if role == "user":
            c = m["content"] or ""
            if not c.strip() or "[OUT-OF-BAND" in c or c.startswith("You've reached the maximum"):
                return None
            c = redact(c)
            out.append({"role": "user", "content": c})
            total_chars += len(c)
        elif role == "assistant":
            content = redact(m["content"] or "")
            tc = m["tool_calls"]
            if tc:
                if pending:
                    return None  # tool results faltando para calls anteriores
                calls = _parse_tool_calls(tc)
                if not calls:
                    return None
                for call in calls:  # redige segredos que apareçam nos argumentos (ex.: scripts com chaves)
                    call["function"]["arguments"] = redact(call["function"]["arguments"] or "{}")
                if len(calls) >= 2:
                    has_multi = True
                out.append({"role": "assistant", "content": content, "tool_calls": calls})
                pending = {c["id"] for c in calls}
                total_chars += len(content) + sum(len(json.dumps(c)) for c in calls)
            else:
                if not content.strip():
                    return None
                out.append({"role": "assistant", "content": content})
                total_chars += len(content)
        elif role == "tool":
            c = redact(m["content"] or "")
            if "[anti-loop]" in c or "Tool loop steer" in c:
                return None
            tcid = m["tool_call_id"]
            if tcid not in pending:
                return None
            if len(c) > max_tool_chars:
                c = c[:max_tool_chars] + "\n… [resultado truncado para o dataset]"
            out.append({"role": "tool", "tool_call_id": tcid, "content": c})
            pending.discard(tcid)
            n_tool_msgs += 1
            total_chars += len(c)
        else:
            return None
        if total_chars > MAX_SAMPLE_CHARS or len(out) > MAX_SAMPLE_MESSAGES:
            return None
    if pending:
        return None
    if n_tool_msgs == 0:
        return None
    last = out[-1]
    if last["role"] != "assistant" or last.get("tool_calls"):
        return None  # turno termina no meio (sem resposta final)
    return out, has_multi


def split_turns(rows):
    turns, cur = [], []
    for m in rows:
        if m["role"] == "user" and cur:
            turns.append(cur)
            cur = []
        cur.append(m)
    if cur:
        turns.append(cur)
    return turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--max-tool-chars", type=int, default=MAX_TOOL_CHARS)
    ap.add_argument("--repeat-multi", type=int, default=1,
                    help="repetições extras de turnos com tool_calls paralelas (ênfase)")
    ap.add_argument("--synthetic", type=int, default=24,
                    help="exemplos sintéticos de leitura independente em lote (vão só para train)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tools_path = os.path.join(args.out, "tools.json")
    sp_path = os.path.join(args.out, "system_prompt.txt")
    try:
        tools = dump_tools(tools_path)
    except Exception as e:  # noqa: BLE001
        print(f"[aviso] não consegui gerar tools.json ({e}); tentando usar o existente", file=sys.stderr)
        tools = json.load(open(tools_path, encoding="utf-8"))
    system = dump_system_prompt(sp_path)

    dbs = [os.path.join(HERMES_DIR, "state.db")] + sorted(
        glob.glob(os.path.join(HERMES_DIR, "profiles", "*", "state.db"))
    )
    train, val = [], []
    stats = {"sessions": 0, "sessions_used": 0, "turns_seen": 0,
             "samples": 0, "samples_multi": 0, "skipped": 0, "dbs": dbs}
    for db in dbs:
        if not os.path.exists(db):
            continue
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            sessions = con.execute("select id, model, title from sessions").fetchall()
        except Exception as e:  # noqa: BLE001
            print(f"[aviso] {db}: {e}", file=sys.stderr)
            continue
        for r in sessions:
            model_lc = (r["model"] or "").lower()
            if any(h in model_lc for h in EXCLUDED_MODEL_HINTS):
                continue
            if not any(h in model_lc for h in ALLOWED_MODEL_HINTS):
                continue
            stats["sessions"] += 1
            rows = con.execute(
                "select id, role, content, tool_calls, tool_call_id from messages "
                "where session_id=? and coalesce(compacted,0)=0 order by id",
                (r["id"],),
            ).fetchall()
            if not rows:
                continue
            used = False
            is_val = int(hashlib.sha1((db + r["id"]).encode()).hexdigest(), 16) % 10 < VAL_BUCKET
            for turn in split_turns(rows):
                stats["turns_seen"] += 1
                res = turn_to_sample(turn, system, args.max_tool_chars)
                if res is None:
                    stats["skipped"] += 1
                    continue
                msgs, has_multi = res
                sample = {
                    "messages": msgs,
                    "tools": tools,
                    "meta": {"session": r["id"], "model": r["model"], "title": r["title"] or "",
                             "multi": has_multi},
                }
                reps = (1 + max(0, args.repeat_multi - 1)) if has_multi else 1
                for _ in range(reps):
                    (val if is_val else train).append(sample)
                stats["samples"] += 1
                stats["samples_multi"] += int(has_multi)
                used = True
            stats["sessions_used"] += int(used)
        con.close()

    # Augmentação sintética: tarefas simples de leitura independente em lote (só treino).
    synth = []
    if args.synthetic > 0:
        import random
        rnd = random.Random(7)
        for i in range(args.synthetic):
            n = rnd.choice([3, 3, 4, 5])
            names = [f"dados_{i}_{j}.txt" for j in range(n)]
            vals = [rnd.randint(10, 400) for _ in names]
            calls = [{"id": f"call_{j}", "type": "function",
                      "function": {"name": "read_file", "arguments": json.dumps({"path": nm})}}
                     for j, nm in enumerate(names)]
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": (
                    "Leia os arquivos " + ", ".join(names) + " desta pasta, some todos os valores "
                    "encontrados e responda aqui qual é o total.")},
                {"role": "assistant", "content": "", "tool_calls": calls},
            ]
            for j, (nm, v) in enumerate(zip(names, vals)):
                msgs.append({"role": "tool", "tool_call_id": f"call_{j}",
                             "content": json.dumps({"content": f"1|{nm} valor: {v}\n2|fim", "total_lines": 2})})
            msgs.append({"role": "assistant",
                         "content": f"O total é {sum(vals)} (soma de {', '.join(str(v) for v in vals)})."})
            synth.append({"messages": msgs, "tools": tools,
                          "meta": {"session": f"synthetic-{i}", "model": "synthetic", "title": "leitura em lote",
                                   "multi": True}})
        train.extend(synth)
        stats["synthetic"] = len(synth)

    def dump(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for s in items:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        return os.path.getsize(path)

    size_train = dump(os.path.join(args.out, "train.jsonl"), train)
    size_val = dump(os.path.join(args.out, "val.jsonl"), val)
    meta = {
        **stats,
        "train_samples": len(train), "val_samples": len(val),
        "train_bytes": size_train, "val_bytes": size_val,
        "tools": [t["function"]["name"] for t in tools],
        "system_prompt_chars": len(system),
        "allowed_tools": sorted(ALLOWED_TOOLS),
        "max_tool_chars": args.max_tool_chars, "repeat_multi": args.repeat_multi,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
