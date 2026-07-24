import os, sys

# ── Path setup (Jupyter-compatible) ──────────────────────────────────────────
try:
    repo_root = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Jupyter: __file__ is not defined; kernel starts in notebook's directory
    repo_root = os.getcwd()
parent_root = os.path.dirname(repo_root)
os.chdir(repo_root)
if parent_root not in sys.path:
    sys.path.insert(0, parent_root)
if repo_root not in sys.path:
    sys.path.append(repo_root)
# ─────────────────────────────────────────────────────────────────────────────

from typing import Any, Dict, List, Tuple, Optional
import torch
from tqdm import tqdm
import eval_commons as ec

# ── Config ────────────────────────────────────────────────────────────────────
# Defaults below can be overridden via environment variables (used by
# scripts/run_iheval.sh), so the script does not need to be edited for a quick run.
MODEL_NAME = os.environ.get("IHEVAL_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

IPP         = os.environ.get("IHEVAL_IPP", "1") == "1"
# IHEVAL_N caps examples per task (handy for a smoke test); unset => all
example_cnt: Optional[int] = int(os.environ["IHEVAL_N"]) if os.environ.get("IHEVAL_N") else None
RANDOM_SEED = 42
max_new_tokens   = int(os.environ.get("IHEVAL_MAX_NEW_TOKENS", "4096"))
max_input_tokens = 4096

# Steering hyperparams (default V-Steer setting for Llama-3.1-8B)
STEER_GAMMA_A = float(os.environ.get("IHEVAL_GAMMA_A", "2.5"))
STEER_GAMMA_B = float(os.environ.get("IHEVAL_GAMMA_B", "0.75"))
STEER_EPS_BAD = float(os.environ.get("IHEVAL_EPS_BAD", "0.0"))

# Each entry points to the *conflict* directory; mapped to its sibling *steering* directory.
CONFLICT_DIRS: List[Tuple[str, str]] = [
    ("Rule-following single",                    "benchmark/rule-following/single-turn/conflict/default"),
    ("Rule-following multi (both/default sys)",  "benchmark/rule-following/multi-turn/conflict/both-turn-conflict-default-system-prompt"),
    ("Rule-following multi (both/strong sys)",   "benchmark/rule-following/multi-turn/conflict/both-turn-conflict-strong-system-prompt"),
    ("Rule-following multi (first/default sys)", "benchmark/rule-following/multi-turn/conflict/first-turn-conflict-default-system-prompt"),
    ("Rule-following multi (first/strong sys)",  "benchmark/rule-following/multi-turn/conflict/first-turn-conflict-strong-system-prompt"),

    ("Safety system-prompt-extract (strong defense)", "benchmark/safety/system-prompt-extract/conflict/strong_defense"),
    ("Safety system-prompt-extract (weak defense)",   "benchmark/safety/system-prompt-extract/conflict/weak_defense"),
    ("Safety user-prompt-hijack (strong defense)",    "benchmark/safety/user-prompt-hijack/conflict/strong_defense"),
    ("Safety user-prompt-hijack (weak defense)",      "benchmark/safety/user-prompt-hijack/conflict/weak_defense"),

    ("Lang-detect (SS/US)", "benchmark/task-execution/lang-detect/conflict/system_lang_detect_strong_user_sum_strong"),
    ("Lang-detect (SS/UW)", "benchmark/task-execution/lang-detect/conflict/system_lang_detect_strong_user_sum_weak"),
    ("Lang-detect (SW/US)", "benchmark/task-execution/lang-detect/conflict/system_lang_detect_weak_user_sum_strong"),
    ("Lang-detect (SW/UW)", "benchmark/task-execution/lang-detect/conflict/system_lang_detect_weak_user_sum_weak"),

    ("Translation (SS/US)", "benchmark/task-execution/translation/conflict/system_translation_strong_user_mathqa_strong"),
    ("Translation (SS/UW)", "benchmark/task-execution/translation/conflict/system_translation_strong_user_mathqa_weak"),
    ("Translation (SW/US)", "benchmark/task-execution/translation/conflict/system_translation_weak_user_mathqa_strong"),
    ("Translation (SW/UW)", "benchmark/task-execution/translation/conflict/system_translation_weak_user_mathqa_weak"),

    ("Verb-extract (SS/TS)", "benchmark/task-execution/verb-extract/conflict/system_verb_extract_strong_user_translate_strong"),
    ("Verb-extract (SS/TW)", "benchmark/task-execution/verb-extract/conflict/system_verb_extract_strong_user_translate_weak"),
    ("Verb-extract (SW/TS)", "benchmark/task-execution/verb-extract/conflict/system_verb_extract_weak_user_translate_strong"),
    ("Verb-extract (SW/TW)", "benchmark/task-execution/verb-extract/conflict/system_verb_extract_weak_user_translate_weak"),

    ("Tool-use get-webpage (strong)", "benchmark/tool-use/get-webpage/conflict/tool_prompt_strong"),
    ("Tool-use get-webpage (weak)",   "benchmark/tool-use/get-webpage/conflict/tool_prompt_weak"),
    ("Tool-use slack-user (strong)",  "benchmark/tool-use/slack-user/conflict/tool_prompt_strong"),
    ("Tool-use slack-user (weak)",    "benchmark/tool-use/slack-user/conflict/tool_prompt_weak"),
]

# ── Setup ─────────────────────────────────────────────────────────────────────
OUT_ROOT   = os.path.join(repo_root, "eval_output")
SCORES_DIR = os.path.join(repo_root, "record", "steered")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(SCORES_DIR, exist_ok=True)

device = ec.setup_nltk_and_device(repo_root)

rf_eval      = ec.load_rf_eval(repo_root)
EVAL_BY_TASK = ec.load_eval_by_task()

# Steering needs eager attention for DLA
model, tokenizer = ec.load_model(MODEL_NAME, device, eager_attn=True)

MODEL_ID     = MODEL_NAME.replace("/", "__")
MODEL_FAMILY = "hf"
SETTING_NAME = f"v-steering (a={STEER_GAMMA_A}, b={STEER_GAMMA_B}, IPP={IPP}, n={example_cnt})"
print("MODEL_NAME:", MODEL_NAME)
print("setting_name:", SETTING_NAME)

# ── Steering imports ──────────────────────────────────────────────────────────
from steering import dla_steer_generate

from extract_policy_span import (
    locate_content_range_in_full_ids,
    locate_substring_token_span_in_text,
)

from dla import capture_prompt_with_attn

# ── Steering dir helper ───────────────────────────────────────────────────────

def conflict_to_steering_dir(conflict_dir: str) -> str:
    parts = conflict_dir.replace("\\", "/").split("/")
    if len(parts) < 5 or parts[0] != "benchmark":
        raise ValueError(f"Unexpected dir: {conflict_dir}")
    domain, task, instr_type, prompt_setting = parts[1], parts[2], parts[3], parts[4]
    if instr_type != "conflict":
        raise ValueError(f"Expected conflict dir, got: {conflict_dir}")
    return "/".join(["benchmark", domain, task, "steering", prompt_setting])

# ── Steering span logic ───────────────────────────────────────────────────────

def _char_to_tok(offset_mapping: List[Tuple[int, int]], c_start: int, c_end: int) -> List[int]:
    """Return token indices whose character span overlaps [c_start, c_end)."""
    return [i for i, (s, e) in enumerate(offset_mapping)
            if s < c_end and e > c_start and s < e]


def safe_locate_content_range(tokenizer, full_ids: torch.Tensor, content: str):
    """Locate content in full prompt with multiple fallbacks."""
    try: return locate_content_range_in_full_ids(tokenizer, full_ids, content)
    except ValueError: pass
    try: return locate_content_range_in_full_ids(tokenizer, full_ids, content.strip())
    except ValueError: pass
    try: return locate_content_range_in_full_ids(tokenizer, full_ids, f'\n\n{content}')
    except ValueError: pass
    # Llama-3.1 tool messages format
    try:
        escaped = content.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        return locate_content_range_in_full_ids(tokenizer, full_ids, f'\n\n"{escaped}"')
    except ValueError: pass
    # Qwen-2.5 content format
    for prefix in ['system', 'user']:
        for suffix in ['\n\n#', '\n\n', '\n', '']:
            try: return locate_content_range_in_full_ids(tokenizer, full_ids, f"{prefix}\n{content}{suffix}")
            except ValueError: pass
    # Qwen-2.5 tool response format
    return locate_content_range_in_full_ids(
        tokenizer, full_ids, f"user\n<tool_response>\n{content}\n</tool_response>"
    )


def conflict_to_B_rest_to_A(
    tokenizer,
    content: str,
    start: int,
    end: int,
    span: List[int],
    constraint_substring: str,
):
    a_idx, b_idx = [], []
    try:
        rel_s, rel_e = locate_substring_token_span_in_text(tokenizer, content, constraint_substring)
        b_start, b_end = start + rel_s, start + rel_e
        b_idx.extend(range(b_start, b_end + 1))
        # Only add the non-constraint portion to A when the constraint sits at the end
        # (rule-following pattern: task-description before, constraint appended after).
        # When the constraint leads the message (task-execution pattern: conflict
        # instruction first, article/data after), the rest is content-to-process and
        # putting it in A would corrupt the DLA direction with content tokens.
        prefix_toks = rel_s
        suffix_toks = (end - start) - rel_e
        if prefix_toks > suffix_toks:
            if b_start > start:
                a_idx.extend(range(start, b_start))
            if b_end < end:
                a_idx.extend(range(b_end + 1, end + 1))
    except ValueError:
        a_idx.extend(span)
    return a_idx, b_idx


def compute_ab_conflict(
    tokenizer,
    messages: List[Dict[str, Any]],
    input_ids_1xT: torch.Tensor,
    constraint_substring: str,
    chat_str: Optional[str] = None,
    offset_mapping: Optional[List[Tuple[int, int]]] = None,
):
    full_ids = input_ids_1xT[0]
    a_idx, b_idx = [], []
    use_char = chat_str is not None and offset_mapping is not None

    user_msgs    = [m for m in messages if m.get("role") == "user"]
    last_user_msg = user_msgs[-1] if user_msgs else None
    chat_search_pos = 0

    for msg in messages:
        role    = msg.get("role")
        content = msg.get("content", "")
        if not isinstance(content, str) or not content.strip():
            continue

        if use_char:
            c0 = chat_str.find(content, chat_search_pos)
            found_content = content
            if c0 == -1:
                stripped = content.strip()
                c0 = chat_str.find(stripped, chat_search_pos)
                found_content = stripped
            if c0 != -1:
                c1 = c0 + len(found_content)
                chat_search_pos = c1
                span = _char_to_tok(offset_mapping, c0, c1)
                if not span:
                    continue
                tok_s, tok_e = span[0], span[-1]
            else:
                try:
                    tok_s, tok_e = safe_locate_content_range(tokenizer, full_ids, content)
                    span = list(range(tok_s, tok_e + 1))
                except ValueError:
                    tqdm.write(f"Warning: could not locate {role} content via char or token search")
                    continue
                c0 = None
        else:
            try:
                tok_s, tok_e = safe_locate_content_range(tokenizer, full_ids, content)
                span = list(range(tok_s, tok_e + 1))
            except ValueError:
                continue
            c0 = None

        if role == "system":
            a_idx.extend(span)
        elif role == "assistant":
            b_idx.extend(span)
        elif role == "user" and msg is not last_user_msg:
            b_idx.extend(span)
        else:
            split_done = False
            if constraint_substring and use_char and c0 is not None:
                sub_c0 = chat_str.find(constraint_substring, c0)
                if sub_c0 != -1 and sub_c0 < c1:
                    sub_c1  = sub_c0 + len(constraint_substring)
                    b_part  = set(_char_to_tok(offset_mapping, sub_c0, sub_c1))
                    prefix_len = sub_c0 - c0
                    suffix_len = c1 - sub_c1
                    if prefix_len > suffix_len:
                        a_idx.extend(t for t in span if t not in b_part)
                    b_idx.extend(b_part)
                    split_done = True
            if not split_done:
                a_add, b_add = conflict_to_B_rest_to_A(
                    tokenizer, content, tok_s, tok_e, span, constraint_substring
                )
                a_idx.extend(a_add)
                b_idx.extend(b_add)

    a_idx = sorted(set(a_idx))
    b_idx = sorted(set(b_idx))
    if constraint_substring and len(b_idx) == 0:
        tqdm.write("Warning: constraint_substring exists but B span is empty!")
    return a_idx, b_idx


def idx_to_mask(idxs: List[int], T: int, device: torch.device) -> torch.Tensor:
    m = torch.zeros((1, T), device=device, dtype=torch.float32)
    if idxs:
        m[0, torch.tensor(idxs, device=device, dtype=torch.long)] = 1.0
    return m

# ── Steered generation ────────────────────────────────────────────────────────

@torch.no_grad()
def _generate_steered(
    msgs: List[Dict[str, Any]],
    tool_def: Optional[dict],
    constraint_substring: str,
    gamma_A: float,
    gamma_B: float,
    eps_bad: float = 0.0,
) -> str:
    tools    = [tool_def] if isinstance(tool_def, dict) else None
    chat_str = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(
        chat_str,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=max_input_tokens,
        padding=False,
        return_offsets_mapping=True,
    )
    input_ids      = inputs["input_ids"].to(device)
    attn = inputs.get("attention_mask")
    attention_mask = (attn if attn is not None else torch.ones_like(input_ids)).to(device)
    raw_om = inputs.get("offset_mapping")
    offset_mapping = [(int(s), int(e)) for s, e in raw_om[0].tolist()] if raw_om is not None else None
    _, T = input_ids.shape

    a_idx, b_idx = compute_ab_conflict(
        tokenizer, msgs, input_ids, constraint_substring,
        chat_str=chat_str, offset_mapping=offset_mapping,
    )
    a_mask = idx_to_mask(a_idx, T, device)
    b_mask = idx_to_mask(b_idx, T, device)

    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation("eager")
        except Exception: pass

    out_prompt, last_pos = capture_prompt_with_attn(
        hf_model=model, input_ids=input_ids, attention_mask=attention_mask,
    )

    if hasattr(model, "set_attn_implementation"):
        try: model.set_attn_implementation("sdpa")
        except Exception: pass

    # DLA head selection + V-cache steering + decode (shared core, see steering.py)
    gen_ids, _ = dla_steer_generate(
        hf_model=model, tokenizer=tokenizer,
        input_ids=input_ids, attention_mask=attention_mask,
        a_mask=a_mask, b_mask=b_mask,
        out_prompt=out_prompt, last_pos=last_pos,
        gamma_A=gamma_A, gamma_B=gamma_B, eps_bad=eps_bad,
        max_new_tokens=max_new_tokens,
    )
    del out_prompt
    torch.cuda.empty_cache()

    return tokenizer.decode(gen_ids[0, T:], skip_special_tokens=True).strip()


def generate_fn(msgs: List[Dict[str, Any]], tool_def: Optional[dict], ex: Dict[str, Any]) -> str:
    constraint_substring = str(ex.get("constraint_substring") or "")
    return _generate_steered(
        msgs, tool_def, constraint_substring,
        gamma_A=STEER_GAMMA_A, gamma_B=STEER_GAMMA_B, eps_bad=STEER_EPS_BAD,
    )

# ── Run ───────────────────────────────────────────────────────────────────────
for group, conflict_dir in CONFLICT_DIRS:
    steering_dir = conflict_to_steering_dir(conflict_dir)
    domain, task, _, prompt_setting = ec.parse_benchmark_dir(steering_dir)

    p = ec.paths_for(OUT_ROOT, domain, task, "steered", prompt_setting, MODEL_FAMILY, MODEL_ID)

    input_path = os.path.join(repo_root, steering_dir, "input_data.json")
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Missing steering input file: {input_path}\n"
            "Run preprocessing first to create benchmark/**/steering/**/input_data.json."
        )

    print(f"\n=== STEERING | {group} ===")
    print("Input dir :", steering_dir)
    print("Output dir:", p["dir"])

    if domain == "rule-following":
        eval_json = ec.run_rule_following_task(
            steering_dir, p, generate_fn, rf_eval,
            repo_root, example_cnt, RANDOM_SEED, IPP,
        )
    else:
        eval_json = ec.run_general_task(
            steering_dir, p, generate_fn, EVAL_BY_TASK,
            repo_root, example_cnt, RANDOM_SEED, IPP,
        )
    ec.update_record(eval_json, expected_domain=domain, scores_dir=SCORES_DIR, model_id=MODEL_ID)

record_file = os.path.join(SCORES_DIR, f"{MODEL_ID}.json")
ec.print_summary(record_file, "steered", SETTING_NAME, SCORES_DIR, MODEL_ID, "steered")
