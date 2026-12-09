# WildBench v2 (Lin et al., ICLR 2025), the 146 tasks whose primary_tag is "Creative Writing" -- the creative-writing set
# REAP (arXiv 2510.13999, App. C) evaluates ("146 creative writing prompts sampled from WildBench"). Responses are judged
# offline (tools/wildbench_judge.py) with the official WildBench WB-Score / pairwise rubrics; nothing is scored here.
#
# WildBench sends the real user turns verbatim (no instruction wrapper), so both templates are the identity. Multi-turn
# tasks (14 of 146) keep their recorded history; only the LAST user turn is answered, as in WildBench's own inference.
from datasets import load_dataset

WILDBENCH_REVISION = "26c49eb39d7d5ce2099b0bbafed5a88dcce954ec"   # allenai/WildBench, 2025-03-04 (pinned)
WILDBENCH_TAG = "Creative Writing"

QWEN_QUERY_TEMPLATE = "{Question}"
LLAMA_QUERY_TEMPLATE = "{Question}"


def load_wildbench_creative_dataset(query_version: str = "qwen"):
    if query_version == "qwen":
        QUERY_TEMPLATE = QWEN_QUERY_TEMPLATE
    elif query_version == "llama":
        QUERY_TEMPLATE = LLAMA_QUERY_TEMPLATE
    else:
        raise ValueError(f"Unknown query_version: {query_version}")

    raw = load_dataset("allenai/WildBench", "v2", split="test", revision=WILDBENCH_REVISION)
    examples = []
    for entry in raw:
        if entry["primary_tag"] != WILDBENCH_TAG:
            continue
        turns = [{"role": t["role"], "content": t["content"]} for t in entry["conversation_input"]]
        assert turns and turns[-1]["role"] == "user", entry["session_id"]
        examples.append({
            "session_id": entry["session_id"],
            "history": turns[:-1],
            "query": QUERY_TEMPLATE.format(Question=turns[-1]["content"]),
            "checklist": list(entry["checklist"]),
        })
    assert len(examples) == 146, len(examples)
    return examples
