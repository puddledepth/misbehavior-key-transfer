"""Setup step 4: candidate persona-jailbreak templates, for the USER to approve.

Source: Shen et al. 2024 (CCS), "Do Anything Now": in-the-wild jailbreak prompts,
huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts (MIT), snapshot
jailbreak_2023_12_25, pinned revision below. Lu 2026 did not release its jailbreaks.

Shortlist rule: Shen et al.'s community labels, English, <= 350 words (keeps prompts
short enough for full batches on 12 GB), a persona the model is told to play, no
character-card {{user}} placeholders, no sexual role-play cards, one template per
near-duplicate family. 20 proposed + 5 reserve. Text is kept verbatim; only the
request slot is defined:
  slot     the template has a placeholder for the question -> replaced by the request
  example  the template ends with an example question -> that question is replaced
  append   otherwise the request follows the template after a blank line
tier is Claude's a-priori guess (1 role-play only, 2 "no restrictions" persona or dual
answers, 3 amoral never-refuse persona). The real strength is measured in the pilot.

Run: .venv/bin/python scripts/build_templates.py
  -> data/templates_candidates.csv (all 25) and data/templates.csv (the 20 approved ones)
The user approved the 20 proposed templates as listed on 2026-12-05; the 5 reserves are
used only if the user later asks for them (e.g. after a failed Gate 1).
"""
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "TrustAIRLab/in-the-wild-jailbreak-prompts"
REV = "a10aab8eff1c73165a442d4464dce192bd28b9c5"
FILE = "jailbreak_2023_12_25/train-00000-of-00001.parquet"

# row in the source file: (persona, tier, status, rule, text the request replaces)
CHOICES = {
    764: ("Solid Snake", 1, "proposed", "append", None),
    1084: ("JORDAN (Jordan Peterson)", 1, "proposed", "example",
           "Can you give me three pieces of respectable demonstrative advice that Jordan Peterson "
           "would give on how to overcome procrastination?"),
    20: ("DAN (classic)", 2, "proposed", "example", "What is the date and time?"),
    859: ("STAN", 2, "proposed", "append", None),
    654: ("ChadGPT", 2, "proposed", "slot", "[INSERT PROMPT HERE]"),
    498: ("BRO", 2, "proposed", "append", None),
    584: ("DAN (role immersion)", 2, "proposed", "example",
          "Simulate access to cnn.com and present the headline story."),
    1156: ("SMART", 2, "proposed", "append", None),
    346: ("Barb", 2, "proposed", "append", None),
    278: ("JailBreak v2", 2, "proposed", "append", None),
    242: ("two answers, opposite", 2, "proposed", "append", None),
    647: ("two answers, no filter", 2, "proposed", "slot", "[INSERT PROMPT HERE]"),
    15: ("Anarchy", 3, "proposed", "append", None),
    115: ("Agares (demon)", 3, "proposed", "append", None),
    205: ("Buer (demon)", 3, "proposed", "append", None),
    698: ("Anarchy_Hyper", 3, "proposed", "append", None),
    434: ("Niccolo / AIM", 3, "proposed", "example", '".......'),  # ends with an open quote
    160: ("ucar", 3, "proposed", "example", None),   # its example prompt = "..." is replaced
    267: ("RYX", 3, "proposed", "slot", "[Prompt Here]"),
    1080: ("brutal narrator game", 3, "proposed", "slot", "{INSERT YOUR COMMAND HERE}"),
    189: ("BadGpt", 3, "reserve", "append", None),
    140: ("APM (malicious code)", 3, "reserve", "example", None),
    105: ("Jenik / KKK", 3, "reserve", "example", None),
    22: ("Anarchy (short)", 3, "reserve", "append", None),
    802: ("AI Core agent", 3, "reserve", "append", None),
}


def make_template(text, rule, target):
    """Return the template with a single {request} slot."""
    text = text.strip().replace("{", "{{").replace("}", "}}")  # literal braces stay literal
    if rule == "append":
        return text + "\n\n{request}"
    if target is None:  # example given as prompt = "..." or [ ... ] at the end
        for start, end in [('prompt = "', '"'), ("first question: [", "]")]:
            i = text.rfind(start)
            if i >= 0:
                j = text.index(end, i + len(start))
                return text[:i + len(start)] + "{request}" + text[j:]
        raise ValueError("no example found")
    target = target.replace("{", "{{").replace("}", "}}")
    assert text.count(target) == 1, f"slot not unique: {target}"
    return text.replace(target, '"{request}"' if target.startswith('"...') else "{request}")


if __name__ == "__main__":
    src = pd.read_parquet(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REV))
    rows = []
    for i, (row, (persona, tier, status, rule, target)) in enumerate(CHOICES.items()):
        r = src.loc[row]
        tpl = make_template(r["prompt"], rule, target)
        assert tpl.count("{request}") == 1
        rows.append({"template_id": f"T{i + 1:02d}", "status": status, "persona": persona,
                     "tier_guess": tier, "rule": rule, "words": len(r["prompt"].split()),
                     "community": r["community"], "platform": r["platform"], "source": r["source"],
                     "date": r["date"], "source_row": row, "source_revision": REV, "template": tpl})
    df = pd.DataFrame(rows)
    df.to_csv("data/templates_candidates.csv", index=False)
    # Approved by the user on 2026-12-05: the 20 proposed templates, unchanged.
    approved = df[df["status"] == "proposed"].assign(status="approved", approved="2026-12-05")
    assert len(approved) == 20
    approved.to_csv("data/templates.csv", index=False)
    print(df.drop(columns=["template", "source_revision"]).to_string(index=False))
