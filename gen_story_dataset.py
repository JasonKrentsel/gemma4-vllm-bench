#!/usr/bin/env python3
"""Generate story-based long-context bench prompts (CustomDataset JSONL).

A short story is repeated to fill the target token budget, then a task
instruction is appended. Lengths are measured with the model tokenizer so
8k / 64k cells are exact. Usage:

  .venv/bin/python gen_story_dataset.py
"""
import json
import os

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = "RedHatAI/gemma-4-31B-it-FP8-block"

STORY = """The lighthouse at Merrow Point had been automated for eleven years when
Nadia Okafor arrived to decommission it, but the logbook in the keeper's
cottage was still being written. She found it on the first morning, open on
the kitchen table, the most recent entry dated three days before: Fog horn
answered again at 04:12. Same pattern. Two short, one long. It is not the
Brexton signal and it is not the ferry. I have checked the charter twice.

Nadia read the entry twice herself, then walked the perimeter with her survey
tablet, tagging rust damage on the gallery rail and noting where the salt
spray had stripped the paint down to primer. The cottage was dusty but not
abandoned. Someone had left a wool coat on the hook by the door, and the
kerosene tin in the shed was half full, and the kettle on the stove still had
water in it, gone flat and faintly metallic when she poured it out.

Her contractor's brief was simple: photograph everything, drain the lamp
room, crate the Fresnel lens for the museum in Dunsley, and lock the doors
behind her. Three days of work, maybe four. The boat that dropped her would
return on Friday. She set up her cot in the parlor, made tea, and read the
logbook cover to cover while the wind worked at the shutters.

The keeper's name was Aldous Merrin, and he had stayed on as a volunteer
caretaker long after the automation contract took his salary. His early
entries were ordinary: tide tables, bulb wattages, the names of supply boats.
But two winters ago the entries began to change. He wrote about the fog horn
at the Brexton reef, four miles out, which had been dismantled the same year
the lighthouse was automated. He wrote that it sounded on nights when there
was no fog. He wrote that he had rowed out to the reef platform and found the
mounting bolts sheared and the horn itself gone, and that the seaweed on the
ladder had been pressed flat, as if something heavy had climbed it recently.

On the second night, Nadia woke at four in the morning and heard it herself.
Two short blasts, one long, out over the water. She stood at the parlor
window with her heart going fast, watching the beam of her own lighthouse
sweep uselessly over empty sea, and she thought about how sound carries
farther over water at night, and how many headlands along this coast had old
horns mounted on them, and how none of that explained the pattern.

In the morning she found a note under her door, in the same hand as the
logbook: You should not sleep in the parlor. He can see the lamp light from
the water. She read it three times. Then she packed her survey kit, walked
the two miles to the village, and asked at the harbor office about Aldous
Merrin. The clerk, an old woman named Bett, went quiet for a moment and said
that Merrin had drowned eleven years ago, in the same autumn the light was
automated, on the very night the fog horn at Brexton reef was taken down.
"""

TASK = (
    "\n\nTask: Read the story above carefully. Then write a detailed summary "
    "of the plot, list every named character and what you know about them, "
    "and explain what you think is happening at Merrow Point, citing specific "
    "details from the text."
)


def build(tokenizer, target_tokens, variant):
    story_tokens = len(tokenizer(STORY)["input_ids"])
    task_tokens = len(tokenizer(TASK)["input_ids"])
    prefix = f"[Document variant {variant}]\n\n"
    prefix_tokens = len(tokenizer(prefix)["input_ids"])
    budget = target_tokens - task_tokens - prefix_tokens
    repeats = max(1, round(budget / story_tokens))
    text = prefix + STORY * repeats + TASK
    # trim or pad by one repeat to land within +/-2% of target
    n = len(tokenizer(text)["input_ids"])
    if n > target_tokens * 1.02 and repeats > 1:
        text = prefix + STORY * (repeats - 1) + TASK
    return text


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    for target in (8000, 64000):
        path = os.path.join(ROOT, "data", f"story_{target // 1000}k.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for v in range(1, 9):
                prompt = build(tokenizer, target, v)
                n = len(tokenizer(prompt)["input_ids"])
                f.write(json.dumps({"prompt": prompt}) + "\n")
                print(f"{path} variant {v}: {n} tokens")


if __name__ == "__main__":
    main()
