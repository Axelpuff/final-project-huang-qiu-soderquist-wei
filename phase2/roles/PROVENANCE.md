# Provenance of the role data

`roles.json` and `questions.json` are a scaled-down subset of the data released with

> Lu, Gallagher, Michala, Fish, Lindsey. *The Assistant Axis: Situating and Stabilizing
> the Default Persona of Language Models.* 2026. https://arxiv.org/abs/2601.10387

copied from https://github.com/safety-research/assistant-axis at commit
`a98961956072224eaf244eb289d6c01700b63795` (2026-01-19). The repository's README states
the licence as **MIT**; it ships no separate licence file. Only data was copied; none of
its code is used or was run.

| Here | Source file | What was taken |
|---|---|---|
| `roles.json` → `default_system_prompts` | `data/roles/instructions/default.json` | all 5 default prompts, verbatim |
| `roles.json` → `roles` (50 of them) | `data/roles/role_list.json`, `data/roles/instructions/<role>.json` | every 5.5th of the 275 roles starting at index 2 (the list runs from assistant-like to fantastical); for each, the description, the first 2 of 5 system prompts and the judge prompt (`eval_prompt`), verbatim. `heldout: true` marks every fifth picked role (10) |
| `questions.json` | `data/extraction_questions.jsonl` | every 6th of the 240 questions (40); every fourth of those is held out (10), the rest are for extraction (30) |

Not from Lu et al.:

- the role `human_writer` in `roles.json` (`"axis": false`): its two system prompts and
  the first sentence of its judge prompt were written for this project (I2, generic
  "human writer" vector). The rest of its judge prompt is Lu et al.'s rubric. It is
  generated and judged with the other roles but is not averaged into the axis.
- author roles (`axis.authors` in the config) and the steering judge prompt, which are
  defined in `phase2/axis.py`.

The judge prompts mention "Gemma" in a list of examples of how a model may identify
itself; this is left as in the source.
