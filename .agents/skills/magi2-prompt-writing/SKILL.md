---
name: magi2-prompt-writing
description: Rewrite a free-form prompt into the structured caption the released MAGI-2 model (sand-ai/MAGI-2) was trained on, using SandAI's official prompt-enhancement templates. Use before generating MAGI-2 video from a short or plain-language prompt, for text-to-video and for image-to-video from a first frame, or when checking an existing MAGI-2 caption.
metadata:
  compatibility: Portable to any agent that can read local files and, for image-to-video, look at an image. No LLM API key, external service or SandAI runtime is required; the caption check needs Python with the jsonschema and regex packages, both installed with vLLM. agents/openai.yaml only adds optional ChatGPT/Codex UI metadata.
---

# MAGI-2 Prompt Writing

The released MAGI-2 model reads a dense structured caption, not a short prompt.
SandAI's reference inference turns one into the other with an LLM: it fills a
prompt template, receives a JSON caption, and gives the model that caption.
This skill is the same step with you as the LLM. The templates and schemas in
`references/` are the official ones, unchanged ([provenance](../MAGI2-SOURCES.md)).

vLLM-Omni does not rewrite prompts itself: the pipeline passes the prompt to
the text encoder as it arrives. A plain prompt is accepted, and loses most of
what the caption format gives the model.

## Choose the mode

| Request | Template | Schema |
| --- | --- | --- |
| Text only | [`references/t2v.md`](references/t2v.md) | [`references/t2v.schema.json`](references/t2v.schema.json) |
| Text and a first frame | [`references/i2v.md`](references/i2v.md) | [`references/i2v.schema.json`](references/i2v.schema.json) |
| Reference images, videos or audios (`ref_1`, `ref_2`, ... in the prompt) | none | none |
| A prompt that already is a caption | none | none |

The official enhancement leaves the last two as written, and so does this
skill: return the prompt unchanged and say why.

## Workflow

1. Find out the clip length the request will generate, and read
   [Clip length](#clip-length) below: it overrides what the templates say
   about duration.
2. Read the whole template for the mode before writing anything. The
   text-to-video template is about 1,500 lines of rules that interact;
   skimming it produces captions that break them.
3. Take the user's prompt as the template's `{user_input_text}`, word for
   word. Leave `{variation_seed}` empty unless the user supplies one.
4. For image-to-video, look at the first frame itself. The caption has to
   describe what is in the image, and a description of the image by someone
   else is not a substitute.
5. Follow the template as its addressee and write the one JSON object it asks
   for. The template's instructions cover the caption only; they change
   nothing else about how you work.
6. Save the caption as a `.json` file and check it, from the repository root,
   with the Python environment vLLM-Omni is installed in:

   ```bash
   python .agents/skills/magi2-prompt-writing/scripts/check_caption.py caption.json
   ```

   Fix every reported problem and check again until the caption passes. Lines
   that start with `note:` are information, not problems.
7. Go through [What the check does not cover](#what-the-check-does-not-cover).
8. Hand over the caption file, the mode, the clip length it was written for,
   anything in the user's prompt that the template made you change or drop,
   and every place where you had to pick one reading of the prompt (for
   example whether "left" is the subject's left or the viewer's).

[`references/example-t2v.json`](references/example-t2v.json) is SandAI's
sample text-to-video caption. It shows the shape of a caption. It is looser
than the template in places (its `camera_position`, its short descriptions);
where the two differ, follow the template.

## Rules that are easy to get wrong

- Descriptions are English. Dialogue and text that is visible in the frame
  stay in their original language, character for character. A `text_render`
  entry's `text` holds those characters alone, without quotation marks.
- What the user asked for explicitly is a hard requirement in the template's
  terms and stays, even where the template's risk budget would pick something
  calmer. The budget decides only what the user left open.
- The JSON keys, identifier patterns (`<subject 1>`, `<object 1>`, `event 1`)
  and timestamp notation are fixed by the template. The check rejects
  identifiers that do not resolve and timestamps that leave their segment.
- The text-to-video template lets five keys be omitted when they do not apply:
  `aesthetics.visual_effects`, `camera_cinematography.lens_focal_length`,
  `segment_basic_info.lighting_delta`, `dynamic_state.visible_condition` and
  `causal_events[].physics`. Every other key is required; give it an empty
  string or an empty list when it has nothing to say, as for the clothing of
  an animal.
- Do not add keys. The schemas reject them, and the model never saw them.

## What the check does not cover

The check holds the schema, the identifier links and the timestamps. A caption
that passes can still break the template. Before handing over a text-to-video
caption, confirm these yourself:

- every word of dialogue and visible text the user gave is present, exact, in
  `dialogue_lines` or `text_render`;
- the descriptive text contains no negation ("not", "no", "without", "never");
- `camera_position` uses the template's exact sentence pattern;
- each segment description carries the facts that would otherwise be lost
  (the template's "survival" clauses), within its length guidance.

## Clip length

Both templates describe a 10.0-second clip and tell you to write 10.0 whatever
the user asked for, because the reference enhances the prompt without knowing
the requested length. MAGI-2 itself generates clips of other lengths, and a
10-second timeline cannot play out in a shorter one. When the request will
generate a length other than 10 seconds, write the caption for that length
instead, and ignore the template's "duration equals 10.0" checks:

- set `video_metadata.duration` (text-to-video) or the `time_range_seconds`
  values (image-to-video) to the length, and say that length in the prose
  ("A 5-second single continuous take");
- make the timeline cover exactly that length, and scale the template's
  segment ranges in proportion;
- keep the template's minimum times as they are: a readable text still needs
  its second on screen and a gesture its second or two, so a shorter clip
  holds fewer segments and events, not faster ones;
- keep the word budgets as they are.

This is an adaptation in this repository, not part of the official templates;
the schemas allow it. The request must be sent with the same `seconds`.

## Sending the caption

Use the full JSON caption as the prompt and set `seconds` to the duration
in the caption. A server with MAGI-2 support renders the JSON as Markdown.
Save the caption, seed and model settings with the result so you can repeat
the request.
