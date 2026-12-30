# MAGI-2 prompt-writing skill provenance

Official model weights are available at [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).

The templates, schemas and example come from the
[SandAI MAGI-2 release](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe).

## License

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

The SandAI materials listed here are subject to the [MAGI Model Community
License Agreement](magi2-prompt-writing/references/LICENSE) and [NOTICE](magi2-prompt-writing/references/NOTICE).
Its use restrictions, Annex 1 (Acceptable Use Policy), and commercial terms
in Sections III and V.2 apply. Commercial use requires written authorization.

## Files

| File in `magi2-prompt-writing/references/` | Upstream file | Relation |
| --- | --- | --- |
| `t2v.md` | `inference/prompt_enhancement/prompts/t2v.md` | Byte-identical |
| `i2v.md` | `inference/prompt_enhancement/prompts/i2v.md` | Byte-identical |
| `example-t2v.json` | `assets/sample_enhanced_t2v.json` | Byte-identical |
| `t2v.schema.json` | `T2V_RESPONSE_SCHEMA` in `inference/prompt_enhancement/pe_schemas.py` | Same schema, written as JSON |
| `i2v.schema.json` | `I2V_RESPONSE_SCHEMA` in `inference/prompt_enhancement/pe_schemas.py` | Same schema, written as JSON |

SHA-256 of the byte-identical files:

```text
7a8dd341e81f108ce5aaa9821a542c50023d0fd1a91f37ad75a8dd4f2bc7bae2  t2v.md
54b50f653edc7d4e32b4ac00af20eb640b269d09d95b35e45699676ef24e57e1  i2v.md
55993cb36b39c4e06e44a211c9c55192ab2f3915cc351933f818cb521311b193  example-t2v.json
```

The templates keep their upstream bytes, trailing whitespace included, so that
a caption written from them here is written from the text the upstream
enhancer sends to its LLM. The repository's whitespace hooks skip them, and
`tests/diffusion/models/magi2/test_magi2_prompt_skill.py` holds the checksums.

`SKILL.md`, `scripts/check_caption.py` and `agents/openai.yaml` are written
for this repository. The agent prepares the caption locally. The skill
does not include an LLM client or require the MAGI-2 inference pipeline.
