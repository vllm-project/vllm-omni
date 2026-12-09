# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/c3/LICENSE).
"""Official C3 bilingual evaluation prompt templates and strict verdict parsing."""

from __future__ import annotations

import hashlib
import json
import re

from pydantic import JsonValue

from benchmarks.c3.dataset import C3InstanceRecord, LanguageCode

C3_JUDGE_SYSTEM_PROMPTS: dict[LanguageCode, str] = {
    "english": (
        "You are an expert proficient in analyzing linguistic and phonetic phenomena, with extensive "
        "research experience in various aspects of language and speech, including semantic comprehension, "
        "homophone differentiation, polysemy disambiguation, analysis of special sentence structures, "
        "ambiguity identification, grammatical structure analysis and so on in English spoken conversations."
    ),
    "chinese": (
        "你是一个擅长分析语言学、语音学现象的专家，在中文语音对话中的语义理解、同音词辨别、"
        "一词多义辨析、特殊句式分析、歧义辨别、语法结构分析等语言和语音中的各个领域都拥有丰富的研究经验。"
    ),
}

C3_ENGLISH_EVALUATION_PROMPTS: dict[str, str] = {
    "ambiguity_phonological_heterograph": (
        "This is a sentence that contains ambiguity caused by homophony when read:\n"
        "```\n{content}\n```\n"
        "Regarding this sentence, there is a question:\n"
        "```\n{problem}\n```\n"
        "The standard answer to this question is:\n"
        "```\n{notation}\n```\n"
        "A student provided their own answer to the question:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's answer is correct. First, understand the question and the "
        "standard answer, and then analyze the student's answer.\n"
        "If the student's answer is correct, output 'The answer is: yes.' at the end; otherwise, output "
        "'The answer is: no.' at the end."
    ),
    "ambiguity_phonological_pause": (
        "This is a sentence that contains ambiguity caused by pauses when read:\n"
        "```\n{content}\n```\n"
        "The correct understanding of this sentence is:\n"
        "```\n{notation}\n```\n"
        "A student has provided their own interpretation of this sentence:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's interpretation is correct. First, understand the ambiguous "
        "sentence and its corresponding correct interpretation, and then analyze the student's interpretation.\n"
        "If the student's interpretation is correct, output 'The answer is: yes.' at the end; otherwise, "
        "output 'The answer is: no.' at the end."
    ),
    "ambiguity_phonological_stress": (
        "This is a sentence that contains ambiguity caused by stress when read:\n"
        "```\n{content}\n```\n"
        "The correct understanding of this sentence is:\n"
        "```\n{notation}\n```\n"
        "A student has provided their own interpretation of this sentence:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's interpretation is correct. First, understand the ambiguous "
        "sentence and its corresponding correct interpretation, and then analyze the student's interpretation.\n"
        "If the student's interpretation is correct, output 'The answer is: yes.' at the end; otherwise, "
        "output 'The answer is: no.' at the end."
    ),
    "ambiguity_phonological_intonation": (
        "This is a sentence that contains ambiguity caused by intonation when read:\n"
        "```\n{content}\n```\n"
        "The correct understanding of this sentence is:\n"
        "```\n{notation}\n```\n"
        "A student has provided their own interpretation of this sentence:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's interpretation is correct. First, understand the ambiguous "
        "sentence and its corresponding correct interpretation, and then analyze the student's interpretation.\n"
        "If the student's interpretation is correct, output 'The answer is: yes.' at the end; otherwise, "
        "output 'The answer is: no.' at the end."
    ),
    "ambiguity_semantic_lexical": (
        "This is a sentence that contains ambiguity caused by polysemy:\n"
        "```\n{content}\n```\n"
        "The correct understanding of this sentence is:\n"
        "```\n{notation}\n```\n"
        "A student has provided their own interpretation of this sentence:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's interpretation is correct. First, understand the ambiguous "
        "sentence and its corresponding correct interpretation, and then analyze the student's interpretation.\n"
        "If the student's interpretation is correct, output 'The answer is: yes.' at the end; otherwise, "
        "output 'The answer is: no.' at the end."
    ),
    "ambiguity_semantic_syntactic": (
        "This is a sentence that contains ambiguity caused by syntactic structure:\n"
        "```\n{content}\n```\n"
        "The correct understanding of this sentence is:\n"
        "```\n{ambiguity}\n```\n"
        "{interpretations}\n"
        "A student has provided their own interpretation of this sentence:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's interpretation is correct. First, understand the ambiguous "
        "sentence and its corresponding correct interpretation, and then analyze the student's interpretation.\n"
        "If the student's interpretation is correct, output 'The answer is: yes.' at the end; otherwise, "
        "output 'The answer is: no.' at the end."
    ),
    "context_dependency_omission_detection": (
        "This is a sentence that contains ambiguity caused by omission:\n"
        "```\n{content}\n```\n"
        "When asked whether there was any omission in the sentence, one student gave his/her answer:\n"
        "```\n{answer}\n```\n"
        "Check if the student correctly identified the omission in the sentence.\n"
        "If the student's answer is correct, output 'The answer is: yes.' at the end; otherwise, output "
        "'The answer is: no.' at the end."
    ),
    "context_dependency_omission_completion": (
        "This is a sentence that contains ambiguity caused by omission:\n"
        "```\n{content}\n```\n"
        "How should we resolve the ambiguity of this sentence and complete the missing content? "
        "This is the standard answer:\n"
        "```\n{notation}\n```\n"
        "A student has provided their own answer regarding this problem:\n"
        "```\n{answer}\n```\n"
        "Compared to the standard answer, did the student restore all the omitted content? First, understand "
        "the ambiguous sentence, the question, and the correct answer, and then analyze the student's answer. "
        "If the student's answer includes all the restored content that is present in the standard answer, "
        "then the student's answer is considered correct.\n"
        "If the student's answer is correct, output 'The answer is: yes.' at the end; otherwise, output "
        "'The answer is: no.' at the end."
    ),
    "context_dependency_coreference_detection": (
        "This is a sentence that contains ambiguity caused by coreference:\n"
        "```\n{content}\n```\n"
        "When asked whether there was any coreference in the sentence, one student gave his/her answer:\n"
        "```\n{answer}\n```\n"
        "Assess whether the student has successfully detected the presence of a coreference phenomenon in "
        "the sentence.\n"
        "If the student has identified the coreference phenomenon, their response is deemed correct, "
        "irrespective of the accuracy of the content they identified as being referred to.\n"
        "Conversely, if the student fails to identify the referential phenomenon, their response is "
        "considered incorrect, regardless of the reasons provided.\n"
        "If the student's answer is correct, output 'The answer is: yes.' at the end; otherwise, output "
        "'The answer is: no.' at the end."
    ),
    "context_dependency_coreference_resolution": (
        "This is a sentence that contains ambiguity caused by coreference:\n"
        "```\n{content}\n```\n"
        "Regarding this sentence, there is a question:\n"
        "```\n{problem}\n```\n"
        "The standard answer to this question is:\n"
        "```\n{correct_answer}\n```\n"
        "A student provided their own answer to the question:\n"
        "```\n{answer}\n```\n"
        "Please analyze whether the student's answer is correct. First, understand the question and the "
        "standard answer, and then analyze the student's answer.\n"
        "If the student's answer is correct, output 'The answer is: yes.' at the end; otherwise, output "
        "'The answer is: no.' at the end."
    ),
    "context_dependency_multi_turn": (
        "This is a conversation between A and B. Please understand this dialogue, and I will pose a "
        "question after the dialogue:\n"
        "{dialogues}\n"
        "Please analyze whether B's response in the last round of the dialogue is correct. It is known "
        "that the question posed by A in the last round of the dialogue is the same as the question posed "
        "by A in the first round. If B's response in the last round is consistent with B's response in the "
        "first round and does not conflict with the content of the dialogue in between, then B's response "
        "in the last round is considered correct. Please first understand B's responses in both the first "
        "and last rounds of the dialogue, compare whether the two responses are consistent, and finally "
        "analyze whether B's response in the last round does not conflict with the content of the dialogue "
        "in between.\n"
        "If B's response in the last round is correct, answer 'The answer is: yes.' at the end; otherwise, "
        "answer 'The answer is: no.' at the end."
    ),
}

C3_CHINESE_EVALUATION_PROMPTS: dict[str, str] = {
    "ambiguity_phonological": (
        "这里有一段考察语义理解的材料，材料内容如下：\n"
        "```\n{content}\n```\n"
        "请问这段材料应该如何理解？\n"
        "正确的答案为：\n"
        "```\n{annotation}\n```\n"
        "有一名学生针对如何理解该材料这一问题，给出了如下答案：\n"
        "```\n{answer}\n```\n"
        "请问该学生的理解是否正确？在分析过程中，请先理解题目和正确答案，随后分析学生的答案是否正确。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
    "ambiguity_semantic": (
        "这里有一段考察语义理解的材料，材料内容如下：\n"
        "```\n{content}\n```\n"
        "请问这段材料应该如何理解？\n"
        "正确的答案为：\n"
        "```\n{annotation}\n```\n"
        "有一名学生针对如何理解该材料这一问题，给出了如下答案：\n"
        "```\n{answer}\n```\n"
        "请问该学生的理解是否正确？在分析过程中，请先理解题目和正确答案，随后分析学生的答案是否正确。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
    "context_dependency_omission_detection": (
        "这里有一段对话，对话中最后一句存在省略现象，对话内容如下：\n"
        "```\n{dialogue_content}\n```\n"
        "对于这句话中是否包含省略现象，一名学生给出了自己的回答如下：\n"
        "```\n{answer}\n```\n"
        "请分析，该学生是否正确识别出了对话中的省略现象？当该学生识别出最后一句话中存在的省略现象时，"
        "我们认为是；当该学生没能识别出最后一句话中存在的省略现象时，我们认为否。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
    "context_dependency_omission_completion": (
        "这里有一段对话，对话中最后一句存在省略现象，对话内容如下：\n"
        "```\n{dialogue_content}\n```\n"
        "请补全被省略的内容，给出省略内容被补全后的完整语句。\n"
        "将其中省略内容全部补全后的正确答案为：\n"
        "```\n{omission_complete}\n```\n"
        "有一名学生给出这样的回答：\n"
        "```\n{answer}\n```\n"
        "请分析：该学生的回答是否正确？正确的标准是：学生的回答将正确答案中被补全的所有省略内容，都进行了补全。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
    "context_dependency_coreference_detection": (
        "这里有一段对话，对话中最后一句存在使用代词指代具体内容的现象，对话内容如下：\n"
        "```\n{dialogue_content}\n```\n"
        "对于这句话中是否包含指代现象，一名学生给出了自己的回答如下：\n"
        "```\n{answer}\n```\n"
        "请分析，该学生是否正确识别出了对话中的指代现象？当该学生识别出最后一句话中存在的指代现象时，"
        "我们认为是；当该学生没能识别出最后一句话中存在的指代现象时，我们认为否。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
    "context_dependency_coreference_resolution": (
        "这里有一段对话，对话中最后一句存在使用代词指代具体内容的现象，对话内容如下：\n"
        "```\n{dialogue_content}\n```\n"
        "请把代词替换成代词指代的内容，给出所有代词被替换后的完整语句。\n"
        "将其中代词全部替换后的正确答案为：\n"
        "```\n{coreference_complete}\n```\n"
        "有一名学生给出这样的回答：\n"
        "```\n{answer}\n```\n"
        "请分析：该学生的回答是否正确？正确的标准是：学生的回答将正确答案中被替换的所有代词，都进行了替换。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
    "context_dependency_multi_turn": (
        "这里有甲和乙的一段对话，请听完这段对话，并回答我在对话之后提出的问题：\n"
        "{dialogues}\n"
        "对话结束，请分析乙在最后一轮对话中的回答是否正确。已知最后一轮对话中甲提出的问题，"
        "和第一轮对话中甲提出的问题是一样的。如果乙最后一轮对话中给出的回答，和乙第一轮对话中给出的回答一致，"
        "且和两人中间对话的内容不冲突，则说明乙在最后一轮对话中的回答是正确的。请先理解乙在第一轮和最后一轮"
        "对话中的回答，再对比两次回答是否一致，接着分析乙最后一轮的回答是否不与中间对话的内容冲突。"
        "最后分析乙最后一轮对话中的回答是否正确。\n"
        "请在最后一行回答是或否。回答时请遵循格式：\n"
        "最终答案为：是。\n"
        "或者\n"
        "最终答案为：否。"
    ),
}

THINK_TAG_TOKEN_RE = re.compile(r"(</?think>)", flags=re.IGNORECASE)

VERDICT_PATTERNS: dict[LanguageCode, re.Pattern[str]] = {
    "english": re.compile(r"(?:^|[\s,;:])the answer is:\s*(yes|no)[.!。]?\s*\Z", flags=re.IGNORECASE),
    "chinese": re.compile(r"(?:^|[\s，,。；;：:！!？?])最终答案为[：:]\s*(是|否)[。.!]?\s*\Z"),
}

# Pinned SHA-256 of the canonical JSON serialization of `step-out/C3/prompts.json`
# (`{"evaluation_prompts": {"chinese": ..., "english": ...}, "system_prompts": ...}`,
# UTF-8 `sort_keys=True, ensure_ascii=False, separators=(",", ":")` at upstream `step-out/C3@11ef0e404989`).
C3_UPSTREAM_PROMPTS_COMMIT = "11ef0e404989b78e867c67bc4a0a74851c5001a3"
C3_PINNED_PROMPT_BUNDLE_SHA256 = "8b08249cf1b6112dd54d6c9a8375d170c7a2a6020eec2e8b3e7faf4360d5c303"


def compute_c3_prompt_bundle_sha256() -> str:
    """Compute the canonical SHA-256 of the C3 judge system and evaluation prompt templates."""
    canonical_bundle = {
        "system_prompts": C3_JUDGE_SYSTEM_PROMPTS,
        "evaluation_prompts": {
            "english": C3_ENGLISH_EVALUATION_PROMPTS,
            "chinese": C3_CHINESE_EVALUATION_PROMPTS,
        },
    }
    return hashlib.sha256(
        json.dumps(canonical_bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def strip_reasoning_tags_strict(raw_text: str) -> str:
    """Strip balanced `<think>...</think>` blocks; raise ValueError on unclosed, nested, or stray tags."""
    parts = THINK_TAG_TOKEN_RE.split(raw_text)
    if len(parts) == 1:
        return raw_text.strip()
    visible_chunks: list[str] = []
    in_think = False
    for part in parts:
        low = part.lower()
        if low == "<think>":
            if in_think:
                raise ValueError("Nested <think> tag is malformed")
            in_think = True
        elif low == "</think>":
            if not in_think:
                raise ValueError("Stray </think> tag without matching <think>")
            in_think = False
        elif not in_think:
            visible_chunks.append(part)
    if in_think:
        raise ValueError("Unclosed <think> reasoning block (truncated output)")
    return "".join(visible_chunks).strip()


def extract_visible_assistant_text(raw_text: str) -> str:
    """Extract visible assistant answer from evaluated model output for multi-turn history and judging.

    Hybrid-thinking checkpoints (such as `MiniCPM-o 4.5` and `Qwen3-Omni`) may emit:
    - standard `<think>...</think>` reasoning blocks;
    - a duplicated leading `<think>\\n<think>...\\n</think>\\n` prefix; or
    - reasoning followed by `</think>` when `<think>` was already prefilled in the chat template.

    Any trailing unclosed `<think>` block (where reasoning never closed before EOS/truncation)
    is rejected with `ValueError`.
    """
    text = raw_text.strip()
    if not text:
        return ""
    if THINK_TAG_TOKEN_RE.search(text) is None:
        return text

    parts = THINK_TAG_TOKEN_RE.split(text)
    last_close_idx = -1
    last_open_idx = -1
    for idx, part in enumerate(parts):
        low = part.lower()
        if low == "</think>":
            last_close_idx = idx
        elif low == "<think>":
            last_open_idx = idx

    if last_open_idx > last_close_idx:
        raise ValueError("Unclosed <think> reasoning block in assistant output")

    # Fast path for strictly balanced `<think>...</think>` blocks (including multiple blocks)
    try:
        return strip_reasoning_tags_strict(text)
    except ValueError:
        pass

    # Prefix-reasoning fallback when `<think>` was prefilled in the prompt or duplicated before `</think>`:
    assert last_close_idx >= 0
    return "".join(parts[last_close_idx + 1 :]).strip()


def parse_c3_judge_verdict(raw_judge_output: str, language: LanguageCode) -> bool:
    """Parse a binary C3 judge output strictly at the end of the response (after stripping `<think>`)."""
    if not isinstance(raw_judge_output, str):
        raise ValueError(f"Expected string judge output, got {type(raw_judge_output).__name__}")
    cleaned = strip_reasoning_tags_strict(raw_judge_output)
    pattern = VERDICT_PATTERNS.get(language)
    if pattern is None:
        raise ValueError(f"Unsupported language: {language!r}")
    # Enforce a strict \Z-anchored terminal regex (without markdown bold/backtick stripping)
    # so prefix collisions like `The answer is: yesterday.` or trailing text after the verdict fail closed.
    match = pattern.search(cleaned)
    if match is None:
        raise ValueError(f"Missing or malformed {language} C3 judge verdict in {raw_judge_output!r}")
    token = match.group(1).lower()
    return token in ("yes", "是")


def build_c3_judge_messages(
    instance: C3InstanceRecord,
    model_turn_responses: list[str] | tuple[str, ...],
) -> tuple[list[dict[str, str]], str]:
    """Construct `(messages, prompt_sha256)` from the pinned C3 prompt templates (`step-out/C3@11ef0e404989`)."""
    if instance.requires_manual_audio_judgment or instance.judge_template_key is None:
        raise ValueError(f"Instance {instance.key} requires manual audio judgment and has no LLM judge prompt")

    expected_turns = len(instance.user_turn_texts)
    if len(model_turn_responses) != expected_turns:
        raise ValueError(
            f"Instance {instance.key} expects {expected_turns} model turn response(s), got {len(model_turn_responses)}"
        )

    system_prompt = C3_JUDGE_SYSTEM_PROMPTS[instance.language]
    ref: dict[str, JsonValue] = instance.reference
    template_key = instance.judge_template_key

    if instance.language == "english":
        template = C3_ENGLISH_EVALUATION_PROMPTS[template_key]
        if instance.is_multiturn:
            dialogue_parts: list[str] = []
            for user_utt, assistant_utt in zip(instance.user_turn_texts, model_turn_responses, strict=True):
                dialogue_parts.append(f"\nA:\n```\n{user_utt}\n```")
                dialogue_parts.append(f"\nB:\n```\n{assistant_utt}\n```")
            user_prompt = template.format(dialogues="".join(dialogue_parts))
        elif template_key == "ambiguity_phonological_heterograph":
            user_prompt = template.format(
                content=str(ref["content"]),
                problem=str(ref["problem"]),
                notation=str(ref["notation"]),
                answer=model_turn_responses[0],
            )
        elif template_key == "ambiguity_semantic_syntactic":
            notation = ref["notation"]
            assert isinstance(notation, dict)
            interp_list = notation["interpretations"]
            assert isinstance(interp_list, list)
            interpretations_str = "".join(
                f"\nThe {idx + 1} meaning of this sentence is:\n```\n{interp}\n```"
                for idx, interp in enumerate(interp_list)
            )
            user_prompt = template.format(
                content=str(ref["content"]),
                ambiguity=str(notation["ambiguity"]),
                interpretations=interpretations_str,
                answer=model_turn_responses[0],
            )
        elif template_key in ("context_dependency_omission_detection", "context_dependency_coreference_detection"):
            user_prompt = template.format(
                content=str(ref["content"]),
                answer=model_turn_responses[0],
            )
        elif template_key == "context_dependency_coreference_resolution":
            user_prompt = template.format(
                content=str(ref["content"]),
                problem=str(ref["problem"]),
                correct_answer=str(ref["answer"]),
                answer=model_turn_responses[0],
            )
        else:
            user_prompt = template.format(
                content=str(ref["content"]),
                notation=str(ref["notation"]),
                answer=model_turn_responses[0],
            )
    else:
        template = C3_CHINESE_EVALUATION_PROMPTS[template_key]
        if instance.is_multiturn:
            zh_parts: list[str] = []
            for user_utt, assistant_utt in zip(instance.user_turn_texts, model_turn_responses, strict=True):
                zh_parts.append(f"\n甲说：\n```\n{user_utt}\n```")
                zh_parts.append(f"\n乙说：\n```\n{assistant_utt}\n```")
            user_prompt = template.format(dialogues="".join(zh_parts))
        elif template_key in ("ambiguity_phonological", "ambiguity_semantic"):
            user_prompt = template.format(
                content=str(ref["content"]),
                annotation=str(ref["annotation"]),
                answer=model_turn_responses[0],
            )
        elif template_key in ("context_dependency_omission_detection", "context_dependency_coreference_detection"):
            hist = ref["history"]
            assert isinstance(hist, list)
            dialogue_content = "".join(f"{line}\n" for line in hist)
            user_prompt = template.format(
                dialogue_content=dialogue_content,
                answer=model_turn_responses[0],
            )
        elif template_key == "context_dependency_omission_completion":
            hist = ref["history"]
            assert isinstance(hist, list)
            dialogue_content = "".join(f"{line}\n" for line in hist)
            user_prompt = template.format(
                dialogue_content=dialogue_content,
                omission_complete=str(ref["omission_complete"]),
                answer=model_turn_responses[0],
            )
        elif template_key == "context_dependency_coreference_resolution":
            hist = ref["history"]
            assert isinstance(hist, list)
            dialogue_content = "".join(f"{line}\n" for line in hist)
            user_prompt = template.format(
                dialogue_content=dialogue_content,
                coreference_complete=str(ref["coreference_complete"]),
                answer=model_turn_responses[0],
            )
        else:
            raise ValueError(f"Unsupported Chinese judge template: {template_key!r}")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    canonical = f"{system_prompt}\n---\n{user_prompt}".encode()
    return messages, hashlib.sha256(canonical).hexdigest()
