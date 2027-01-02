# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang-Omni Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for vLLM-Omni from inclusionAI/LLaDA3.0-Live@978590d, hf/llada_live_tts.
"""Select one Talker label without changing the Thinker's protocol or trace.

A Talker frame consumes at most one instruction label.
Dialect precedes emotion, then delivery style. Keep the first token within a
category because the contract defines no ordering between peers.
"""

DIALECTS = {
    "四川话": "西南官话",
    "粤语": "粤语",
    "上海话": "吴语",
    "湖南话": "长沙话",
    "山东话": "胶辽官话",
    "东北话": "东北官话",
    "陕西话": "中原官话",
    "河北话": "冀鲁官话",
    "安徽话": "江淮官话",
    "闽南语": "闽南语",
}
EMOTIONS = frozenset("喜悦 悲伤 生气 愤怒 懊悔 安慰 委屈 撒娇 恐惧".split())
STYLES = {
    "语速快": "语速非常快",
    "语速慢": "语速非常慢",
    "语调高": "语调高",
    "语调低": "语调低",
    "音量大": "音量大",
    "音量小": "音量小",
}
LABELS = {**DIALECTS, **STYLES}
PRIORITIES = {
    **dict.fromkeys(STYLES.values(), 2),
    **dict.fromkeys(EMOTIONS, 1),
    **dict.fromkeys(DIALECTS.values(), 0),
}


def select_instruct(attributes):
    """Return exactly one canonical label, or an empty instruction."""
    selected, priority = "", 3
    for attribute in attributes or ():
        label = LABELS.get(attribute, attribute)
        if label not in PRIORITIES:
            raise ValueError(f"Unsupported Talker instruction: {attribute!r}")
        rank = PRIORITIES[label]
        if rank < priority:
            selected, priority = label, rank
    return selected
