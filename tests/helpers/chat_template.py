# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project


class PromptFormatter:
    def apply_chat_template(self, messages: list[dict[str, object]], **kwargs: object) -> str:
        return repr(messages)
