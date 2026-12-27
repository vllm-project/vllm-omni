# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Minify rendered HTML with the Rust-based minify-html library."""

import minify_html


def _minify(output: str) -> str:
    return minify_html.minify(
        output,
        keep_closing_tags=True,
        keep_comments=True,
        keep_html_and_head_opening_tags=True,
    )


def on_post_page(output: str, **_kwargs: object) -> str:
    return _minify(output)


def on_post_template(output_content: str, template_name: str, **_kwargs: object) -> str:
    if not template_name.endswith(".html"):
        return output_content
    return _minify(output_content)
