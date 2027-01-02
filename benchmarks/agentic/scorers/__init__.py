# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from benchmarks.agentic.scorers import coloring, photo_edit

SCORERS = {"coloring_page": coloring.score, "photo_edit": photo_edit.score}
