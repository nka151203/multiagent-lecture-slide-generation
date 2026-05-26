from src.utils.llm import chat
from typing import Dict, Any, List, Optional
import json
import re
from src.utils.parse_llm_response import LLMJsonParser
from src.models.context import DocumentContext
from src.models.slide import Slide, Table, SlideType


class PlanSpecerAgent:

    MAX_FULL_TEXT_LENGTH = 10_000
    MAX_RETRIES = 3

    def __init__(self, model: str):
        self.model = model
        self.parser = LLMJsonParser(self.model)

    @staticmethod
    def outline_md_to_number(outline_md: str) -> str:
        """
        Convert markdown headings (#, ##, ###, …) into numbered format.

        Example:
            # Introduction          -> 1. Introduction
            ## Background           -> 1.1 Background
            ## Motivation           -> 1.2 Motivation
            # Methods               -> 2. Methods
        """
        lines = outline_md.splitlines()
        counters: List[int] = []
        result_lines: List[str] = []

        for line in lines:
            match = re.match(r'^(#+)\s+(.*)', line.strip())
            if not match:
                if line.strip():
                    result_lines.append(line)
                continue

            hashes = match.group(1)
            title = match.group(2)
            depth = len(hashes)

            if depth > len(counters):
                while len(counters) < depth:
                    counters.append(0)
            else:
                counters = counters[:depth]

            counters[-1] += 1
            number_str = ".".join(str(c) for c in counters)
            if depth == 1:
                result_lines.append(f"{number_str}. {title}")
            else:
                result_lines.append(f"{number_str} {title}")

        return "\n".join(result_lines)

    @staticmethod
    def _extract_expected_titles(numbered_outline: str) -> List[str]:
        """
        Return every numbered heading line from the outline as a canonical title.
        Example:
            Input:
                "1. Introduction\n1.1 Background\n1.2 Motivation\n2. Methods"
            Output:
                ["1. Introduction", "1.1 Background", "1.2 Motivation", "2. Methods"]
        """
        titles = []
        for line in numbered_outline.splitlines():
            stripped = line.strip()
            if re.match(r'^\d[\d.]*[\. ]', stripped):
                titles.append(stripped)
        return titles

    @classmethod
    def _find_missing_titles(
        cls, raw_specs: List[Dict], expected_titles: List[str]
    ) -> List[str]:
        """
        Find heading from expected not in spec returns 
        Example:
            expected_titles = ["1. Introduction", "1.1 Background", "1.2 Motivation", "2. Methods"]
            raw_specs = ["1. Introduction", "1.2 Motivation", "1.2.1 Methods"]
            Output: ["1.1 Background", "2. Methods"]
        """
        def prefix_of(title: str) -> str:
            # Get prefix of title: e.g. "1.2.1 Methods" -> "1.2.1"
            m = re.match(r'^([\d.]+)', title.strip())
            return m.group(1).rstrip('.') if m else ''

        # Get prefix list from spec returns: {"1.2.1", "1.2", "1", "2"}
        returned_prefixes = {
            prefix_of(d.get('slide_title', ''))
            for d in raw_specs
            if isinstance(d, dict)
        }
        missing = []
        # Return missing list
        for expected in expected_titles:
            if prefix_of(expected) not in returned_prefixes:
                missing.append(expected)
        return missing

    def _build_prompt(
        self,
        numbered_outline: str,
        full_text: str,
        context: DocumentContext,
    ) -> str:
        schema_example = (
            '{\n'
            '  "slide_title": "<title from the heading, preserving its number prefix>",\n'
            '  "slide_type": "<one of: content, have_table, have_formula, comparison, two_sub_contents>",\n'
            '  "goal": "<1-2 sentence goal describing what this slide should convey>",\n'
            '  "table": {"table_markdown": "<markdown table string>", "table_caption": "<caption>"} or null,\n'
            '  "latex_block_formula": "<LaTeX block formula string>" or null\n'
            '}'
        )

        return f"""
# ROLE
You are a lecture slide specification architect.

# TASK
Given the FULL numbered lecture outline and the source document text, produce a JSON array
of slide specifications — one object per heading line (both major `1.` and sub `1.1`, `1.1.1`, etc.).
Every heading in the outline MUST have exactly ONE corresponding JSON object.

# INPUT
## Full Numbered Outline
{numbered_outline}

## Source Document (truncated)
{full_text}

## Tables extracted from document
{context.tables}

# IMPORTANT CONSTRAINTS
1. `slide_type` must be one of: "content", "have_table", "have_formula", "comparison", "two_sub_contents".
2. Use "have_table" ONLY if the source document contains a table supporting this slide.
   If so, include `table` with the markdown and caption. Otherwise set `table` to null.
   2.1. Prioritize extracting the tables mentioned in the document.
   2.2. Only tables with more than 2 rows and 2 columns. Smaller tables → use "content".
3. Use "have_formula" ONLY if the source document contains a block-level formula for this slide.
   If so, include `latex_block_formula`. Otherwise set it to null.
4. Use "comparison": `goal` must describe the two comparable entities briefly.
5. Use "two_sub_contents": `goal` must describe the two distinct sub-topics shown side by side.
6. Default to "content" when none of the above special types apply.

# CRITICAL
- `slide_title` MUST preserve the numbering prefix EXACTLY as it appears in the outline
  (e.g. "1. Introduction", "1.1 Background", "2.1.3 Survey Design").
- The output array MUST contain one entry for EVERY line in the outline above — no omissions.

# EXAMPLE
[
  {{
    "slide_title": "1. Introduction",
    "slide_type": "content",
    "goal": "Introduce the topic and motivate the study.",
    "table": null,
    "latex_block_formula": null
  }},
  {{
    "slide_title": "1.1 Background",
    "slide_type": "content",
    "goal": "Describe the historical and theoretical background.",
    "table": null,
    "latex_block_formula": null
  }},
  {{
    "slide_title": "2. Methods",
    "slide_type": "have_table",
    "goal": "Summarise the methodology used.",
    "table": {{
      "table_markdown": "| Col1 | Col2 |\\n|------|------|\\n| Val1 | Val2 |",
      "table_caption": "Overview of methods"
    }},
    "latex_block_formula": null
  }}
]

# OUTPUT FORMAT
Return ONLY a valid JSON array. Each element must follow this schema:
[{schema_example}]
"""

    def _truncate_full_text(self, context: DocumentContext) -> str:
        full_text = context.text_content.markdown
        return full_text[:self.MAX_FULL_TEXT_LENGTH] if len(full_text) > self.MAX_FULL_TEXT_LENGTH else full_text


    @staticmethod
    def _dict_to_slide(d: Dict[str, Any]) -> Slide:
        slide_type_str = d.get("slide_type", "content")
        try:
            slide_type = SlideType(slide_type_str)
        except ValueError:
            slide_type = SlideType.CONTENT

        table_data = d.get("table")
        table = None
        if table_data and isinstance(table_data, dict):
            table = Table(
                table_markdown=table_data.get("table_markdown", ""),
                table_caption=table_data.get("table_caption", ""),
            )
        return Slide(
            slide_title=d.get("slide_title", ""),
            slide_type=slide_type,
            goal=d.get("goal", ""),
            table=table,
            latex_block_formula=d.get("latex_block_formula"),
        )

    def specify(self, outline_md: str, context: DocumentContext) -> List[Slide]:
        """
        Convert the full outline into a flat list of Slide specs (one LLM call).
        Retries up to MAX_RETRIES times if:
          - JSON parsing fails, OR
          - Any heading from the outline is missing in the output.
        """

        # Get full text
        full_text = self._truncate_full_text(context)

        # Get numbered outline
        numbered_outline = self.outline_md_to_number(outline_md)
        
        # Get expected titles
        expected_titles = self._extract_expected_titles(numbered_outline)

        print(f"\n[PlanSpecer] Outline has {len(expected_titles)} heading(s) to spec.")

        last_raw_specs: List[Dict] = []

        for attempt in range(1, self.MAX_RETRIES + 1):
            print(f"[PlanSpecer] Attempt {attempt}/{self.MAX_RETRIES} — calling LLM for full outline...")
            prompt = self._build_prompt(numbered_outline, full_text, context)
            raw_content = chat(self.model, [{"role": "user", "content": prompt}], temperature=0.3, max_tokens=16000)

            # Check 1: Is return value a JSON list ?
            ## LLMJsonParse have 3xretry mechanism before return empty list
            try:
                raw_specs = self.parser.parse(raw_content)
            except Exception as e:
                print(f"[PlanSpecer] JSON parse error on attempt {attempt}: {e}")
                if attempt < self.MAX_RETRIES:
                    print("[PlanSpecer] Retrying...")
                continue
            last_raw_specs = raw_specs

            # Check 2: Is return value correct order outline?
            missing = self._find_missing_titles(raw_specs, expected_titles)
            if missing:
                print(
                    f"[PlanSpecer] {len(missing)} heading(s) missing from output "
                    f"(e.g. {missing[:3]}{'...' if len(missing) > 3 else ''})."
                )
                if attempt < self.MAX_RETRIES:
                    print("[PlanSpecer] Retrying...")
                continue
            print(f"[PlanSpecer] All {len(raw_specs)} specs validated successfully.")
            return self._build_slide_list(raw_specs)
        print(
            f"[PlanSpecer] WARNING: reached max retries ({self.MAX_RETRIES}). "
            f"Using last result with {len(last_raw_specs)} spec(s) — may be incomplete."
        )
        return self._build_slide_list(last_raw_specs)

    def _build_slide_list(self, raw_specs: List[Dict]) -> List[Slide]:
        """
        Build slide list from raw specs
        """
        all_specs = [self._dict_to_slide(d) for d in raw_specs]
        for idx, slide in enumerate(all_specs, start=1):
            slide.slide_number = idx
        print(f"[PlanSpecer] Total slide specs: {len(all_specs)}")
        return all_specs
