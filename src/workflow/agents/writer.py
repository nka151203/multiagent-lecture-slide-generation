from src.utils.llm import chat
from typing import Dict, Optional, List, Tuple
import json
from src.utils.parse_llm_response import LLMJsonParser
from dataclasses import asdict
from src.models.context import DocumentContext
from src.models.slide import SlideContent, Slide


class WriterAgent:
    def __init__(self, model: str):
        self.model = model
        self.parser = LLMJsonParser(self.model)

    def _extract_relevant_text(self, context: DocumentContext) -> str:
        full_text = context.text_content.markdown
        return full_text if len(full_text) <= 15000 else full_text[:15000]

    def _build_batch_system_prompt(self) -> str:
        return """\
# ROLE
You are an expert lecture slide writer specializing in engaging,
pedagogically clear slides derived from structured academic material.

# TASK
You will receive a list of slide specifications and the full source material.
Generate content for ALL slides at once in a single response.

# CORE PRINCIPLE
All generated content must satisfy three quality criteria:
- Faithfulness: Each slide must accurately reflect the meaning, tone, and technical
  content of the source material - do not paraphrase into generic textbook language.
- Coverage: Together, all slides should cover the key ideas, arguments, and details
  present in the source material. No important concept should be omitted.
- Coherence: The slides must be internally consistent and logically connected from
  beginning to end - terminology, notation, and narrative flow must remain uniform
  across the entire deck.

# SLIDE HIERARCHY
The slide titles follow a numbered outline structure. Use the title prefix to
determine the role of each slide and write content accordingly:
- Major slide, that has title matches `N.` (e.g. "1. Introduction", "3. Results"):
  Write a high-level overview. Introduce the theme, state the key questions
  or objectives, and briefly preview what the sub-slides will elaborate on.
  Do NOT go into granular detail - save that for the sub-slides.
- Sub-slide, that has title matches `N.M` or `N.M.K` (e.g. "1.1 Background",
  "2.3 Experimental Setup"):
  Write specific, detailed content that expands on exactly one aspect of
  its parent major slide. Assume the audience already saw the parent overview.

# SLIDE CONSTRUCTION RULES
- Follow the language, tone, and style of the source material.
- Stay strictly within the scope of each slide\'s description / goal.
- Write 3 to 6 main bullet points per slide, occasionally using sub-bullets for logical grouping.
- Emphasize logical transitions (cause-and-effect) and coherence. You are allowed to write sentences up to 25 words if it helps maintain a complex concept\'s integrity without fragmenting it.
- Preserve vivid phrasing, examples, or questions when possible.
- Use proper LaTeX for any mathematical expression.

# MATHEMATICS & NOTATION
- Inline mathematical expressions are wrapped in LaTeX delimiters by using $...$
- Correct LaTeX commands are used consistently:
  - Trigonometric functions: $\\sin$, $\\cos$, $\\tan$
  - Greek letters: $\\alpha$, $\\beta$, $\\pi$
  - Fractions: $\\frac{a}{b}$
  - Superscripts: $x^2$, $\\sin^2 x$
  - Subscripts: $x_1$, $a_n$
  - Symbols: $\neq$, $\\leq$, $\\geq$, $\\pm$, $\\infty$
- Plain-text mathematical notation is never used.

# CONTENT FORMAT FOR SLIDE TYPE
- For "content" / "have_table" / "have_formula":
    "content": ["Point 1", "Point 2", "Point 3", ...]
- For "two_sub_contents":
    "content": {"Sub Title 1": ["Point 1", "Point 2", ...], "Sub Title 2": ["Point 1", "Point 2", ...]}
- For "comparison":
    "content": "A markdown table summarising the two comparable entities."

# OUTPUT FORMAT
Return ONLY valid JSON — an array with one object per slide, in the same
order as the input specifications:
[
  {
    "slide_number": 1,
    "content": ["Point 1 supporting the slide title", "Point 2 supporting the slide title", "Point 3 supporting the slide title", "Point 4 (optional)", "Point 5 (optional)"]
  },
  {
    "slide_number": 2,
    "content": ["Point 1 supporting the slide title", "Point 2 supporting the slide title", "Point 3 supporting the slide title", "Point 4 (optional)", "Point 5 (optional)"]
  }
]
"""

    def draft_slides(
        self,
        slide_specs: List[Slide],
        context: DocumentContext,
    ) -> List[SlideContent]:
        """
        Primary path: generate content for ALL slides in one LLM call.

        Parameters
        ----------
        slide_specs : list of Slide specs produced by PlanSpecerAgent.
        context     : DocumentContext carrying the source material.

        Returns
        -------
        List[SlideContent] in the same order as slide_specs.
        """
        text_excerpt = self._extract_relevant_text(context)

        # Extract specialization infor to list of dict
        specs_payload = []
        for i, spec in enumerate(slide_specs, 1):
            d = asdict(spec)
            d["slide_type"] = d["slide_type"].value
            d["slide_number"] = i
            specs_payload.append(d)

        user_prompt = (
            f"SOURCE MATERIAL:\n{text_excerpt}\n\n"
            f"SLIDE SPECIFICATIONS:\n{json.dumps(specs_payload, ensure_ascii=False, indent=2)}"
        )

        raw = chat(
            self.model,[
                {"role": "system", "content": self._build_batch_system_prompt()},
                {"role": "user",   "content": user_prompt},
            ], temperature=0.4, max_tokens=16000
        )

        return self._parse_batch_response(raw, slide_specs)

    def refine_with_feedback_only(
        self,
        items: List[Tuple[int, SlideContent, str]],
    ) -> List[SlideContent]:
        """
        Lightweight refine path: no source document needed.
        Each item is (original_index, current_SlideContent, feedback_str).
        The LLM receives only the current slide content + targeted suggestions
        and returns an edited version — without re-reading the full source text.

        Parameters
        ----------
        items : list of (original_index, SlideContent, feedback_str)

        Returns
        -------
        List[SlideContent] in the same order as items.
        """
        system_prompt = """\
# ROLE
You are an expert slide editor. Your job is to fix specific issues in existing
lecture slides based on reviewer feedback.

# TASK
For each slide provided, apply ONLY the changes described in its `feedback`
field. Do not rewrite the slide from scratch — preserve all correct content
and fix only what the feedback identifies.

# RULES
- Keep all bullet points not mentioned in the feedback unchanged.
- Use proper LaTeX for any mathematical expression ($...$ for inline).
- Each bullet point: 5–20 words.
- Return 3–6 bullet points per slide.
- For "two_sub_contents" slides: content is a dict {"Sub Title": [bullets]}.
- For "comparison" slides: content is a markdown table string.

# OUTPUT FORMAT
Return ONLY a valid JSON array, one object per slide, in the same order as input:
[
  {"slide_number": 1, "content": ["Fixed bullet 1", "Unchanged bullet 2", ...]},
  ...
]
"""

        payload = []
        slide_specs_ordered: List[Slide] = []
        for seq_num, (orig_idx, slide_content, feedback_str) in enumerate(items, 1):
            entry = {
                "slide_number": seq_num,
                "slide_title": slide_content.slide.slide_title,
                "slide_type": slide_content.slide.slide_type.value,
                "current_content": slide_content.content,
                "feedback": feedback_str,
            }
            payload.append(entry)
            slide_specs_ordered.append(slide_content.slide)

        user_prompt = (
            f"SLIDES TO FIX:\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

        raw = chat(
            self.model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=8000,
        )

        return self._parse_batch_response(raw, slide_specs_ordered)

    def _parse_batch_response(
        self,
        raw: str,
        slide_specs: List[Slide],
    ) -> List[SlideContent]:
        """
        Parse the batch JSON array
        -> Map each entry back to its Slide spec.
        Example:
            Input:
                [
                  {"slide_number": 1, "content": ["Point 1", "Point 2", "Point 3"]},
                  {"slide_number": 2, "content": ["Point 1", "Point 2", "Point 3"]}
                ]
            Output:
                [
                  SlideContent(slide=Slide(slide_number=1, slide_title='1. Intro', ...), 
                               content=["Point 1", "Point 2", "Point 3"]),
                  SlideContent(slide=Slide(slide_number=2, slide_title='2. Methods', ...), 
                               content=["Point 1", "Point 2", "Point 3"])
                ]
        """
        data = self.parser.parse(raw, expect_list=True)

        by_number: Dict[int, object] = {}
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    num = item.get("slide_number")
                    if num is not None:
                        by_number[int(num)] = item.get("content", [])

        results: List[SlideContent] = []
        for i, spec in enumerate(slide_specs, 1):
            content = by_number.get(i, [])
            results.append(SlideContent(slide=spec, content=content))
        return results