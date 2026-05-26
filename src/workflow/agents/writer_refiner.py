from typing import List, Tuple
from src.models.slide import SlideContent
from src.models.feedback import WriterReview, SlideReview, Issue
from src.workflow.agents.writer import WriterAgent


def _build_slide_feedback(slide_review: SlideReview) -> str:
    """
    Convert a SlideReview object to string for LLM Refiner

    Example:
    Input: A SlideReview object
        SlideReview(
            slide_index=1,
            slide_title="1. Introduction",
            criteria={
                "faithfulness": CriterionResult([
                    Issue(severity=Severity.CRITICAL,
                            description="Year changed from 2023 to 2024",
                            suggestion="Revert to 2023 as stated in the source"),
                    Issue(severity=Severity.CRITICAL,
                            description="Year changed from 2023 to 2024",
                            suggestion="Revert to 2023 as stated in the source"),
                ]),
                "coverage_and_clarity": CriterionResult(issues=[]),
                "presentation_quality": CriterionResult(issues=[
                    Issue(severity=Severity.MINOR,
                            description="Third content is too long.",
                            suggestion="Rewrite the third content to be more concise"),
                ]),
            }
        )
    Output: String for LLM
        The following issues were found in this slide and must be addressed:
        1. [CRITICAL] Year changed from 2023 to 2024 → Suggestion: Revert to 2023 as stated in the source
        2. [CRITICAL] Year changed from 2023 to 2024 → Suggestion: Revert to 2023 as stated in the source
        3. [MINOR] Third content is too long. → Suggestion: Rewrite the third content to be more concise
    """
    severity_order = {"critical": 0, "major": 1, "minor": 2}
    issues: List[Issue] = sorted(
        slide_review.all_issues,
        key=lambda i: severity_order.get(i.severity.value, 99),
    )
    if not issues:
        return ""

    lines = ["The following issues were found in this slide and must be addressed:"]
    for i, issue in enumerate(issues, 1):
        lines.append(
            f"  {i}. [{issue.severity.value.upper()}] "
            f"{issue.description} → Suggestion: {issue.suggestion}"
        )
    return "\n".join(lines)


class WriterRefinerAgent:
    def __init__(self, model: str):
        self.writer = WriterAgent(model)

    def refine(
        self,
        slides: List[SlideContent],
        writer_review: WriterReview,
    ) -> List[SlideContent]:
        """
        Refine failed slides using only reviewer feedback.
        Builds a compact payload of (slide_index, current_content, feedback)
        for each failed slide and calls `writer.refine_with_feedback_only()`.
        """
        failed_slides: List[SlideReview] = writer_review.failed_slides

        if not failed_slides:
            return slides

        # Map index correspond to slide
        slides_by_index = {i: s for i, s in enumerate(slides, 1)}


        print(
            f"\nWriter Refiner: fixing {len(failed_slides)} failed slide(s): "
            f"{[sr.slide_index for sr in failed_slides]}"
        )

        # Build compact items: (orig_idx, SlideContent, feedback_str)
        items: List[Tuple[int, SlideContent, str]] = []
        for slide_review in failed_slides:
            slide_idx = slide_review.slide_index # Get index slide
            original_slide = slides_by_index.get(slide_idx) # Get orginal slide from index
            if original_slide is None:
                continue

            feedback_str = _build_slide_feedback(slide_review)
            if not feedback_str:
                continue

            print(f"    Queued slide {slide_idx}: '{original_slide.slide.slide_title}'")
            items.append((slide_idx, original_slide, feedback_str))

        if not items:
            return slides

        refined_slides = self.writer.refine_with_feedback_only(items)

        # Update new refined slide to orginal slides list
        for (orig_idx, _, _), refined_slide in zip(items, refined_slides):
            slides_by_index[orig_idx] = refined_slide
        
        # Return sorted list of slides
        return [slides_by_index[i] for i in sorted(slides_by_index.keys())]
