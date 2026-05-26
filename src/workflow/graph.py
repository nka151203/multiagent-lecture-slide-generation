from langgraph.graph import StateGraph, END
from typing import Dict, Any, List
import re
from src.workflow.state import WorkflowState
from src.workflow.agents.planner import PlannerAgent
from src.workflow.agents.writer import WriterAgent
from src.workflow.agents.writer_reviewer import ReviewerAgent
from src.workflow.agents.writer_refiner import WriterRefinerAgent
from src.workflow.agents.plan_specer import PlanSpecerAgent
from src.models.feedback import WriterReview
from src.models.slide import Slide, SlideType
from src.utils.config import Config


def _outline_md_to_slides(outline_md: str) -> List[Slide]:
    """Convert a markdown outline into a flat list of Slide specs with default values.
    Used when specer_mode=False (ablation: no PlanSpecerAgent).
    Each heading line (# or ##) becomes one Slide with:
      - slide_title: the numbered title produced by PlanSpecerAgent.outline_md_to_number()
      - slide_type:  SlideType.CONTENT
      - goal:        ""
      - table:       None
      - latex_block_formula: None
    """
    numbered = PlanSpecerAgent.outline_md_to_number(outline_md)
    slides: List[Slide] = []
    slide_number = 1
    for line in numbered.splitlines():
        stripped = line.strip()
        if re.match(r'^\d[\d.]*[\. ]', stripped):
            slides.append(Slide(
                slide_title=stripped,
                slide_type=SlideType.CONTENT,
                goal="",
                slide_number=slide_number,
                table=None,
                latex_block_formula=None,
            ))
            slide_number += 1
    return slides


def _print_writer_review(label: str, review: WriterReview) -> None:
    failed = review.failed_slides
    total  = len(review.slide_reviews)
    print(f"\n  {'─'*50}")
    print(f"  {label}:  {total - len(failed)}/{total} slides passed")
    for sr in review.slide_reviews:
        status = "✓" if sr.passed else "✗"
        n_crit  = len(sr.critical_issues)
        n_major = len([i for i in sr.all_issues if i.severity.value == "major"])
        n_min   = len(sr.minor_issues)
        print(f"    {status} Slide {sr.slide_index:>2}: '{sr.slide_title[:35]}'  "
              f"critical={n_crit}  major={n_major}  minor={n_min}")
    print(f"  {'─'*50}")
    print(f"  Decision: {'ACCEPT' if review.passed else 'RETRY'}  "
          f"(critical={review.critical_count}  "
          f"major={review.major_count}  "
          f"minor={review.minor_count})")
    print(f"  {'─'*50}\n")


def create_workflow(specer_mode: bool = True, reviewer_mode: bool = True) -> StateGraph:
    workflow     = StateGraph(WorkflowState)
    planner      = PlannerAgent(Config.LLM_MODEL_NAME)
    writer       = WriterAgent(Config.LLM_MODEL_NAME)
    reviewer     = ReviewerAgent(Config.LLM_MODEL_NAME)
    refiner      = WriterRefinerAgent(Config.LLM_MODEL_NAME)
    plan_specer  = PlanSpecerAgent(Config.LLM_MODEL_NAME)


    def planner_node(state: WorkflowState) -> Dict[str, Any]:
        print(f"\n{'='*60}")
        print(f" Planner — Generating initial outline...")
        print(f"{'='*60}\n")

        plan = planner.create_outline(state["document_context"])

        lecture_title = planner.generate_title(plan["outline"])
        print(f"\nGenerated lecture title: {lecture_title}\n")

        return {
            "lecture_plan":        plan,
            "lecture_title":       lecture_title,
            "current_section_idx": 0,
            "slides":              [],
            "current_iteration":   0,
        }

    def plan_specer_node(state: WorkflowState) -> Dict[str, Any]:
        outline_md = state["lecture_plan"]["outline"]
        if specer_mode:
            print(f"\n{'='*60}")
            print(f" Plan Specer — Specifying slide specs from outline...")
            print(f"{'='*60}\n")
            specs = plan_specer.specify(outline_md, state["document_context"])
        else:
            print(f"\n{'='*60}")
            print(f" Plan Specer — ABLATION MODE (specer_mode=False): converting outline directly to default Slide specs...")
            print(f"{'='*60}\n")
            specs = _outline_md_to_slides(outline_md)
            print(f"[Ablation] Created {len(specs)} default Slide spec(s) from outline (no LLM call).")
        return {"slide_specs": specs}

    def writer_node(state: WorkflowState) -> Dict[str, Any]:
        slide_specs = state.get("slide_specs", [])
        print(f"  Writer — drafting {len(slide_specs)} slide(s) in one batch call...")
        slides = writer.draft_slides(
            slide_specs=slide_specs,
            context=state["document_context"],
        )
        return {
            "slides":              slides,
            "current_section_idx": len(slides),
        }

    async def reviewer_node(state: WorkflowState) -> Dict[str, Any]:
        review = await reviewer.evaluate(
            state["slides"],
            state["document_context"],
            state["lecture_plan"],
            slide_specs=state.get("slide_specs", []),
        )
        write_iter = state.get("current_iteration", 0)
        _print_writer_review(f"Writer Reviewer (iteration {write_iter})", review)

        current_score = (
            review.critical_count,
            review.major_count,
            review.minor_count,
        )
        _raw_best = state.get("best_slides_score", None)
        if _raw_best is None or not hasattr(_raw_best, "__iter__"):
            current_best_score = (float("inf"), float("inf"), float("inf"))
        else:
            current_best_score = tuple(_raw_best)

        if current_score < current_best_score:
            print(
                f"New best slides!  score={current_score} "
                f"(was {current_best_score})"
            )
            return {
                "reviewer_feedback":    review,
                "best_slides":          state["slides"],
                "best_slides_score":    current_score,
                "best_slides_feedback": review,
            }

        return {"reviewer_feedback": review}

    def should_continue(state: WorkflowState) -> str:
        """Level-pass early stopping.
        - Review 1 (iter=0): pass if 0 critical
        - Review 2 (iter=1): pass if 0 critical + 0 major
        - Review 3+ (iter>=2): pass if 0 critical + 0 major + 0 minor
        Stop early on level-pass, or retry up to FEEDBACK_INTERATION_NUMBER times.
        """
        review = state.get("reviewer_feedback")
        if not review:
            return "end"

        current_iter = state.get("current_iteration", 0)
        n_critical = review.critical_count
        n_major    = review.major_count
        n_minor    = review.minor_count

        # Thresholds tighten progressively with each review iteration
        if current_iter == 0:
            level_passed = (n_critical == 0)
        elif current_iter == 1:
            level_passed = (n_critical == 0 and n_major == 0)
        else:  # current_iter >= 2
            level_passed = (n_critical == 0 and n_major == 0 and n_minor == 0)

        if level_passed:
            return "end"

        if current_iter < Config.FEEDBACK_INTERATION_NUMBER:
            return "retry"

        return "end"

    def increment_iteration(state: WorkflowState) -> Dict[str, Any]:
        new_iter = state.get("current_iteration", 0) + 1
        print(f"\n{'='*60}")
        print(f" Writer iteration {new_iter}/{Config.FEEDBACK_INTERATION_NUMBER} — Refining failed slides...")
        print(f"{'='*60}\n")
        return {"current_iteration": new_iter}

    def after_refine(state: WorkflowState) -> str:
        """Decide whether to review again or finalize after a refine step.
        current_iteration was already incremented before the refine, so it equals
        the number of (review + refine) cycles completed so far.
        If that count has reached FEEDBACK_INTERATION_NUMBER, go straight to
        finalize (no redundant final review). Otherwise loop back to reviewer.
        """
        current_iter = state.get("current_iteration", 0)
        if current_iter >= Config.FEEDBACK_INTERATION_NUMBER:
            return "finalize"  # budget exhausted — skip final review
        return "review"        # still have iterations left

    def writer_refiner_node(state: WorkflowState) -> Dict[str, Any]:
        review: WriterReview = state["reviewer_feedback"]

        refined_slides = refiner.refine(
            slides=list(state["slides"]),
            writer_review=review,
        )
        return {"slides": refined_slides}

    def finalize_slides_node(state: WorkflowState) -> Dict[str, Any]:
        best = state.get("best_slides")
        if best:
            n_iter = state.get("current_iteration", 0)
            print(f"\nUsing best slides (tracked across {n_iter} writer iteration(s))")
            return {"slides": best}
        return {}

    workflow.add_node("planner",         planner_node)
    workflow.add_node("plan_specer",     plan_specer_node)
    workflow.add_node("writer",          writer_node)
    workflow.add_node("finalize_slides", finalize_slides_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner",     "plan_specer")
    workflow.add_edge("plan_specer", "writer")

    if reviewer_mode:
        # Full pipeline: writer → reviewer → (retry | end)
        workflow.add_node("reviewer",       reviewer_node)
        workflow.add_node("increment",      increment_iteration)
        workflow.add_node("writer_refiner", writer_refiner_node)

        workflow.add_edge("writer", "reviewer")
        workflow.add_conditional_edges(
            "reviewer",
            should_continue,
            {
                "retry": "increment",
                "end":   "finalize_slides",
            },
        )
        workflow.add_edge("increment", "writer_refiner")
        workflow.add_conditional_edges(
            "writer_refiner",
            after_refine,
            {
                "review":   "reviewer",        # more iterations available
                "finalize": "finalize_slides",  # budget exhausted
            },
        )
    else:
        # Ablation: writer → finalize_slides (skip reviewer entirely)
        print("[Ablation] reviewer_mode=False: skipping reviewer and refiner.")
        workflow.add_edge("writer", "finalize_slides")

    workflow.add_edge("finalize_slides", END)

    return workflow.compile()
