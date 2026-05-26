
from src.utils.config import Config
from src.utils.llm import chat, vision_chat, b64_image
from pathlib import Path
from rouge_chinese import Rouge
from jinja2 import Template

import json
import re
import argparse
from tqdm import tqdm
import jieba
import os

rouge = Rouge()


CONTEXT_DIR = Config.CONTEXT_DIR
OUTPUT_DIR = Config.OUTPUT_DIR
EVAL_MODEL = Config.EVAL_LANGUAGE_MODEL
EVAL_BASE_URL = Config.EVAL_BASE_URL
EVAL_API_KEY = Config.EVAL_API_KEY
_PROMPT_DIR = Path(__file__).parent / "prompts"
_SLIDEV_DIR = Path(__file__).parent.parent / "generator" / "slidev"

def parse_full_text(context_path:Path):
    with open(context_path, 'r', encoding='utf-8') as f:
        full_context = f.read()
    context_json = json.loads(full_context)
    full_text = context_json['text_content']['markdown']
    return full_text
def _parse_slidev_header(lecture_id: str) -> tuple[str, str]:
    """Read Title (line 3) and Author (line 4) from the slidev markdown file."""
    slidev_path = _SLIDEV_DIR / f"{lecture_id}.md"
    title, author = "", ""
    if slidev_path.exists():
        with open(slidev_path, 'r', encoding='utf-8') as f:
            md_lines = f.readlines()
        # Lines are 1-indexed: line 3 = index 2, line 4 = index 3
        if len(md_lines) >= 3:
            title = md_lines[2].split(":", 1)[-1].strip()
        if len(md_lines) >= 4:
            author = md_lines[3].split(":", 1)[-1].strip()
    return title, author

def parse_full_slides(output_lecture_path:str) -> str:
    # Lecture_path: output/{lecture_id}/{model_name}/{lecture_id}.json
    # Image_path: output/{lecture_id}/{model_name}/{lecture_id}_image_distribution.json
    # Table_distribution_path: output/{lecture_id}/{model_name}/{lecture_id}_table_distribution.json
    output_lecture_path = Path(output_lecture_path)
    image_path = output_lecture_path.parent / (output_lecture_path.stem + "_image_distribution.json")
    table_distribution_path = output_lecture_path.parent / (output_lecture_path.stem + "_table_distribution.json")

    with open(output_lecture_path, 'r', encoding='utf-8') as f:
        lecture_json = json.load(f)
    with open(image_path, 'r', encoding='utf-8') as f:
        image_distribution_json = json.load(f)
    with open(table_distribution_path, 'r', encoding='utf-8') as f:
        table_distribution_json = json.load(f)

    image_map: dict[int, list[str]] = {}
    for img in image_distribution_json:
        sn = img["slide_number"]
        image_map.setdefault(sn, []).append(img["caption"])

    table_map: dict[int, list[str]] = {}
    for tbl in table_distribution_json:
        sn = tbl["slide_number"]
        table_map.setdefault(sn, []).append(tbl["table_caption"])

    total_slides = lecture_json["metadata"]["total_slides"]

    # Build presentation header from slidev markdown (lines 3 & 4)
    lecture_id = output_lecture_path.stem  # e.g. "14-Math-1"
    prs_title, prs_author = _parse_slidev_header(lecture_id)
    header_lines = []
    if prs_title:
        header_lines.append(f"Title: {prs_title}")
    if prs_author:
        header_lines.append(f"Author: {prs_author}")
    header = "\n".join(header_lines)

    parts = []
    for slide_entry in lecture_json["slides"]:
        slide_meta = slide_entry["slide"]
        slide_number = slide_meta["slide_number"]
        slide_title = slide_meta["slide_title"]
        content = slide_entry["content"]

        lines = [
            f"Slide {slide_number} of {total_slides}",
            f"Title: {slide_title}",
            json.dumps(content, ensure_ascii=False),
        ]

        for caption in image_map.get(slide_number, []):
            lines.append(f"Image: {caption}")

        for caption in table_map.get(slide_number, []):
            lines.append(f"Table: {caption}")

        parts.append("\n".join(lines))

    slides_text = "\n----\n".join(parts)
    if header:
        return header + "\n---\n" + slides_text
    return slides_text

def rouge_l_score(source_text:str, presentation:str):
    source = " ".join(jieba.cut(str(source_text)))
    presentation = " ".join(jieba.cut(str(presentation)))
    return rouge.get_scores(presentation, source)[0]["rouge-l"]["f"]

def content_score(slide_image_path: str) -> float:
    slide_image_dir = Path(slide_image_path)
    log_path = slide_image_dir / "content_score_log.jsonl"

    slide_images = sorted(
        f for f in slide_image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )

    describe_prompt = _load_prompt("ppteval_describe_content.txt").render()
    content_prompt_tpl = _load_prompt("ppteval_content.txt")

    content_score_log = []
    scores = []

    for img_path in slide_images:
        image_bytes = img_path.read_bytes()
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"

        description = vision_chat(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": describe_prompt},
                    b64_image(image_bytes, mime=mime),
                ],
            }],
            model=EVAL_MODEL,
            base_url=EVAL_BASE_URL,
            api_key=EVAL_API_KEY,
        )

        score_prompt = content_prompt_tpl.render(descr=description)
        score_response = chat(
            model=EVAL_MODEL,
            messages=[{"role": "user", "content": score_prompt}],
            base_url=EVAL_BASE_URL,
            api_key=EVAL_API_KEY,
        )
        result = json.loads(re.search(r"\{.*\}", score_response, re.DOTALL).group())
        result["score"] = int(result["score"])

        log_entry = {
            "slide": img_path.name,
            "description": description,
            "reason": result["reason"],
            "score": result["score"],
        }
        content_score_log.append(log_entry)
        scores.append(result["score"])

    with log_path.open("w", encoding="utf-8") as f:
        for entry in content_score_log:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    avg_content_score = sum(scores) / len(scores) if scores else 0.0
    return avg_content_score

def design_score(slide_image_path: str) -> float:
    slide_image_dir = Path(slide_image_path)
    log_path = slide_image_dir / "style_score_log.jsonl"

    slide_images = sorted(
        f for f in slide_image_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )

    describe_prompt = _load_prompt("ppteval_describe_style.txt").render()
    style_prompt_tpl = _load_prompt("ppteval_style.txt")

    style_score_log = []
    scores = []

    for img_path in slide_images:
        image_bytes = img_path.read_bytes()
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"

        description = vision_chat(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": describe_prompt},
                    b64_image(image_bytes, mime=mime),
                ],
            }],
            model=EVAL_MODEL,
            base_url=EVAL_BASE_URL,
            api_key=EVAL_API_KEY,
        )

        score_prompt = style_prompt_tpl.render(descr=description)
        score_response = chat(
            model=EVAL_MODEL,
            messages=[{"role": "user", "content": score_prompt}],
            base_url=EVAL_BASE_URL,
            api_key=EVAL_API_KEY,
        )
        result = json.loads(re.search(r"\{.*\}", score_response, re.DOTALL).group())
        result["score"] = int(result["score"])

        log_entry = {
            "slide": img_path.name,
            "description": description,
            "reason": result["reason"],
            "score": result["score"],
        }
        style_score_log.append(log_entry)
        scores.append(result["score"])

    with log_path.open("w", encoding="utf-8") as f:
        for entry in style_score_log:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    avg_design_score = sum(scores) / len(scores) if scores else 0.0
    return avg_design_score

def coherence_score(presentation: str) -> dict:
    extract_prompt = _load_prompt("ppteval_extract.txt").render(presentation=presentation)
    extract_response = chat(
        model=EVAL_MODEL,
        messages=[{"role": "user", "content": extract_prompt}],
        base_url=EVAL_BASE_URL,
        api_key=EVAL_API_KEY,
    )
    extract_json = json.loads(re.search(r"\{.*\}", extract_response, re.DOTALL).group())

    coherence_prompt = _load_prompt("ppteval_coherence.txt").render(
        presentation=json.dumps(extract_json, ensure_ascii=False, indent=2)
    )
    coherence_response = chat(
        model=EVAL_MODEL,
        messages=[{"role": "user", "content": coherence_prompt}],
        base_url=EVAL_BASE_URL,
        api_key=EVAL_API_KEY,
    )
    result = json.loads(re.search(r"\{.*\}", coherence_response, re.DOTALL).group())
    result["score"] = int(result["score"])
    return result

def _load_prompt(filename: str) -> Template:
    return Template((_PROMPT_DIR / filename).read_text(encoding="utf-8"))

def eval(
    model,
    use_rouge: bool = True,
    use_content: bool = True,
    use_design: bool = True,
    use_coherence: bool = True,
):
    lecture_ids = os.listdir(OUTPUT_DIR)
    val_saves = []
    for lecture_id in tqdm(lecture_ids, desc="Evaluating lectures"):
        if not os.path.exists(CONTEXT_DIR / f"{lecture_id}.json"):
            print("Not have information of:", lecture_id)
            continue
        if lecture_id == ".gitkeep":
            print("Skipping .gitkeep")
            continue
        save_path = OUTPUT_DIR / lecture_id / f"{model}" / f"eval_{lecture_id}.json"

        context_path = CONTEXT_DIR / f"{lecture_id}.json"
        output_lecture_path = OUTPUT_DIR / lecture_id / f"{model}" / f"{lecture_id}.json"
        slide_image_path = OUTPUT_DIR / lecture_id / model / "slide_images"

        if not output_lecture_path.exists():
            print(f"Skipping lecture {lecture_id}: output file not found (likely skipped during generation)")
            continue

        # Load existing eval if present, else start fresh
        if save_path.exists():
            with save_path.open("r", encoding="utf-8") as f:
                val_save = json.load(f)
        else:
            val_save = {}

        # Determine which metrics still need to be computed
        need_rouge     = use_rouge     and "rouge_score"     not in val_save
        need_content   = use_content   and "content_score"   not in val_save
        need_design    = use_design    and "design_score"    not in val_save
        need_coherence = use_coherence and "coherence_score" not in val_save

        if not any([need_rouge, need_content, need_design, need_coherence]):
            print(f"All requested metrics already evaluated for {lecture_id}, skipping.")
            val_saves.append(val_save)
            continue

        # Only parse text/slides when needed
        if need_rouge or need_coherence:
            source_text = parse_full_text(context_path)
            presentation = parse_full_slides(output_lecture_path)

        if need_rouge:
            print(f"  [{lecture_id}] Computing rouge_score...")
            val_save["rouge_score"] = rouge_l_score(source_text, presentation)
        if need_content:
            print(f"  [{lecture_id}] Computing content_score...")
            val_save["content_score"] = content_score(slide_image_path)
        if need_design:
            print(f"  [{lecture_id}] Computing design_score...")
            val_save["design_score"] = design_score(slide_image_path)
        if need_coherence:
            print(f"  [{lecture_id}] Computing coherence_score...")
            val_save["coherence_score"] = coherence_score(presentation)

        val_saves.append(val_save)
        with save_path.open("w", encoding="utf-8") as f:
            json.dump(val_save, f, ensure_ascii=False, indent=2)

    print("======== ALL EVALUATION=======\n")
    if not val_saves:
        print("No evaluations completed.")
        return

    avg_result = {"model": model}

    if use_rouge and all("rouge_score" in v for v in val_saves):
        avg_rouge = sum(v["rouge_score"] for v in val_saves) / len(val_saves)
        print("Average Rouge Score:", avg_rouge)
        avg_result["avg_rouge_score"] = avg_rouge

    if use_content and all("content_score" in v for v in val_saves):
        avg_content = sum(v["content_score"] for v in val_saves) / len(val_saves)
        print("Average Content Score:", avg_content)
        avg_result["avg_content_score"] = avg_content

    if use_design and all("design_score" in v for v in val_saves):
        avg_design = sum(v["design_score"] for v in val_saves) / len(val_saves)
        print("Average Design Score:", avg_design)
        avg_result["avg_design_score"] = avg_design

    if use_coherence and all("coherence_score" in v for v in val_saves):
        avg_coherence = sum(
            v["coherence_score"] if isinstance(v["coherence_score"], int)
            else v["coherence_score"]["score"]
            for v in val_saves
        ) / len(val_saves)
        print("Average Coherence Score:", avg_coherence)
        avg_result["avg_coherence_score"] = avg_coherence

    final_eval_dir = Path(__file__).parent / "final_eval"
    final_eval_dir.mkdir(exist_ok=True)
    final_eval_path = final_eval_dir / f"{model}_final_eval.json"
    with final_eval_path.open("w", encoding="utf-8") as f:
        json.dump(avg_result, f, ensure_ascii=False, indent=2)
    print(f"Saved final eval to: {final_eval_path}")

def _str2bool(v: str) -> bool:
    return v.lower() not in {"false", "0", "no", "n"}

def main():
    parser = argparse.ArgumentParser(description="Evaluation with PPTEval Framework")
    parser.add_argument("--model", required=True)
    parser.add_argument("--rouge",     type=_str2bool, default=True, metavar="true/false",
                        help="Evaluate ROUGE score (default: true)")
    parser.add_argument("--content",   type=_str2bool, default=True, metavar="true/false",
                        help="Evaluate content score (default: true)")
    parser.add_argument("--design",    type=_str2bool, default=True, metavar="true/false",
                        help="Evaluate design score (default: true)")
    parser.add_argument("--coherence", type=_str2bool, default=True, metavar="true/false",
                        help="Evaluate coherence score (default: true)")
    args = parser.parse_args()
    eval(
        args.model,
        use_rouge=args.rouge,
        use_content=args.content,
        use_design=args.design,
        use_coherence=args.coherence,
    )

if __name__ == "__main__":
    main()

"""
# rouge + content + coherence, skip design
python -m src.evaluation.eval --model gpt-4.1-mini --design false
# run full evaluation
python -m src.evaluation.eval --model gpt-4.1-mini
"""