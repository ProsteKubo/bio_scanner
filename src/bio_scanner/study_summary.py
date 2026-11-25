"""Use e-INFRA CZ to organize a conclusion from aggregate scanner measurements."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

from .synthetic_vision import api_request, load_key


MODELS = ("gemma4", "qwen3.8-flash-next")
SECTIONS = {
    "hands": "Hand detection and orientation",
    "ridges": "Fingertip ridge detail",
    "conditions": "Capture conditions",
    "limits": "Quality and identification",
}
@dataclass(frozen=True)
class Fact:
    key: str
    section: str
    sentence: str
    required: bool = False
    highlight: str | None = None


def facts_from_reports(root: Path) -> list[Fact]:
    def report(name: str) -> dict:
        return json.loads((root / f"{name}.json").read_text())

    benchmark = report("benchmark")
    datasets = benchmark["datasets"]
    ordinary = datasets["open-images"]["balanced"]["holdout"]["summary"]
    controlled = report("11k-hands-full")["summary"]["holdout"]
    variants = datasets["variants"]["balanced"]["holdout"]["groups"]
    showcase = report("dataset-showcase")
    selected = Counter(row["kind"] for row in showcase["selected"])
    nfiq = report("nfiq2-audit")["groups"]
    medal = nfiq["Medal · selected fingertip · lighting corrected"]
    optical = nfiq["Optical scans · original"]
    contactless = nfiq["Contactless reference crops · unenhanced"]
    corrected = nfiq["Contactless reference crops · lighting corrected"]
    nonfinger = nfiq["Medal · nonfinger controls · unenhanced"]
    hagrid = report("hagrid-v2-audit")["cohorts"]
    lighting = report("lighting-audit")["summary"]["deep_shadow"]
    landmarks = report("fingertip-benchmark")["datasets"]["coco-hand"]["summary"]
    original = variants["original"]
    blurred = variants["blur 4"]
    jpeg = variants["jpeg 20"]
    return [
        Fact("open-images", "hands", "Balanced detection on the held-out Open Images sample matched "
             f"{ordinary['matched']} of {ordinary['matched'] + ordinary['missed']} annotated hands "
             f"({ordinary['recall']:.1%} recall) across {ordinary['images']} photos. "
             f"Of the predicted boxes, {ordinary['precision']:.1%} matched an annotation at IoU ≥ {benchmark['box_iou']}.",
             required=True, highlight=f"Open Images hand recall · {ordinary['recall']:.1%} "
             f"({ordinary['matched']}/{ordinary['matched'] + ordinary['missed']} annotated hands)"),
        Fact("controlled-hands", "hands", f"On {controlled['images']:,} held-out 11k Hands images "
             f"from {controlled['subjects']} subjects, the scanner found a hand in {controlled['images_with_detection']:,}. "
             f"Left/right and palm/back were correct on {controlled['side_accuracy']:.1%} and "
             f"{controlled['surface_accuracy']:.1%} of all held-out images.", True),
        Fact("tip-localization", "hands", f"On {landmarks['localized_tip_references']} paired COCO fingertip references, "
             f"median position error fell from {landmarks['median_paired_raw_tip_error_px']:.2f} to "
             f"{landmarks['median_localized_tip_error_px']:.2f} source pixels after contour refinement."),
        Fact("showcase", "ridges", f"The showcase screen covered {showcase['screened']:,} indexed images and controls "
             f"across {len(showcase['datasets'])} local datasets, then reviewed {showcase['reviewed']} candidates. "
             f"The strict showcase retained {selected['photo']} scene photo{'s' if selected['photo'] != 1 else ''}.", True),
        Fact("medal", "ridges", f"The selected scene fingertip on the medal photo returned an experimental "
             f"NFIQ 2 score of {medal['median']:g}/100 after lighting correction.", required=True,
             highlight=f"{selected['photo']} scene photo{'s' if selected['photo'] != 1 else ''} passed the showcase "
             f"screen · Medal fingertip {medal['median']:g}/100 (experimental NFIQ 2)"),
        Fact("hagrid", "ridges", f"On HaGRID, experimental scores were returned for "
             f"{hagrid['large hand']['images_with_nfiq_score']} of {hagrid['large hand']['images']} held-out photos "
             f"with the largest annotated hands and {hagrid['representative']['images_with_nfiq_score']} of "
             f"{hagrid['representative']['images']} representative photos. "
             f"The median hand box short sides were {hagrid['large hand']['median_hand_box_short_side_px']:g} "
             f"and {hagrid['representative']['median_hand_box_short_side_px']:g} source pixels, respectively."),
        Fact("blur", "conditions", f"In the paired 11k Hands experiment, the scanner marked a hand region ready for "
             f"crop review on {original['images_with_ready_region']} of {original['images']} originals and "
             f"{blurred['images_with_ready_region']} of {blurred['images']} photos with 4 px Gaussian blur.", True),
        Fact("lighting", "conditions", f"On the same {contactless['inputs']} controlled contactless crops, "
             f"NFIQ 2 returned scores for {contactless['scored']} original crops and "
             f"{corrected['scored']} after lighting correction.", required=True,
             highlight=f"Controlled contactless crops scored by NFIQ 2 · "
             f"{contactless['scored']}/{contactless['inputs']} before lighting correction, "
             f"{corrected['scored']}/{corrected['inputs']} after"),
        Fact("occlusion", "conditions", f"On matched COCO hands, {landmarks['crops_for_annotated_occlusions']} of "
             f"{landmarks['annotated_occluded_tips']} annotated occluded fingertips passed the fingerprint export checks.", True),
        Fact("shadow", "conditions", f"Under simulated deep shadow, {lighting['raw']['matching_windows']} of "
             f"{lighting['raw']['windows']} windows matched the clear reference on the source image and "
             f"{lighting['lighting_stack']['matching_windows']} after the lighting stack."),
        Fact("jpeg", "conditions", f"At JPEG quality 20, {jpeg['images_with_ready_region']} "
             f"of {jpeg['images']} photos had a hand region ready for crop review."),
        Fact("physical-scale", "limits", "The scanner measures physical pixels per millimeter from a known reference in the same plane. "
             "Without calibration, the photo scoring path can normalize the observed ridge spacing using an assumed pitch.", True),
        Fact("reference-nfiq", "limits", f"All {optical['scored']} of {optical['inputs']} optical scans scored, with median "
             f"{optical['median']:g}/100. NFIQ 2 is calibrated on 500 PPI contact fingerprints. "
             "Scores on ordinary photos are experimental.", True),
        Fact("nonfinger", "limits", f"NFIQ 2 also scored {nonfinger['scored']} of {nonfinger['inputs']} unenhanced "
             "nonfinger control crops. A fingerprint crop also needs evidence of ridge texture on the finger.", True),
        Fact("identity", "limits", "The current results measure detection, crop readiness and ridge evidence. "
             "Identification accuracy and a validated operating threshold still require reference matching and evaluation.", True),
    ]


def build_summary(plan: dict, facts: list[Fact], model: str) -> dict:
    """Render only approved sentence IDs, preserving the measured text verbatim."""
    if not isinstance(plan, dict) or set(plan) != {"sections"}:
        raise ValueError("The model did not return a summary plan.")
    groups = plan["sections"]
    if not isinstance(groups, dict) or set(groups) != set(SECTIONS):
        raise ValueError("The model omitted a summary topic.")
    available = {fact.key: fact for fact in facts}
    sections = []
    highlights = []
    for name, chosen in groups.items():
        required = {fact.key for fact in facts if fact.section == name and fact.required}
        if (not isinstance(chosen, list) or not 1 <= len(chosen) <= 4
                or any(not isinstance(key, str) for key in chosen) or len(set(chosen)) != len(chosen)
                or not required.issubset(chosen)
                or any(key not in available or available[key].section != name for key in chosen)):
            raise ValueError(f"The model returned an invalid selection for {name}.")
        sections.append({"title": SECTIONS[name], "facts": [available[key].sentence for key in chosen]})
        highlights.extend(available[key].highlight for key in chosen if available[key].highlight)
    return {"provider": "e-INFRA CZ", "model": model, "highlights": highlights,
            "sections": sections}


def generate(facts: list[Fact], model: str, key: str) -> dict:
    prompt = {
        "task": "Organize the evidence for a short conclusion about extracting hand biometrics from ordinary photos.",
        "sections": SECTIONS,
        "output_shape": {"sections": {name: ["fact-key"] for name in SECTIONS}},
        "evidence": [asdict(fact) for fact in facts],
        "rules": [
            "Return JSON only with sections (object mapping each topic to an ordered list of fact keys).",
            "Include all four topics, include all required facts in their own topics, and choose up to four facts per topic.",
            "Use optional facts when they give useful context for a general reader. Keep the result concise and use each fact once.",
            "Return only keys already provided. Do not write any new assertions, values or prose.",
        ],
    }
    response = api_request("chat/completions", key, {"model": model, "temperature": 0, "max_tokens": 1024,
                                                    "messages": [{"role": "user", "content": json.dumps(prompt)}]})
    content = response["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("The model did not return text.")
    if content.strip().startswith("```"):
        content = "\n".join(content.strip().splitlines()[1:-1])
    return build_summary(json.loads(content), facts, model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("src/bio_scanner/static/study-summary.json"))
    parser.add_argument("--model", default=MODELS[0], choices=MODELS)
    args = parser.parse_args()
    try:
        facts = facts_from_reports(args.results)
        key = load_key()
        summary = generate(facts, args.model, key)
    except HTTPError as exc:
        parser.exit(1, f"e-INFRA summary request failed with HTTP {exc.code}.\n")
    except (OSError, URLError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f"Could not generate the study summary ({type(exc).__name__}).\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(args.output)
    print(f"Saved {len(summary['sections'])} evidence sections organized by {args.model}.")


if __name__ == "__main__":
    main()
