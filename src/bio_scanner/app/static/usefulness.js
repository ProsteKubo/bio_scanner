"use strict";

// The server owns the review rules. This view only explains its measured result.
window.BioUsefulness = (() => {
  function node(tag, text, className) {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = text;
    if (className) item.className = className;
    return item;
  }

  function card(assessment, title, inspect) {
    const view = node("section", undefined, "usefulness-card");
    view.dataset.group = assessment.group;
    view.append(node("p", title, "muted"), node("h3", assessment.label), node("p", assessment.reason));
    const selected = assessment.candidate;
    if (selected) {
      view.append(node("p", selected.label, "usefulness-crop"));
      const facts = node("ul", undefined, "usefulness-facts");
      facts.append(node("li", selected.source_measured
        ? `Original detail: ${(100 * (selected.source_support || 0)).toFixed(1)}% of the crop has strong repeated texture.`
        : "Original detail: not measured for this candidate."));
      if (selected.width_px != null && selected.height_px != null) {
        facts.append(node("li", `Source pad: ${Math.round(selected.width_px)} × ${Math.round(selected.height_px)} pixels.`));
      }
      facts.append(node("li", selected.score != null
        ? `Quality: NFIQ 2 ${selected.score}/100 · ${selected.score_method || "saved score"}.`
        : "Quality: no eligible numeric score."));
      facts.append(node("li", selected.location === "outlined"
        ? "Location: the crop follows a detected outline." : "Location: the finger outline is unverified."));
      view.append(facts);
      if (inspect) {
        const button = node("button", assessment.group === "review_first" || assessment.group === "possible_detail"
          ? "Inspect this crop" : "Inspect the candidate");
        button.type = "button";
        button.addEventListener("click", () => inspect(selected));
        view.append(button);
      }
    }
    return view;
  }

  return {card};
})();
