"use strict";

// Collection review is independent of the single-photo inspector.
const collectionPanel = document.getElementById("collection-review");
const collectionButton = document.getElementById("rank-collection");
const collectionStop = document.getElementById("cancel-collection");
const collectionStatus = document.getElementById("collection-status");
const collectionResults = document.getElementById("collection-results");
const collectionCsv = document.getElementById("collection-csv");
const collectionLimit = document.getElementById("collection-limit");
let collectionContext;
let collectionTimer;
let collectionRequest = 0;

function collectionNode(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function renderCollection(data) {
  const running = data.state === "running";
  collectionButton.disabled = running || !data.total;
  collectionStop.hidden = !running;
  collectionCsv.hidden = !data.csv_available;
  const messages = {
    idle: "Nothing runs until you press the button. Full analysis can take a few minutes.",
    saved: "Saved analysis: inspect the order below, or run a fresh analysis with the button.",
    running: `Analyzing originals: ${data.completed}/${data.total} finished. The order updates as photos finish.`,
    complete: "Finished. Review groups come first, then quality score. Promising unscored detail remains ahead of weak scored crops.",
    cancelled: "Stopped. Results from finished photos remain below.",
    failed: data.error || "Some photos could not finish. Completed results remain below.",
  };
  collectionStatus.textContent = data.total ? messages[data.state] : "No photos match this filter.";
  if (data.outdated_results) collectionStatus.textContent += " Saved results use earlier source-validation rules; reanalyze to update them.";
  collectionLimit.disabled = running;
  collectionResults.replaceChildren();
  for (const item of data.items) {
    const row = collectionNode("li");
    const content = collectionNode("div", undefined, "collection-item");
    const thumbnail = collectionNode("img");
    thumbnail.src = item.image_url;
    thumbnail.alt = item.filename;
    thumbnail.loading = "lazy";
    const imageFrame = collectionNode("div", undefined, "collection-image");
    imageFrame.append(thumbnail);
    if (item.image && item.source_polygon) {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", `0 0 ${item.image.width} ${item.image.height}`);
      svg.setAttribute("aria-label", "Crop used for this score");
      const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
      polygon.setAttribute("points", item.source_polygon.map(([x, y]) => `${x},${y}`).join(" "));
      svg.append(polygon);
      imageFrame.append(svg);
    }
    const details = collectionNode("div");
    const tier = item.usefulness?.label || (item.score == null ? "No quality score"
      : item.ridges_detected ? "Source ridges detected" : "Scored, weak source ridge support");
    content.dataset.group = item.usefulness?.group || "";
    details.append(collectionNode("strong", item.filename),
      collectionNode("p", `${tier}${item.score == null ? "" : ` · NFIQ 2 ${item.score}/100`}`));
    if (item.usefulness?.reason) details.append(collectionNode("p", item.usefulness.reason, "muted"));
    if (item.ridge_support != null && item.usefulness?.candidate?.source_measured !== false) {
      details.append(collectionNode("p", `${(100 * item.ridge_support).toFixed(1)}% of the crop has corroborated texture.`, "muted"));
    }
    if (item.usefulness?.legacy) details.append(collectionNode("p", "Saved analysis used earlier source-validation rules. Reanalyze for current results.", "muted"));
    details.append(collectionNode("p", item.note, "muted"));
    const link = collectionNode("a", "Inspect this photo");
    link.href = item.inspect_url;
    details.append(link);
    content.append(imageFrame, details);
    row.append(content);
    collectionResults.append(row);
  }
  if (running && collectionPanel.open) collectionTimer = setTimeout(() => collectionAction("GET"), 1500);
}

function collectionQuery() {
  return new URLSearchParams({dataset: collectionContext.dataset, filter: collectionContext.filter,
    limit: collectionLimit.value || "0"});
}

function collectionHeading() {
  if (!collectionContext) return;
  const count = Number(collectionLimit.value) || collectionContext.total;
  document.getElementById("collection-summary").textContent = `Rank current collection · ${collectionContext.name} · ${collectionContext.filterName} · ${count}${count < collectionContext.total ? `/${collectionContext.total}` : ""} photos`;
  document.getElementById("collection-title").textContent = `${collectionContext.name} · ${collectionContext.filterName}`;
  collectionButton.textContent = `Analyze & rank ${count < collectionContext.total ? `${count} of ${collectionContext.total}` : `all ${count}`} photos`;
  collectionCsv.href = `/api/collection/review.csv?${collectionQuery()}`;
}

function resetCollection() {
  clearTimeout(collectionTimer);
  ++collectionRequest;
  collectionHeading();
  collectionResults.replaceChildren();
  collectionCsv.hidden = collectionStop.hidden = true;
  collectionButton.disabled = !collectionContext?.total;
  collectionStatus.textContent = collectionContext
    ? "Nothing runs until you press Analyze & rank. Full analysis can take a few minutes per photo."
    : "Choose a collection to rank.";
  if (collectionPanel.open && collectionContext) collectionAction("GET");
}

window.addEventListener("collection-context", event => {
  collectionContext = event.detail;
  const n = collectionContext.total;
  const sizes = [1, 5, 10, 25, 100].filter(size => size < n);
  collectionLimit.replaceChildren(...[...sizes, 0].map(size => new Option(size ? `First ${size} photos` : `All ${n} photos`, size)));
  collectionLimit.value = "0";
  collectionLimit.disabled = !n;
  resetCollection();
});
collectionLimit.addEventListener("change", resetCollection);

async function collectionAction(method) {
  if (!collectionContext) return;
  clearTimeout(collectionTimer);
  const request = ++collectionRequest;
  if (method !== "GET") {
    collectionButton.disabled = true;
    collectionStop.disabled = true;
    collectionStatus.textContent = method === "POST" ? "Starting collection analysis…" : "Stopping analysis…";
  }
  try {
    const response = await fetch(`/api/collection?${collectionQuery()}`, {method, cache: "no-store"});
    const data = await response.json();
    if (request !== collectionRequest) return;
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Collection request failed.");
    collectionStop.disabled = false;
    renderCollection(data);
  } catch (error) {
    if (request !== collectionRequest) return;
    collectionButton.disabled = false;
    collectionStop.disabled = false;
    collectionStatus.textContent = error.message;
    // Recover polling after a temporary connection failure without starting another job.
    if (method === "GET" && collectionPanel.open) collectionTimer = setTimeout(() => collectionAction("GET"), 3000);
  }
}

collectionButton.addEventListener("click", () => collectionAction("POST"));
collectionStop.addEventListener("click", () => collectionAction("DELETE"));
document.getElementById("collection-link").addEventListener("click", () => { collectionPanel.open = true; });
collectionPanel.addEventListener("toggle", () => {
  if (collectionPanel.open) collectionAction("GET");
  else { clearTimeout(collectionTimer); ++collectionRequest; }
});
