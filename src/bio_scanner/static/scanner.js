const byId = id => document.getElementById(id);
const photo = byId("photo");
const preview = byId("preview");
const image = byId("image");
const overlay = byId("overlays");
const selection = byId("selection");
const status = byId("status");
const analysis = byId("analysis");
const stages = byId("stages");
const profile = byId("profile");
const dataset = byId("dataset");
const group = byId("group");
const sample = byId("sample");
const selectArea = byId("select-area");
const analyzeArea = byId("analyze-area");
const inspectPadButton = byId("inspect-pad");
const calibrateScaleButton = byId("calibrate-scale");
const scaleControls = byId("scale-controls");
const referenceLength = byId("reference-length");
const applyScaleButton = byId("apply-scale");
const cancelScaleButton = byId("cancel-scale");
const zoom = byId("zoom");
const tryRotation = byId("try-rotation");

const profileNames = {balanced: "Balanced", "full-frame": "Sensitive frame", baseline: "Original"};
const reasons = {
  small_palm_span: "Palm is small in source pixels",
  possible_edge_clipping: "One or more landmarks reach the image or crop edge",
  low_palm_detail: "Palm center has low measured detail",
  palm_outside_analysis_area: "Too much of the palm is outside the analysis area",
  palm_geometry_unavailable: "Palm geometry could not be extracted",
  borderline_palm_span: "Palm size is close to the cutoff",
  borderline_palm_detail: "Palm detail is close to the cutoff",
  outside_analysis_area: "Part of the region falls outside the analysis area",
  unknown_surface: "Palm/back estimate is ambiguous",
  small_fingertip: "Too few source pixels for a fingertip pad",
  pad_surface_uncertain: "Finger pad surface is uncertain",
  bent_finger: "Finger is bent in the image",
  foreshortened_finger: "Fingertip segment is short relative to the palm",
  folded_finger: "Fingertip folds back toward the wrist",
  back_of_hand: "Back of the hand faces the camera",
  thumb_pad_orientation_unverified: "Thumb pad visibility could not be confirmed",
  folded_or_bent_finger: "Finger is folded or sharply bent",
  pad_points_away: "Distal finger segment is foreshortened or bent in depth",
  tips_overlap: "Predicted fingertip overlaps another finger",
  other_hand_overlap: "Another hand overlaps this fingertip",
  pad_outline_unconfirmed: "Could not verify the fingertip outline in the source",
  no_ridge_evidence: "Source crop lacks sufficient repeated ridge-like detail",
  finger_shape_unverified: "Finger outline could not be verified",
  partial_surface_unverified: "Fingerprint surface and pad side are unverified",
};
const chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
  [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0]];
const displayView = view => ({palmar: "Palm", dorsal: "Back of hand", unknown: "Unknown"})[view] || "—";
const percent = value => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
const number = value => value == null ? "—" : new Intl.NumberFormat(undefined, {maximumFractionDigits: 2}).format(value);
const reasonText = codes => codes.map(code => reasons[code] || code).join(" · ");

let catalog = {};
let report;
let full11k;
let alignmentReport;
let fingertipReport;
let textureReport;
let currentSample;
let file;
let previewUrl;
let photoRequest;
let scanRequest;
let result;
let padResult;
let padRequest;
let activeHand = 0;
let focusedRegion;
let focusedPartial = 0;
let start;
let crop;
let analyzedCrop;
let selectionMode;
let scaleCalibration;
let pendingScaleLine;

function element(tag, contents, className) {
  const node = document.createElement(tag);
  if (contents !== undefined) node.append(contents);
  if (className) node.className = className;
  return node;
}

function shape(tag, attributes, className) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.setAttribute("class", className);
  overlay.append(node);
  return node;
}

function checked(value) {
  return byId("overlay-controls").querySelector(`input[value="${value}"]`).checked;
}

function renderScaleLine(width, height) {
  const line = pendingScaleLine || scaleCalibration?.line;
  if (!line) return;
  const [first, second] = line;
  shape("line", {
    x1: first[0] * width, y1: first[1] * height,
    x2: second[0] * width, y2: second[1] * height,
  }, "calibration-line");
  const scale = width / Math.max(1, image.clientWidth);
  for (const [x, y] of [first, second]) {
    shape("circle", {cx: x * width, cy: y * height, r: 4 * scale}, "calibration-endpoint");
  }
}

function renderOverlay() {
  overlay.replaceChildren();
  const {width, height} = result?.image || {width: image.naturalWidth, height: image.naturalHeight};
  if (!width || !height) return;
  overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
  if (padResult) shape("rect", padResult.analysis_area, "line roi focus");
  if (!result) {
    renderScaleLine(width, height);
    return;
  }
  const {analysis_area: area} = result;
  const comparison = result.mode === "whole_image" && result.rotation_attempts.length === 0
    ? sampleRecord() : undefined;
  if (result.mode === "selected_area") shape("rect", area, "line scan-area");
  if (checked("annotated-tips")) {
    const references = currentSample?.keypoints || currentSample?.projected_keypoints || [];
    for (const hand of references) {
      for (const index of [4, 8, 12, 16, 20]) {
        const [x, y, visibility] = hand.points[index];
        if (visibility !== 1 && visibility !== 2) continue;
        const className = visibility === 1 ? "reference-tip hidden-tip" : "reference-tip";
        shape("circle", {cx: x, cy: y, r: 4 * width / Math.max(1, image.clientWidth)}, className);
      }
    }
  }
  if (checked("annotations")) {
    (currentSample?.boxes || []).forEach(([x, y, w, h], index) => {
      const state = comparison?.missed_indices?.includes(index) ? " missed" : "";
      shape("rect", {x: x * width, y: y * height, width: w * width, height: h * height}, `line truth${state}`);
    });
  }
  if (checked("regions")) {
    (result.partial_fingertips || []).forEach((region, index) => {
      const focus = index === focusedPartial ? " focus" : "";
      const points = region.polygon.map(({x, y}) => `${x},${y}`).join(" ");
      const {x, y} = region.tip_position;
      const scale = width / Math.max(1, image.clientWidth);
      shape("polygon", {points}, `line roi partial${focus}`);
      shape("circle", {cx: x, cy: y, r: 4 * scale}, `tip-location partial${focus}`);
    });
  }
  result.hands.forEach((hand, index) => {
    if (checked("predictions")) {
      const color = hand.fingerprint_inputs.length ? "box" : "review-box";
      const state = index === activeHand ? "" : " inactive";
      shape("rect", hand.box, `line ${color}${state}`);
      const scale = width / Math.max(1, image.clientWidth);
      shape("text", {
        x: hand.box.x + 2 * scale, y: hand.box.y < 15 * scale ? hand.box.y + 14 * scale : hand.box.y - 2 * scale,
        "font-size": 13 * scale,
      }, `box-number ${color}${state}`).textContent = index + 1;
    }
    if (index !== activeHand) return;
    if (checked("landmarks")) {
      for (const chain of chains) {
        const points = chain.map(i => `${hand.landmarks[i].x},${hand.landmarks[i].y}`).join(" ");
        shape("polyline", {points}, "line bone");
      }
      for (const {x, y} of hand.landmarks) {
        shape("circle", {cx: x, cy: y, r: 2.4 * width / Math.max(1, image.clientWidth)}, "joint");
      }
    }
    if (checked("regions")) {
      hand.regions.forEach((region, regionIndex) => {
        if (region.kind !== "fingertip" || !region.tip_position) return;
        const state = region.status === "extracted" ? " accepted" : " diagnostic";
        const focus = regionIndex === focusedRegion ? " focus" : "";
        if (region.polygon) {
          const points = region.polygon.map(({x, y}) => `${x},${y}`).join(" ");
          shape("polygon", {points}, `line roi${state}${focus}`);
        }
        const {x, y} = region.tip_position;
        const scale = width / Math.max(1, image.clientWidth);
        const estimate = region.location === "outlined" ? "" : " estimate";
        shape("circle", {cx: x, cy: y, r: (focus ? 5.5 : 3.5) * scale},
          `tip-location${state}${estimate}${focus}`);
        if (focus) {
          shape("text", {x: x + 7 * scale, y: y - 6 * scale, "font-size": 13 * scale},
            "tip-label").textContent = region.name;
        }
      });
      renderScaleLine(width, height);
    }
  });
}

function stage(title, lines, className = "") {
  const section = element("section", undefined, `stage ${className}`);
  section.append(element("h3", title));
  lines.forEach(([value, style]) => section.append(element("p", value, style)));
  stages.append(section);
  return section;
}

function cropFigure(title, source, caption, alt = title) {
  const figure = element("figure");
  const img = element("img");
  img.src = source;
  img.alt = alt;
  figure.append(element("strong", title), img, element("figcaption", caption, "muted"));
  return figure;
}

function rotationPictogram(alignment, sourceCrop) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  svg.setAttribute("class", "rotation-pictogram");
  svg.setAttribute("viewBox", "0 0 80 32");
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `Mapped source crop bounds to upright aligned crop; rotated ${number(alignment.rotation_deg_ccw)} degrees counterclockwise`,
  );
  const [a, b, c, d, e, f] = alignment.to_source;
  const sourceScale = Math.min(26 / sourceCrop.width, 26 / sourceCrop.height);
  const sourceWidth = sourceCrop.width * sourceScale;
  const sourceHeight = sourceCrop.height * sourceScale;
  const sourceX = 16 - sourceWidth / 2;
  const sourceY = 16 - sourceHeight / 2;
  const sourceBounds = document.createElementNS(namespace, "rect");
  for (const [key, value] of Object.entries({
    x: sourceX, y: sourceY, width: sourceWidth, height: sourceHeight, rx: 1,
    fill: "none", stroke: "#8394a3", "stroke-width": 1, "stroke-dasharray": "2 2",
  })) sourceBounds.setAttribute(key, value);

  const mappedCorners = [
    [c, f],
    [a * alignment.width + c, d * alignment.width + f],
    [a * alignment.width + b * alignment.height + c,
      d * alignment.width + e * alignment.height + f],
    [b * alignment.height + c, e * alignment.height + f],
  ];
  const mapped = mappedCorners.map(([x, y]) =>
    `${sourceX + (x - sourceCrop.x) * sourceScale},${sourceY + (y - sourceCrop.y) * sourceScale}`,
  ).join(" ");
  const sourceRegion = document.createElementNS(namespace, "polygon");
  for (const [key, value] of Object.entries({
    points: mapped, fill: "#91d4ff22", stroke: "#91d4ff", "stroke-width": 1.5,
  })) sourceRegion.setAttribute(key, value);

  const arrow = document.createElementNS(namespace, "path");
  for (const [key, value] of Object.entries({
    d: "M32 16h12m-4-4 4 4-4 4", fill: "none", stroke: "#aebfcd",
    "stroke-width": 1.5, "stroke-linecap": "round", "stroke-linejoin": "round",
  })) arrow.setAttribute(key, value);
  const alignedScale = Math.min(22 / alignment.width, 22 / alignment.height);
  const upright = document.createElementNS(namespace, "rect");
  for (const [key, value] of Object.entries({
    x: 64 - alignment.width * alignedScale / 2,
    y: 16 - alignment.height * alignedScale / 2,
    width: alignment.width * alignedScale, height: alignment.height * alignedScale, rx: 1,
    fill: "#74e3bf18", stroke: "#74e3bf", "stroke-width": 1.5,
  })) upright.setAttribute(key, value);
  svg.append(sourceBounds, sourceRegion, arrow, upright);
  return svg;
}

function rotationCaption(alignment, sourceCrop, margin) {
  const caption = element("span", undefined, "rotation-caption");
  caption.append(rotationPictogram(alignment, sourceCrop),
    element("span", `${number(alignment.rotation_deg_ccw)}° counterclockwise · ${alignment.width} × ${alignment.height} px${margin}`));
  return caption;
}

function regionMeasurement(region) {
  const summary = element("span");
  const parts = [`${number(region.source_pixel_area_px2)} source px²`,
    `${number(region.alignment.pixel_count)} aligned raster px`];
  const measured = region.quality_area?.physical_size_mm;
  if (measured) {
    const label = measured.method === "mediapipe_world_landmarks" ? "estimated area" : "calibrated area";
    parts.push(`${label} ${number(measured.width_mm)} × ${number(measured.height_mm)} mm (${number(measured.area_mm2)} mm²)`);
  }
  summary.textContent = parts.join(" · ");
  return summary;
}

function textureLabel(texture) {
  return {
    supported: "Localized periodic texture",
    candidate: "Possible periodic texture · limited support",
    unconfirmed: "No coherent periodic texture found",
    too_small: "Too few source pixels for a texture window",
  }[texture.status];
}

function textureFigure(texture, source, area) {
  const figure = element("figure");
  const map = element("div", undefined, "texture-map");
  map.style.maxWidth = `${22 * area.width / area.height}rem`;
  const img = element("img");
  img.src = source;
  img.alt = "Source pixels in the assessed area";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `${area.x} ${area.y} ${area.width} ${area.height}`);
  svg.setAttribute("aria-hidden", "true");
  for (const window of texture.windows.slice(0, 12)) {
    const box = document.createElementNS(svg.namespaceURI, "rect");
    for (const key of ["x", "y", "width", "height"]) box.setAttribute(key, window[key]);
    box.setAttribute("class", window.cross_scale ? "corroborated" : window.neighbor_support ? "coherent" : "isolated");
    svg.append(box);
  }
  const toggle = element("input");
  toggle.type = "checkbox";
  toggle.checked = true;
  toggle.addEventListener("change", () => { svg.toggleAttribute("hidden", !toggle.checked); });
  const label = element("label", toggle, "texture-toggle");
  label.append(" Show candidate windows");
  const sizes = texture.scales_with_support.join(", ");
  const summary = texture.tested_windows
    ? `${texture.candidate_windows} of ${texture.tested_windows} overlapping windows · ${sizes ? `Neighbor agreement at ${sizes} px` : "No agreeing neighbors"}`
    : "A texture window needs at least 24 × 24 source pixels inside the analysis area.";
  const top = texture.windows[0];
  map.append(img, svg);
  figure.append(element("strong", textureLabel(texture)), map);
  if (top) figure.append(label);
  figure.append(element("figcaption", summary, "muted"));
  if (top) figure.append(element("figcaption", `Strongest shown window · ${top.period_px} px period · ${top.direction_deg}° line direction`, "muted"));
  return figure;
}

function renderCropStages(container, region, allowDownload = true) {
  container.replaceChildren();
  if (!region) return;
  if (!region.source_crop?.preview || !region.preview) {
    if (region.kind === "fingertip") {
      container.append(element("h3", `${region.name} · landmark estimate`),
        element("p", "A dashed point marks the estimate. The source outline could not be verified.", "muted"));
    }
    return;
  }
  const {source_crop: source, alignment: aligned, normalization: normalized} = region;
  container.append(element("h3", `${region.name} crop stages`));
  container.append(element("p", regionMeasurement(region), "muted"));
  const panels = element("div", undefined, normalized ? "crop-panels" : "crop-panels surface-panels");
  const margin = region.crop_scale > 1 ? ` · +${Math.round((region.crop_scale - 1) * 100)}% width and height` : "";
  const diagnostics = [
    ["Source crop", source.preview, `${source.width} × ${source.height} px in the original image`],
    ["Aligned crop", region.preview, rotationCaption(
      aligned, source, margin,
    )],
  ];
  if (normalized?.preview) {
    const scale = normalized.scale >= 1 ? "upsampled" : "downsampled";
    diagnostics.push(["Normalized crop", normalized.preview,
      `${normalized.width} × ${normalized.height} px grayscale · ${scale} ${number(normalized.scale)}×`]);
  }
  for (const [title, preview, caption] of diagnostics) {
    panels.append(cropFigure(title, preview, caption, `${title} of ${region.name.toLowerCase()}`));
  }
  container.append(panels);
  if (region.texture) {
    const review = element("div", undefined, "crop-panels surface-panels");
    review.append(textureFigure(region.texture, source.preview, source));
    if (region.texture.preview) review.append(cropFigure("Lighting corrected", region.texture.preview, "Slow lighting variation removed for visual review."));
    container.append(review, element("p", "Texture is measured on the original pixels inside the inner crop. It can be present even when the hand pose blocks fingerprint export.", "muted"));
  }
  if (region.sharpened?.preview) {
    const comparison = element("details");
    const pair = element("div", undefined, "crop-panels surface-panels");
    pair.append(cropFigure("Original aligned", region.preview, "Lossless preview"),
      cropFigure("Sharpened aligned", region.sharpened.preview, "Preview only. Screening measures the inner pad before sharpening."));
    comparison.append(element("summary", "Compare sharpening"), pair);
    container.append(comparison);
  }
  if (!normalized?.preview) return;
  const save = element("a", "Download normalized PNG");
  save.href = normalized.preview;
  save.download = `${region.name.toLowerCase().replaceAll(" ", "-")}-normalized.png`;
  if (allowDownload) container.append(element("p", save));
  container.append(element("p", "Transparent pixels lie outside the region or the source image.", "muted"));
}

function renderPadResult() {
  if (!padResult) return;
  const {analysis_area: area, source, sharpened, lighting_corrected: corrected, texture} = padResult;
  const panel = stage("Selected area texture", [
    [`${area.width} × ${area.height} source px`],
    ["Skin ridges, fabric and engravings can all produce repeated texture. Finger assignment and matching quality are unverified.", "muted"],
  ], "full-stage");
  const panels = element("div", undefined, "crop-panels");
  panels.append(textureFigure(texture, source.preview, area),
    cropFigure("Lighting corrected", corrected.preview, "Removes slow lighting changes and increases local contrast."),
    cropFigure("Sharpened", sharpened.preview, "Amplifies fine edges. The map uses original pixels."));
  panel.append(panels);
  if (Math.max(area.width, area.height) <= 512) {
    const save = element("a", "Download selected pixels as PNG");
    save.href = source.preview;
    save.download = "selected-texture.png";
    panel.append(element("p", save));
  }
}

function renderPartialFingertips(regions) {
  if (!regions?.length) return;
  const textureOnly = regions.some(region => region.location_source === "Ridge texture");
  const section = stage("Fingertip recovery", [
    [textureOnly
      ? "Some candidates come from corroborated ridge texture, not a verified finger outline. Finger name and pad side are unverified."
      : "Candidates come from the visible outline. Finger name and pad side are unverified.", "muted"],
  ], "full-stage");
  const choices = element("div", undefined, "button-group");
  const cropStages = element("section", undefined, "crop-stages");
  regions.forEach((region, index) => {
    const button = element("button", region.name);
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === focusedPartial));
    button.addEventListener("click", () => {
      focusedPartial = index;
      for (const [position, item] of [...choices.children].entries()) {
        item.setAttribute("aria-pressed", String(position === index));
      }
      renderCropStages(cropStages, region, false);
      renderOverlay();
    });
    choices.append(button);
  });
  section.append(choices, cropStages);
  renderCropStages(cropStages, regions[focusedPartial], false);
}

function renderStages() {
  stages.replaceChildren();
  const handPicker = byId("hand-picker");
  handPicker.replaceChildren();
  if (!result) {
    renderPadResult();
    return;
  }
  result.hands.forEach((hand, index) => {
    const button = element("button", `Hand ${index + 1}${hand.handedness ? ` · ${hand.handedness}` : ""}`);
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === activeHand));
    button.addEventListener("click", () => {
      activeHand = index;
      focusedRegion = undefined;
      renderStages();
      byId("hand-picker").children[index].focus();
      renderOverlay();
    });
    handPicker.append(button);
  });

  const {analysis_area: area, hands, mode, detection} = result;
  const hand = hands[activeHand];
  const areaLabel = mode === "selected_area" ? "Selected area" : "Whole image";
  const details = detection ? `Detector ${number(detection.detection_confidence)} · Landmark presence ${number(detection.presence_confidence)}` : "";
  const detected = [
    [`${hands.length} detected · ${areaLabel} · ${area.width} × ${area.height} px`],
    [details, "muted"],
  ];
  const estimate = hand?.scale_estimate;
  if (result.scale_calibration) {
    detected.push([
      `Scale ${number(result.scale_calibration.pixels_per_mm)} px/mm · calibrated from a ${number(result.scale_calibration.reference_length_mm)} mm reference`,
      "muted",
    ]);
  } else if (estimate) {
    const spread = estimate.relative_spread_percent === undefined
      ? "" : ` · ${number(estimate.relative_spread_percent)}% median bone-pair spread (consistency only)`;
    detected.push([
      `Scale estimate ${number(estimate.pixels_per_mm)} px/mm · MediaPipe world landmarks, uncalibrated${spread}`,
      "review-text",
    ]);
  } else {
    detected.push([
      "Physical dimensions unavailable: draw a known-length reference line. Partial-only detections remain pixel-only.",
      "muted",
    ]);
  }
  for (const attempt of result.rotation_attempts) {
    detected.push([`Retry ${attempt.rotation_deg_ccw}° counterclockwise · ${attempt.hands} detected`, "muted"]);
  }
  if (hand) {
    detected.push([`Hand ${activeHand + 1} · ${hand.detection_source} · ${hand.landmarks.length} keypoints`, "muted"]);
    const box = hand.box;
    const overlapping = hands.flatMap((other, index) => {
      if (index === activeHand) return [];
      const candidate = other.box;
      const width = Math.max(0, Math.min(box.x + box.width, candidate.x + candidate.width) - Math.max(box.x, candidate.x));
      const height = Math.max(0, Math.min(box.y + box.height, candidate.y + candidate.height) - Math.max(box.y, candidate.y));
      const intersection = width * height;
      const union = box.width * box.height + candidate.width * candidate.height - intersection;
      return intersection / union >= 0.55 ? [index + 1] : [];
    });
    if (overlapping.length) detected.push([
      `Overlaps hand ${overlapping.join(", ")}. Check for a duplicate or closely overlapping hands.`, "review-text",
    ]);
  }
  if (currentSample?.boxes) {
    const counts = sampleRecord();
    const labels = `${currentSample.boxes.length} annotated`;
    detected.push([
      counts && mode === "whole_image" && result.rotation_attempts.length === 0
        ? `${labels} · ${counts.counts.matched} matched · ${counts.counts.missed} missed · ${counts.counts.unmatched} unmatched in benchmark`
        : labels, "muted",
    ]);
  }
  stage("Detection & landmarks", detected);
  renderPartialFingertips(result.partial_fingertips);
  if (!hand) {
    if (!result.partial_fingertips?.length) {
      stage("Surface & handedness", [["Blocked by detection", "muted"]]);
      stage("Alignment & quality", [["Choose Select area to scan the visible fingers, or Inspect texture to check the original pixels.", "muted"]]);
    }
    renderPadResult();
    stage("Fingerprint quality & matching", [["NFIQ 2 and reference matching are pending.", "muted"]], "full-stage");
    return;
  }

  const orientation = [
    [`${hand.handedness || "Unknown side"} · ${displayView(hand.surface.view)}`],
    [`Handedness score ${percent(hand.handedness_score)} · Palm frontality ${number(hand.surface.frontality)}`, "muted"],
  ];
  if (currentSample?.view) {
    orientation.push([`Dataset label · ${currentSample.side} · ${displayView(currentSample.view)}`, "muted"]);
  }
  stage("Surface & handedness", orientation);

  const inputCount = hand.fingerprint_inputs.length;
  const outlinedCount = hand.regions.filter(region => region.location === "outlined").length;
  const eligibility = inputCount ? `${inputCount} eligible fingertip ${inputCount === 1 ? "crop" : "crops"}`
    : "No eligible fingertip crops";
  stage("Fingertip readiness", [
    [`${outlinedCount} fingertip ${outlinedCount === 1 ? "outline" : "outlines"} located`],
    [eligibility, inputCount ? "ready" : "review-text"],
    ["A candidate needs a visible pad outline, enough source pixels and repeated ridge-like texture.", "muted"],
  ]);

  renderPadResult();
  const regions = stage("Fingertip screening", [
    ["Solid markers show tips with a located outline. Dashed markers show landmark estimates. Select a finger to inspect its location.", "muted"],
  ], "full-stage");
  const cards = element("div", undefined, "region-grid");
  const cropStages = element("section", undefined, "crop-stages");
  const eligible = hand.regions.find(region => region.kind === "fingertip" && region.status === "extracted");
  const defaultTip = eligible ?? hand.regions.find(region => region.location === "outlined")
    ?? hand.regions.find(region => region.kind === "fingertip");
  if (focusedRegion === undefined && defaultTip) focusedRegion = hand.regions.indexOf(defaultTip);
  hand.regions.forEach((region, index) => {
    if (region.kind !== "fingertip") return;
    const extracted = region.status === "extracted";
    const card = element("button", undefined, "region-card fingertip-card");
    card.type = "button";
    card.dataset.regionIndex = index;
    card.setAttribute("aria-pressed", String(region === (hand.regions[focusedRegion] ?? defaultTip)));
    card.append(element("strong", region.name),
      element("span", extracted ? "Eligible" : region.location === "outlined" ? "Located · print blocked" : "Landmark estimate",
        extracted ? "ready" : "review-text"),
      element("span", region.location_source, "muted"));
    if (region.preview) {
      const cropImage = element("img");
      cropImage.src = region.preview;
      cropImage.alt = `Aligned ${region.name.toLowerCase()} crop`;
      card.append(cropImage);
    }
    if (region.width_px !== undefined) {
      card.append(element("span", `${number(region.width_px)} × ${number(region.height_px)} source px`));
      card.append(element("span", regionMeasurement(region), "muted"));
    } else if (region.distal_length_px !== undefined) {
      card.append(element("span", `${number(region.distal_length_px)} px distal segment`, "muted"));
    }
    if (region.ridge_evidence?.period_px && extracted) {
      card.append(element("span", `Texture period ${number(region.ridge_evidence.period_px)} source px`, "muted"));
    } else if (region.ridge_evidence && !extracted) {
      const {supporting_windows: supporting, windows} = region.ridge_evidence;
      card.append(element("span", `Texture evidence in ${supporting}/${windows} windows`, "muted"));
    }
    if (region.reasons.length) card.append(element("span", reasonText(region.reasons), "muted"));
    if (region.texture?.windows.length) card.append(element("span", textureLabel(region.texture), "ready"));
    card.addEventListener("click", () => {
      focusedRegion = index;
      byId("overlay-controls").querySelector('input[value="regions"]').checked = true;
      for (const sibling of cards.querySelectorAll("button")) {
        sibling.setAttribute("aria-pressed", String(Number(sibling.dataset.regionIndex) === focusedRegion));
      }
      renderCropStages(cropStages, region);
      renderOverlay();
    });
    cards.append(card);
  });
  regions.append(cards.children.length ? cards : element("p", "No stable fingertip geometry is available.", "muted"));
  regions.append(cropStages);
  renderCropStages(cropStages, hand.regions[focusedRegion] ?? defaultTip);
  const surface = hand.regions.find(region => region.kind === "hand_surface");
  if (surface) {
    const debug = element("details");
    const diagnostic = element("div", undefined, "crop-stages");
    debug.append(element("summary", surface.texture ? `Inspect palm texture · ${textureLabel(surface.texture)}` : "Inspect hand surface"), diagnostic);
    debug.addEventListener("toggle", () => { if (debug.open) renderCropStages(diagnostic, surface, false); });
    regions.append(debug);
  }
  stage("Fingerprint quality & matching", [
    [inputCount
      ? "Eligible fingertip crops are ready for quality scoring. NFIQ 2 and reference matching are pending."
      : "No fingertip crops reached fingerprint quality scoring.", "muted"],
  ], "full-stage");
}

function fitImage() {
  if (!image.naturalWidth) return;
  const available = preview.parentElement.clientWidth - 18;
  const scale = preview.classList.contains("native")
    ? 1 : Math.min(1, available / image.naturalWidth, window.innerHeight * 0.63 / image.naturalHeight);
  image.style.width = `${Math.max(1, image.naturalWidth * scale)}px`;
  renderOverlay();
}

function setSelecting(mode) {
  selectionMode = mode;
  preview.classList.toggle("selecting", Boolean(mode));
  selectArea.setAttribute("aria-pressed", String(mode === "hand"));
  inspectPadButton.setAttribute("aria-pressed", String(mode === "texture"));
  calibrateScaleButton.setAttribute("aria-pressed", String(mode === "scale"));
}

function clearSelection() {
  start = crop = undefined;
  pendingScaleLine = undefined;
  selection.hidden = true;
  analyzeArea.disabled = true;
  scaleControls.hidden = true;
  applyScaleButton.disabled = true;
  setSelecting();
}

function profileHint() {
  const settings = {
    baseline: "0.50 detection · 0.50 presence · 1 pass",
    "full-frame": "0.20 detection · 0.50 presence · 1 pass",
    balanced: "0.20 detection · 0.50 presence · up to 10 passes",
  };
  byId("profile-info").textContent = settings[profile.value];
}

async function analyze(rectangle, rotateOnMiss = false) {
  if (!file) return;
  padRequest?.abort();
  padResult = undefined;
  analyzedCrop = rectangle;
  scanRequest?.abort();
  const controller = new AbortController();
  scanRequest = controller;
  result = undefined;
  overlay.replaceChildren();
  tryRotation.hidden = true;
  analysis.hidden = true;
  status.textContent = "Analyzing image…";
  const query = new URLSearchParams({profile: profile.value, previews: "true"});
  if (rectangle) query.set("crop", rectangle.join(","));
  if (rotateOnMiss) query.set("rotate_on_miss", "true");
  if (scaleCalibration) {
    query.set("reference_length_px", scaleCalibration.referenceLengthPx);
    query.set("reference_length_mm", scaleCalibration.referenceLengthMm);
  }
  try {
    const response = await fetch(`/api/analyze?${query}`, {method: "POST", body: file, signal: controller.signal});
    const payload = await response.json();
    if (scanRequest !== controller) return;
    if (!response.ok) {
      status.textContent = typeof payload.detail === "string" ? payload.detail : "Analysis failed.";
      return;
    }
    result = payload;
    tryRotation.hidden = !!result.hands.length || rotateOnMiss;
    activeHand = 0;
    focusedRegion = undefined;
    focusedPartial = 0;
    byId("image-size").textContent = `${result.image.width} × ${result.image.height} source pixels · ${number(result.image.pixel_count)} px total`;
    if (!padResult && !selectionMode) {
      const partialCount = result.partial_fingertips?.length || 0;
      const handStatus = result.hands.length
        ? `${result.hands.length} ${result.hands.length === 1 ? "hand" : "hands"} detected` : "No hands detected";
      status.textContent = partialCount
        ? `${handStatus} · ${partialCount} fingertip ${partialCount === 1 ? "candidate" : "candidates"}` : handStatus;
    }
    analysis.hidden = false;
    renderStages();
    renderOverlay();
  } catch (error) {
    if (error.name !== "AbortError" && scanRequest === controller) status.textContent = "Could not analyze the image.";
  }
}

async function inspectSelectedPad(rectangle) {
  if (!file || !rectangle) return;
  const controller = new AbortController();
  padRequest?.abort();
  padRequest = controller;
  selection.hidden = true;
  status.textContent = "Inspecting selected pixels…";
  const query = new URLSearchParams({crop: rectangle.join(",")});
  try {
    const response = await fetch(`/api/inspect-pad?${query}`, {method: "POST", body: file, signal: controller.signal});
    const payload = await response.json();
    if (controller.signal.aborted) return;
    if (!response.ok) {
      status.textContent = typeof payload.detail === "string" ? payload.detail : "Pad inspection failed.";
      return;
    }
    padResult = payload;
    status.textContent = result && !result.hands.length ? "No hands detected · selected texture inspected" : "Selected texture inspected";
    analysis.hidden = false;
    renderStages();
    renderOverlay();
  } catch (error) {
    if (error.name !== "AbortError") status.textContent = "Could not inspect the selected texture.";
  }
}

function showImage(source, name) {
  file = source;
  clearSelection();
  scaleCalibration = undefined;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(source);
  image.src = previewUrl;
  preview.classList.remove("native");
  zoom.setAttribute("aria-pressed", "false");
  zoom.textContent = "1:1";
  byId("image-name").textContent = name;
  byId("image-size").textContent = "";
  byId("annotation-toggle").hidden = currentSample?.boxes === undefined;
  const tipToggle = byId("tip-annotation-toggle");
  tipToggle.hidden = !currentSample?.keypoints && !currentSample?.projected_keypoints;
  tipToggle.querySelector("span").textContent = currentSample?.projected_keypoints ? "Projected tips" : "Reference tips";
  preview.hidden = byId("controls").hidden = byId("overlay-controls").hidden = false;
  byId("empty").hidden = true;
  analyze();
}

function sampleLabel(item) {
  if (item.label) return item.label;
  if (item.original_id) return `${item.original_id} · ${item.group} ${item.group === "original" ? "" : item.level}`.trim();
  return `${item.id} · ${[item.view, item.side, item.group].filter(Boolean).join(" ")}`;
}

function sampleRecord() {
  const item = currentSample;
  return item && report?.datasets?.[dataset.value]?.[profile.value]?.[item.split || "examples"]?.images?.[item.id];
}

function options(select, entries) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
}

function updateSamples(id) {
  const items = catalog[dataset.value].samples;
  const [split, category] = group.value.split(":");
  const filtered = items.filter(item =>
    (!split || item.split === split) && (!category || item.group === category || item.view === category));
  options(sample, filtered.map(item => [item.id, sampleLabel(item)]));
  if (id && filtered.some(item => item.id === id)) sample.value = id;
  byId("previous").disabled = byId("next").disabled = filtered.length < 2;
}

function selectDataset(id) {
  const items = catalog[dataset.value].samples;
  const filters = new Map([["", "All samples"]]);
  for (const item of items) {
    if (!item.split) continue;
    filters.set(item.split, item.split === "holdout" ? "Held-out" : "Development");
    const category = item.group || item.view;
    if (category) filters.set(`${item.split}:${category}`, `${filters.get(item.split)} · ${category}`);
  }
  options(group, [...filters]);
  byId("group-control").hidden = filters.size === 1;
  if (!id && filters.has("holdout")) group.value = "holdout";
  updateSamples(id);
  loadSample();
}

async function loadSample() {
  const item = catalog[dataset.value]?.samples.find(entry => entry.id === sample.value);
  if (!item) return;
  photoRequest?.abort();
  scanRequest?.abort();
  padRequest?.abort();
  const controller = new AbortController();
  photoRequest = controller;
  file = undefined;
  result = undefined;
  analysis.hidden = true;
  overlay.replaceChildren();
  status.textContent = "Loading dataset image…";
  const datasetName = dataset.value;
  try {
    const response = await fetch(`/api/samples/${datasetName}/${encodeURIComponent(item.id)}`, {signal: controller.signal});
    if (!response.ok) throw new Error("Dataset image unavailable");
    const source = await response.blob();
    if (controller.signal.aborted) return;
    currentSample = item;
    photo.value = "";
    const info = [item.split === "holdout" ? "Held-out" : item.split,
      item.boxes ? `${item.boxes.length} annotated hands` : null, item.view && displayView(item.view)]
      .filter(Boolean).join(" · ");
    byId("sample-info").textContent = info;
    byId("sample-info").hidden = !info;
    const versions = {"open-images": "open-images-native", "open-images-native": "open-images",
      hagrid: "hagrid-native", "hagrid-native": "hagrid"};
    const alternate = versions[datasetName];
    const version = byId("sample-version");
    version.hidden = !catalog[alternate]?.samples.some(entry => entry.id === item.id);
    if (!version.hidden) {
      const link = version.querySelector("a");
      link.href = `/?${new URLSearchParams({dataset: alternate, sample: item.id})}`;
      link.textContent = datasetName.endsWith("-native") ? "Open benchmark-size copy" : "Open higher-resolution copy";
    }
    const url = new URL(location.href);
    url.searchParams.set("dataset", datasetName);
    url.searchParams.set("sample", item.id);
    history.replaceState(null, "", url);
    showImage(source, sampleLabel(item));
  } catch (error) {
    if (error.name !== "AbortError") status.textContent = "Dataset image could not be loaded.";
  }
}

function table(headers, rows) {
  const node = element("table");
  const head = element("tr");
  headers.forEach(label => {
    const cell = element("th", label);
    cell.scope = "col";
    head.append(cell);
  });
  const thead = element("thead", head);
  const body = element("tbody");
  rows.forEach(row => {
    const tr = element("tr");
    row.forEach(value => tr.append(element("td", String(value ?? "—"))));
    body.append(tr);
  });
  node.append(thead, body);
  return element("div", node, "table-scroll");
}

function renderBenchmark() {
  const content = byId("benchmark-content");
  const sets = report?.datasets;
  const open = sets?.["open-images"];
  const hagrid = sets?.hagrid;
  const controlled = sets?.["11k-hands"]?.balanced?.holdout;
  const variants = sets?.variants?.balanced?.holdout;
  byId("benchmark").hidden = !open;
  byId("benchmark-link").hidden = !open;
  if (!open) return;
  byId("benchmark-info").textContent = `Open Images held-out sample · minimum box IoU ${report.box_iou} · seed ${report.selection_seed}`;
  const headers = ["Profile", "Images", "Matched", "Missed", "Unmatched", "Precision", "Recall", "Median time"];
  const rows = Object.entries(open).map(([key, run]) => {
    const r = run.holdout.summary;
    return [profileNames[key], r.images, r.matched, r.missed, r.unmatched, percent(r.precision), percent(r.recall),
      `${r.median_latency_ms} ms`];
  });
  content.replaceChildren(
    element("p", "Recall is the share of labeled hands the scanner found. Precision is the share of its hand boxes that matched a labeled hand. Each pair must overlap by at least 0.5 intersection over union.", "muted"),
    table(headers, rows),
  );
  if (textureReport) {
    const textureChecks = element("section", undefined, "benchmark-section");
    textureChecks.append(element("h3", "Partial texture checks"),
      element("p", "These fixed crops check whether local patterns survive. Fabric and metal are included because they can look periodic too.", "muted"),
      table(["Case", "Texture result", "Candidate windows", "Top period"], Object.entries(textureReport.photos)
        .map(([label, row]) => [label, textureLabel(row), `${row.candidate_windows}/${row.tested_windows}`, row.strongest && `${row.strongest.period_px} px`])),
      table(["Reference type", "Source", "Supported", "Limited support", "Unconfirmed"], Object.entries(textureReport.controls)
        .flatMap(([label, group]) => [["Original", group.original], ["4 px blur", group.blur_4px]]
          .map(([step, counts]) => [label, step, counts.supported || 0, counts.candidate || 0, counts.unconfirmed || 0]))));
    content.append(textureChecks);
  }
  const higher = sets?.["open-images-native"]?.balanced?.holdout;
  const nativeHagrid = sets?.["hagrid-native"]?.balanced?.holdout;
  const frei = sets?.freihand;
  if (higher || nativeHagrid || frei) {
    const additional = element("section", undefined, "benchmark-section");
    const metrics = [];
    for (const [label, native, previous] of [["Open Images", higher, open], ["HaGRID", nativeHagrid, hagrid]]) {
      if (!native) continue;
      const paired = Object.keys(native.images).map(id => previous?.balanced?.holdout?.images[id]?.counts);
      if (paired.every(Boolean)) {
        const base = {images: paired.length, matched: 0, missed: 0, unmatched: 0};
        for (const counts of paired) {
          for (const key of ["matched", "missed", "unmatched"]) base[key] += counts[key];
        }
        base.precision = base.matched / (base.matched + base.unmatched || 1);
        base.recall = base.matched / (base.matched + base.missed || 1);
        metrics.push([`${label} · paired benchmark copies`, base]);
      }
      metrics.push([`${label} · higher resolution`, native.summary]);
    }
    for (const [profile, splits] of Object.entries(frei || {})) {
      if (splits.holdout) metrics.push([`FreiHAND v2 · ${profileNames[profile]}`, splits.holdout.summary]);
    }
    additional.append(element("h3", "Additional hand detection checks"),
      element("p", "The paired rows use the same photos at two resolutions. FreiHAND also supplies projected joint references. This table scores hand boxes.", "muted"),
      table(["Dataset", "Images", "Matched", "Missed", "Unmatched", "Precision", "Recall"],
        metrics.map(([label, row]) => [label, row.images, row.matched, row.missed, row.unmatched,
          percent(row.precision), percent(row.recall)])));
    content.append(additional);
  }
  if (report.screening_audit) {
    const screening = element("section", undefined, "benchmark-section");
    screening.append(element("h3", "Region readiness decisions"),
      element("p", "These counts use clean originals, heavily blurred copies and no-hand controls as reference conditions. Review keeps the detected region available for inspection.", "muted"),
      table(["Reference condition", "Images", "Ready", "Detected, needs review", "No hand detected"],
        Object.entries(report.screening_audit).map(([label, r]) =>
          [label, r.images, r.ready, r.review - r.no_detection, r.no_detection])));
    content.append(screening);
  }
  if (hagrid) {
    const gesture = element("details");
    gesture.append(element("summary", "HaGRID gesture benchmark"),
      element("p", "External check on downscaled HaGRID v1 images with native per-hand box labels.", "muted"),
      table(headers, Object.entries(hagrid).map(([key, run]) => {
        const r = run.holdout.summary;
        return [profileNames[key], r.images, r.matched, r.missed, r.unmatched, percent(r.precision),
          percent(r.recall), `${r.median_latency_ms} ms`];
      })));
    content.append(gesture);
  }
  const openBreakdown = element("details");
  openBreakdown.append(element("summary", "Open Images by hand size and no-hand controls"), table(
    ["Group", "Images", "Matched", "Missed", "Unmatched", "Recall"],
    Object.entries(open.balanced.holdout.groups).map(([label, r]) =>
      [label, r.images, r.matched, r.missed, r.unmatched, percent(r.recall)]),
  ));
  content.append(openBreakdown);
  if (controlled && variants) {
    const breakdown = element("details");
    const summary = controlled.summary;
    const full = full11k?.summary;
    const total = full ? Object.values(full).reduce((sum, entry) => sum + entry.images, 0) : undefined;
    breakdown.append(element("summary", "11k Hands originals and controlled degradations"),
      element("p", `Browsable original sample · ${summary.images} held-out images · ${percent(summary.detection_rate)} detected · ${percent(summary.surface_accuracy)} palm/back correct · ${percent(summary.side_accuracy)} left/right correct`, "muted"));
    if (full) {
      breakdown.append(
        element("p", `Full run · ${number(total)} originals. Subjects are disjoint between the two splits.`, "muted"),
        table(["Split", "Images", "Subjects", "Hand detected", "Region ready", "Palm/back correct", "Left/right correct"],
          Object.entries(full).map(([key, r]) => [key === "holdout" ? "Held-out" : "Development",
            number(r.images), r.subjects, percent(r.detection_rate), percent(r.region_ready_rate),
            percent(r.surface_accuracy), percent(r.side_accuracy)])),
      );
    }
    breakdown.append(element("p", `Controlled run · ${number(variants.summary.images)} images from ${variants.groups.original.images} different subjects.`, "muted"),
      table(["Effect / level", "Images", "Hand detected", "Region ready", "Surface correct", "Side correct"],
        Object.entries(variants.groups).map(([label, r]) => [label, r.images, percent(r.detection_rate),
          percent(r.region_ready_rate), percent(r.surface_accuracy), percent(r.side_accuracy)])));
    content.append(breakdown);
  }
  if (fingertipReport) {
    const panel = element("details");
    const current = fingertipReport.current.datasets;
    const before = fingertipReport.before?.datasets;
    panel.append(element("summary", "Fingertip localization and gate audit"),
      element("p", "Reference circles on COCO photos mark visible tips. Dashed circles mark annotated occlusions. Hand detection remains a separate stage.", "muted"),
      element("p", `Median visible-tip error on ${current["coco-hand"].localized_tip_references} paired points · ${number(current["coco-hand"].median_paired_raw_tip_error_px)} px raw · ${number(current["coco-hand"].median_localized_tip_error_px)} px after localization.`, "muted"),
      table(["Input", "Previously normalized", "Currently normalized"], [
        ["Henna photo", before?.["open-images"]?.generated_crops, current["open-images"].generated_crops],
        ["Sample photos", before?.smoke?.generated_crops, current.smoke.generated_crops],
        ["11k Hands dorsal captures", before?.["11k-hands"]?.crops_from_dorsal_images, current["11k-hands"].crops_from_dorsal_images],
        ["COCO annotated occluded tips", before?.["coco-hand"]?.crops_for_annotated_occlusions, current["coco-hand"].crops_for_annotated_occlusions],
      ]));
    for (const [id, conditions] of Object.entries(fingertipReport.current.closeup_controls)) {
      panel.append(element("p", `Close-up ${id} · ${conditions.gaussian_blur_4px.generated_crops || 0} pads after 4 px blur · ${conditions.quarter_size.generated_crops || 0} after downscaling to one quarter.`, "muted"));
    }
    content.append(panel);
  }
  if (alignmentReport) {
    const alignment = element("details");
    const study = alignmentReport.controlled_rotations;
    alignment.append(element("summary", "Crop alignment and rotation retries"),
      element("p", `Repeatability on ${study.originals} held-out 11k Hands photos. Each rotated crop is compared with the same photo in its original orientation.`, "muted"),
      table(["Applied rotation", "Detected", "Ready", "Comparable crops", "Median angle drift", "Median gray difference"],
        Object.entries(study.angles).sort(([left], [right]) => Number(left) - Number(right)).map(([angle, run]) => {
          const r = run.summary;
          return [`${angle}°`, r.detected, r.ready, r.comparable_pairs, `${number(r.angle_error_deg)}°`,
            `${number(r.mean_abs_gray_difference)} / 255`];
        })),
      element("p", "Retry was tested on whole images where the Balanced scan found zero hands. The crop comparison used dataset boxes to choose a location.", "muted"),
      table(["Dataset", "Images retried", "Hands labeled", "Rotation matches", "Unmatched rotation boxes", "Annotation-guided matches"],
        Object.entries(alignmentReport.rotation_retry).map(([name, run]) => {
          const r = run.summary;
          return [name === "open-images" ? "Open Images" : "HaGRID", r.images, r.labeled_hands,
            r.rotation_matches, r.rotation_unmatched, r.annotation_assisted_matches];
        })));
    content.append(alignment);
  }
}

photo.addEventListener("change", () => {
  const source = photo.files[0];
  if (!source) return;
  const limit = Number(photo.dataset.maxMib);
  const uploadError = byId("upload-error");
  uploadError.hidden = source.size <= limit * 1024 * 1024;
  if (!uploadError.hidden) {
    uploadError.textContent = `This image exceeds the ${limit} MiB upload limit.`;
    photo.value = "";
    return;
  }
  photoRequest?.abort();
  currentSample = undefined;
  byId("sample-info").hidden = true;
  byId("sample-version").hidden = true;
  sample.selectedIndex = -1;
  const url = new URL(location.href);
  url.searchParams.delete("dataset");
  url.searchParams.delete("sample");
  history.replaceState(null, "", url);
  showImage(source, source.name);
});
dataset.addEventListener("change", () => selectDataset());
group.addEventListener("change", () => { updateSamples(); loadSample(); });
sample.addEventListener("change", loadSample);
for (const [id, step] of [["previous", -1], ["next", 1]]) {
  byId(id).addEventListener("click", () => {
    const index = sample.selectedIndex === -1 ? (step > 0 ? 0 : sample.length - 1)
      : (sample.selectedIndex + step + sample.length) % sample.length;
    sample.selectedIndex = index;
    loadSample();
  });
}
profile.addEventListener("change", () => {
  profileHint();
  analyze(analyzedCrop);
});
byId("overlay-controls").addEventListener("change", renderOverlay);
image.addEventListener("load", fitImage);
new ResizeObserver(fitImage).observe(preview.parentElement);
window.addEventListener("resize", fitImage);
zoom.addEventListener("click", () => {
  const native = preview.classList.toggle("native");
  zoom.setAttribute("aria-pressed", String(native));
  zoom.textContent = native ? "Fit" : "1:1";
  fitImage();
});
function startSelection(mode) {
  const enabled = selectionMode !== mode;
  clearSelection();
  if (enabled) {
    setSelecting(mode);
    status.textContent = mode === "texture" ? "Drag around the skin or texture you want to inspect."
      : "Drag a rectangle around the hand.";
  }
}

function startScaleCalibration() {
  const enabled = selectionMode !== "scale";
  clearSelection();
  if (!enabled) {
    renderOverlay();
    return;
  }
  scaleControls.hidden = false;
  referenceLength.value = "";
  setSelecting("scale");
  status.textContent = "Drag along a visible object with a known physical length.";
}

function referenceLinePixels(line) {
  const [first, second] = line;
  return Math.hypot(
    (second[0] - first[0]) * image.naturalWidth,
    (second[1] - first[1]) * image.naturalHeight,
  );
}

function updateScaleButton() {
  const lengthMm = Number(referenceLength.value);
  applyScaleButton.disabled = !pendingScaleLine || !Number.isFinite(lengthMm) || lengthMm <= 0
    || referenceLinePixels(pendingScaleLine) < 1;
}

function applyScaleCalibration() {
  if (applyScaleButton.disabled || !pendingScaleLine) return;
  const referenceLengthPx = referenceLinePixels(pendingScaleLine);
  const referenceLengthMm = Number(referenceLength.value);
  scaleCalibration = {referenceLengthPx, referenceLengthMm, line: pendingScaleLine};
  pendingScaleLine = undefined;
  scaleControls.hidden = true;
  setSelecting();
  renderOverlay();
  analyze(analyzedCrop);
}

selectArea.addEventListener("click", () => startSelection("hand"));
inspectPadButton.addEventListener("click", () => startSelection("texture"));
calibrateScaleButton.addEventListener("click", startScaleCalibration);
referenceLength.addEventListener("input", updateScaleButton);
applyScaleButton.addEventListener("click", applyScaleCalibration);
cancelScaleButton.addEventListener("click", () => { clearSelection(); renderOverlay(); });
analyzeArea.addEventListener("click", () => {
  if (!crop) return;
  selection.hidden = true;
  analyze(crop);
});
byId("clear-area").addEventListener("click", () => { clearSelection(); analyze(); });
tryRotation.addEventListener("click", () => analyze(analyzedCrop, true));

function point(event) {
  const {left, top, width, height} = image.getBoundingClientRect();
  const clamp = value => Math.min(1, Math.max(0, value));
  return [clamp((event.clientX - left) / width), clamp((event.clientY - top) / height)];
}

preview.addEventListener("pointerdown", event => {
  if (!preview.classList.contains("selecting") || !event.isPrimary || event.button !== 0) return;
  event.preventDefault();
  preview.setPointerCapture(event.pointerId);
  start = point(event);
  if (selectionMode === "scale") {
    pendingScaleLine = [start, start];
    renderOverlay();
    return;
  }
  crop = undefined;
  selection.hidden = true;
  analyzeArea.disabled = true;
});
preview.addEventListener("pointermove", event => {
  if (!start || !preview.hasPointerCapture(event.pointerId)) return;
  const [x, y] = point(event);
  if (selectionMode === "scale") {
    pendingScaleLine = [start, [x, y]];
    renderOverlay();
    return;
  }
  crop = [Math.min(start[0], x), Math.min(start[1], y), Math.max(start[0], x), Math.max(start[1], y)];
  const [left, top, right, bottom] = crop;
  Object.assign(selection.style, {left: `${left * 100}%`, top: `${top * 100}%`,
    width: `${(right - left) * 100}%`, height: `${(bottom - top) * 100}%`});
  selection.hidden = false;
});
preview.addEventListener("pointerup", event => {
  if (!start || !preview.hasPointerCapture(event.pointerId)) return;
  start = undefined;
  if (selectionMode === "scale") {
    if (!pendingScaleLine || referenceLinePixels(pendingScaleLine) < 1) {
      pendingScaleLine = undefined;
      setSelecting("scale");
      status.textContent = "Draw a longer reference line.";
    } else {
      setSelecting();
      status.textContent = "Enter the reference length in millimeters, then apply the scale.";
      updateScaleButton();
    }
    renderOverlay();
    return;
  }
  if (!crop || crop[0] === crop[2] || crop[1] === crop[3]) { clearSelection(); return; }
  const mode = selectionMode;
  setSelecting();
  if (mode === "texture") {
    inspectSelectedPad(crop);
  } else {
    analyzeArea.disabled = false;
    status.textContent = "Area selected.";
  }
});
preview.addEventListener("pointercancel", clearSelection);
byId("download").addEventListener("click", () => {
  if (!result && !padResult) return;
  const data = padResult ? {...result, selected_pad: padResult} : result;
  const payload = JSON.stringify(data, (key, value) => key === "preview" ? undefined : value, 2);
  const url = URL.createObjectURL(new Blob([payload], {type: "application/json"}));
  const link = element("a");
  link.href = url;
  link.download = `${currentSample?.id || file.name?.replace(/\.[^.]+$/, "") || "scan"}-analysis.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function startPage() {
  profileHint();
  byId("benchmark-link").hidden = true;
  fetch("/api/benchmark").then(response => response.ok ? response.json() : null).then(payload => {
    report = payload;
    renderBenchmark();
    if (result && currentSample) {
      renderStages();
      renderOverlay();
    }
  }).catch(() => {});
  fetch("/api/benchmark/11k-full").then(response => response.ok ? response.json() : null).then(payload => {
    full11k = payload;
    if (report) renderBenchmark();
  }).catch(() => {});
  fetch("/api/benchmark/fingertips").then(response => response.ok ? response.json() : null).then(payload => {
    fingertipReport = payload;
    if (report) renderBenchmark();
  }).catch(() => {});
  fetch("/api/benchmark/texture").then(response => response.ok ? response.json() : null).then(payload => {
    textureReport = payload;
    if (report) renderBenchmark();
  }).catch(() => {});
  fetch("/api/benchmark/alignment").then(response => response.ok ? response.json() : null).then(payload => {
    alignmentReport = payload;
    if (report) renderBenchmark();
  }).catch(() => {});
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) return;
    catalog = await response.json();
    const entries = Object.entries(catalog).map(([key, value]) => [key, `${value.name} · ${value.samples.length}`]);
    if (!entries.length) return;
    options(dataset, entries);
    byId("sample-picker").hidden = false;
    const query = new URLSearchParams(location.search);
    const requested = query.get("dataset");
    dataset.value = catalog[requested] ? requested : catalog.smoke ? "smoke" : entries[0][0];
    if (file) { updateSamples(); return; }
    selectDataset(query.get("sample"));
  } catch {
    byId("sample-info").textContent = "Local dataset catalog is unavailable.";
  }
}
startPage();
