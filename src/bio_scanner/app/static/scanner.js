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
  partial_pad_only: "Crop follows the smaller exposed pad",
};
const chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
  [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0]];
const displayView = view => ({palmar: "Palm", dorsal: "Back of hand", unknown: "Unknown"})[view] || "—";
const percent = value => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
const number = value => value == null ? "—" : new Intl.NumberFormat(undefined, {maximumFractionDigits: 2}).format(value);
const reasonText = codes => codes.map(code => reasons[code] || code).join(" · ");

let catalog = {};
let currentSample;
let currentDataset;
const section = location.pathname.replace(/\/+$/, "") === "/controlled" ? "controlled" : "wild";
byId(section === "controlled" ? "page-controlled" : "page-wild").setAttribute("aria-current", "page");
byId("controlled-note").hidden = section !== "controlled";
let file;
let previewUrl;
let photoRequest;
let scanRequest;
let result;
let padResult;
let cropSearchJobs = new WeakMap();
let cropSearchQueue = [];
let activeCropSearch;
let searchOutline;
let inspectedCrop;
let padRequest;
let selectedCropMode;
let selectedCandidateRecord;
let photoSearchJobs = [];
let followBestPhotoResult = true;
let queueingPhotoSearch = false;
let automaticPhotoSearch = false;
let applyingCropSearch;
const appliedSearches = new WeakMap();
let activeHand = 0;
let focusedRegion;
let focusedPartial;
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
  if (padResult?.selected_source_crop?.polygon) {
    shape("polygon", {
      points: padResult.selected_source_crop.polygon.map(point => `${point.x},${point.y}`).join(" "),
    }, "line roi focus");
  } else if (padResult) {
    shape("rect", padResult.analysis_area, "line roi focus");
  }
  if (searchOutline) shape("polygon", {points: searchOutline.map(point => point.join(",")).join(" ")},
    "line search-outline");
  if (!result) {
    renderScaleLine(width, height);
    return;
  }
  const {analysis_area: area} = result;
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
      shape("rect", {x: x * width, y: y * height, width: w * width, height: h * height}, "line truth");
    });
  }
  if (checked("regions")) {
    (result.partial_fingertips || []).forEach((region, index) => {
      const focus = index === focusedPartial ? " focus" : "";
      const points = region.polygon.map(({x, y}) => `${x},${y}`).join(" ");
      const {x, y} = region.tip_position;
      const scale = width / Math.max(1, image.clientWidth);
      shape("polygon", {points}, `line roi partial${focus}`);
      shape("circle", {cx: x, cy: y, r: (focus ? 5.5 : 4) * scale}, `tip-location partial${focus}`);
      if (focus) {
        shape("text", {x: x + 7 * scale, y: y - 6 * scale, "font-size": 13 * scale},
          "tip-label").textContent = `Candidate ${index + 1}`;
      }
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
    }
  });
  renderScaleLine(width, height);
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

const svgNamespace = "http://www.w3.org/2000/svg";
const patchLabels = {
  supported: "Cross-scale agreement",
  candidate: "Single-scale evidence",
  faint: "Faint cross-scale signal",
  unconfirmed: "No verified repetition",
  too_small: "No complete 24 × 24 window",
};

function svgMark(parent, tag, attributes, contents) {
  const mark = document.createElementNS(svgNamespace, tag);
  for (const [key, value] of Object.entries(attributes)) mark.setAttribute(key, value);
  if (contents !== undefined) mark.textContent = contents;
  parent.append(mark);
  return mark;
}

function versionFigure(title, source, area) {
  const figure = element("figure", undefined, "image-comparison-card");
  const imageWrap = element("div", undefined, "review-image");
  imageWrap.style.setProperty("--image-width", `${Math.min(36, 22 * area.width / area.height)}rem`);
  const img = element("img");
  img.src = source;
  img.alt = title;
  imageWrap.append(img);
  figure.append(element("strong", title), imageWrap);
  return {figure, imageWrap, img};
}

function spatialReview(area, source, versions, patches, supportOverlay, selectPatch, lighting) {
  const view = element("div", undefined, "spatial-review");
  const original = versionFigure("Original color", source, area);
  const processed = versionFigure("Processed view", source, area);
  const modes = {
    best: ["Best found · " + (versions.bestLabel || "Unenhanced"), versions.best, "Best eligible processing, checked against the full source-window grid."],
    lighting_stack: ["Lighting stack + sharpening", versions.lighting_stack, "Adds gentle sharpening after the lighting stack."],
    exposure: ["Step 1 · Exposure and shading", versions.exposure, "Lifts shadows and levels slow illumination changes with bounded gain."],
    local_contrast: ["Lighting stack", versions.local_contrast, "Exposure and shading → light denoising → local contrast (CLAHE)."],
    gray: ["Grayscale", versions.gray, "The channel used for frequency measurements."],
    lighting: ["Lighting correction", versions.lighting, "Subtracts slow shading and increases the contrast of small features."],
    contrast: ["Contrast stretch", versions.contrast, "Maps the 1st and 99th intensity percentiles to black and white."],
    sharpened: ["Sharpening", versions.sharpened, "Amplifies fine edges, including noise and compression artifacts."],
  };
  const transform = element("select");
  transform.setAttribute("aria-label", "Image transformation");
  for (const [key, [label, url]] of Object.entries(modes)) {
    if (url) transform.add(new Option(label, key));
  }
  transform.value = versions.best ? "best" : versions.local_contrast ? "local_contrast" : versions.lighting ? "lighting" : "gray";
  const caption = element("figcaption", undefined, "muted");
  const updatePreview = () => {
    const [label, url, description] = modes[transform.value];
    processed.img.src = url;
    processed.img.alt = label;
    caption.textContent = description;
  };
  processed.figure.replaceChild(transform, processed.figure.firstChild);
  processed.figure.append(caption);
  transform.addEventListener("change", updatePreview);
  updatePreview();

  const plots = [original.imageWrap, processed.imageWrap].map(imageWrap => {
    const svg = svgMark(imageWrap, "svg", {viewBox: `${area.x} ${area.y} ${area.width} ${area.height}`, "aria-hidden": true});
    const marks = patches.map((patch, index) => {
      const item = svgMark(svg, "g", {class: `patch-mark ${patch.status}`});
      svgMark(item, "rect", {x: patch.x, y: patch.y, width: patch.size_px, height: patch.size_px});
      svgMark(item, "text", {x: patch.x + patch.size_px / 2, y: patch.y + patch.size_px / 2,
        "font-size": Math.min(patch.size_px * .55, area.width / 19)}, index + 1);
      item.addEventListener("click", () => selectPatch(index));
      return item;
    });
    return {svg, marks};
  });
  const toggle = element("input");
  toggle.type = "checkbox";
  toggle.checked = true;
  toggle.addEventListener("change", () => plots.forEach(({svg}) => svg.toggleAttribute("hidden", !toggle.checked)));
  const label = element("label", toggle, "texture-toggle");
  label.append(" Show analysis windows");
  label.hidden = !patches.length;
  original.figure.append(element("figcaption", `${area.width} × ${area.height} source px${Math.max(area.width, area.height) > 768
    ? " · scaled preview" : ""}`, "muted"));
  if (lighting) original.figure.append(element("p",
    `Median luminance ${number(lighting.median_luminance)}/255 · ${percent(lighting.near_black_fraction)} near black · ${percent(lighting.near_white_fraction)} near white`, "muted"));
  const overlays = element("div", label, "image-overlays");
  if (supportOverlay) {
    const maps = [original.imageWrap, processed.imageWrap].map(wrap => {
      const map = element("img", undefined, "support-overlay");
      map.src = supportOverlay;
      map.alt = "";
      map.hidden = true;
      wrap.insertBefore(map, wrap.lastChild);
      return map;
    });
    const toggleCoverage = element("input");
    toggleCoverage.type = "checkbox";
    toggleCoverage.addEventListener("change", () => maps.forEach(map => { map.hidden = !toggleCoverage.checked; }));
    const areaLabel = element("label", toggleCoverage, "texture-toggle");
    areaLabel.append(" Show area with support");
    overlays.append(areaLabel);
  }
  view.append(original.figure, processed.figure, overlays);
  return {view, highlight: index => plots.forEach(({marks}) =>
    marks.forEach((mark, i) => mark.classList.toggle("active", i === index)))};
}

function grayCanvas(encoded, size, label) {
  const canvas = element("canvas");
  canvas.width = canvas.height = size;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  const context = canvas.getContext("2d");
  const image = context.createImageData(size, size);
  const values = atob(encoded);
  for (let index = 0; index < values.length; index++) {
    image.data.set([values.charCodeAt(index), values.charCodeAt(index), values.charCodeAt(index), 255], index * 4);
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

function patchImage(patch) {
  const size = patch.size_px;
  const image = element("div", grayCanvas(patch.gray_pixels, size, "Original luminance pixels in the selected window"), "patch-image");
  const profile = patch.spectrum.profile;
  if (!profile) return image;
  const svg = svgMark(image, "svg", {viewBox: `0 0 ${size} ${size}`, "aria-hidden": true});
  profile.lines.forEach(([first, last], index) =>
    svgMark(svg, "line", {x1: first[0] + .5, y1: first[1] + .5, x2: last[0] + .5, y2: last[1] + .5,
      class: index === 2 ? "transect representative" : "transect"}));
  const toggle = element("input");
  toggle.type = "checkbox";
  toggle.checked = true;
  toggle.addEventListener("change", () => svg.toggleAttribute("hidden", !toggle.checked));
  const label = element("label", toggle, "texture-toggle");
  label.append(" Show transects");
  const wrap = element("div", image);
  wrap.append(label);
  if (patch.ridge_preview_pixels) {
    const enhance = element("input");
    enhance.type = "checkbox";
    enhance.addEventListener("change", () => {
      const canvas = enhance.checked
        ? grayCanvas(patch.ridge_preview_pixels, size, "Ridge-guided Gabor preview")
        : grayCanvas(patch.gray_pixels, size, "Original luminance pixels in the selected window");
      image.replaceChild(canvas, image.firstElementChild);
    });
    const enhanceLabel = element("label", enhance, "texture-toggle");
    enhanceLabel.append(" Show ridge-guided Gabor preview");
    wrap.append(enhanceLabel);
  }
  return wrap;
}

function fourierImage(spectrum) {
  const {size_px: size, fft_peak_xy: peak} = spectrum;
  const image = element("div", grayCanvas(spectrum.log_power, size, "2D Fourier power with the selected peak pair marked"), "patch-image");
  const svg = svgMark(image, "svg", {viewBox: "0 0 100 100", "aria-hidden": true});
  const center = 50 + 50 / size;
  svgMark(svg, "path", {d: `M0 ${center}H100M${center} 0V100`, class: "fft-axes"});
  if (peak) {
    for (const sign of [-1, 1]) {
      svgMark(svg, "circle", {cx: center + 100 * sign * peak[0], cy: center + 100 * sign * peak[1], r: 4, class: "fft-peak"});
    }
  }
  return image;
}

function spectralPlot({series, end, yTicks, xTicks, xLabel, yLabel, band, marker}) {
  const plot = document.createElementNS(svgNamespace, "svg");
  plot.setAttribute("viewBox", "0 0 420 172");
  plot.setAttribute("role", "img");
  plot.setAttribute("aria-label", `${yLabel} by ${xLabel}`);
  const mark = (tag, attrs, content) => svgMark(plot, tag, attrs, content);
  const left = 46, width = 355, top = 20, bottom = 130;
  const min = yTicks[0], max = yTicks.at(-1);
  const x = v => left + v / end * width;
  const y = v => bottom - (v - min) / (max - min) * (bottom - top);
  if (band) mark("rect", {x: x(band[0]), y: top, width: x(band[1]) - x(band[0]), height: bottom - top, class: "ridge-band"});
  for (const tick of yTicks) {
    mark("line", {x1: left, x2: left + width, y1: y(tick), y2: y(tick), class: "plot-grid"});
    mark("text", {x: left - 6, y: y(tick) + 4, "text-anchor": "end"}, tick);
  }
  mark("path", {d: `M${left} ${top}V${bottom}H${left + width}`, class: "spectrum-axis"});
  for (const tick of xTicks) mark("text", {x: x(tick), y: bottom + 16, "text-anchor": "middle"}, tick);
  mark("text", {x: left, y: 11}, yLabel);
  mark("text", {x: left + width / 2, y: 167, "text-anchor": "middle"}, xLabel);
  for (const {values, step, style} of series) {
    const points = values.map((value, i) => `${x(i * step).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
    mark("polyline", {points, class: `plot-series ${style}`});
  }
  if (marker != null) mark("line", {x1: x(marker), x2: x(marker), y1: top, y2: bottom,
    class: "ridge-frequency"});
  return plot;
}

function spectralCard(title, content, caption, className = "") {
  const card = element("figure", undefined, className);
  card.append(element("strong", title), content, element("figcaption", caption, "muted"));
  return card;
}

function patchReview(patch) {
  const content = element("div", undefined, "patch-review");
  const {ridge, spectrum, status, trial_frequency_cycles_per_px: trial} = patch;
  const statusText = `${patchLabels[status]} · ${patch.size_px} × ${patch.size_px} native px · source (${patch.x}, ${patch.y})`;
  content.append(element("p", statusText, status === "supported" ? "ready" : "muted"));
  if (ridge) {
    const physical = ridge.period_mm == null ? "" : ` · ${ridge.frequency_cycles_per_mm} cycles/mm · ${ridge.period_mm} mm spacing`;
    content.append(element("p", `${ridge.period_px} px between ridges · ${ridge.frequency_cycles_per_px.toFixed(3)} cycles/px · ${ridge.direction_deg}° ridge direction${physical}`));
  }
  content.append(element("p", `${patch.agreeing_transects}/5 transects passed the repeat test · ${patch.band_contrast.toFixed(2)} gray levels of band contrast · ${percent(patch.directional_band_fraction)} of band power near the 2D peak`, "muted"));
  if (!spectrum) return content;
  const panels = element("div", undefined, "spectral-panels");
  panels.append(spectralCard("Source pixels", patchImage(patch),
    "The bright line locates the intensity trace. The plots always read the source pixels.", "source-patch"));
  const profile = spectrum.profile;
  if (profile) {
    const end = (profile.gray.length - 1) * profile.step_px;
    const levels = [...profile.gray, ...profile.fit];
    const low = 5 * Math.floor(Math.min(...levels) / 5);
    const high = Math.max(low + 10, 5 * Math.ceil(Math.max(...levels) / 5));
    const grayPlot = spectralPlot({series: [{values: profile.gray, step: profile.step_px, style: "observed"},
      {values: profile.fit, step: profile.step_px, style: "fitted"}],
      end, yTicks: [low, Math.round((low + high) / 2), high], xTicks: [0, 1, 2, 3, 4].map(i => Number((i * end / 4).toFixed(1))),
      xLabel: "Distance along center line (source px)", yLabel: "Gray level"});
    panels.append(spectralCard("Gray values across the window", grayPlot,
      "Solid blue shows measured intensity. Dashed amber shows a repeating wave fitted to that trace."));
    const frequency = spectralPlot({series: [{values: profile.power_db, step: profile.frequency_step, style: "observed"}],
      end: .5, yTicks: [-50, -40, -30, -20, -10, 0], xTicks: [0, .1, .2, .3, .4, .5],
      xLabel: "Spatial frequency (cycles/source px)", yLabel: "Relative power (dB)", band: spectrum.ridge_band_cycles_per_px,
      marker: ridge?.frequency_cycles_per_px ?? trial});
    panels.append(spectralCard("Directional frequency", frequency, ridge
      ? "The vertical marker gives the measured rate. Higher frequencies mean closer lines."
      : "The marker shows the tested peak. The transects provided insufficient evidence."));
  } else {
    panels.append(element("p", "This window has no measurable structure in the search band.", "muted"));
  }
  const fourier = spectralCard("2D Fourier power", fourierImage(spectrum),
    "The center is low frequency. Paired peaks indicate stripes perpendicular to their direction. Brighter means more power.", "fft-patch");
  panels.insertBefore(fourier, panels.children[2] ?? null);
  content.append(panels);
  return content;
}

function regionReview(area, source, versions, quality, lighting) {
  const section = element("section", undefined, "region-review");
  const patches = quality?.patches ?? [];
  const diagnostics = element("div", undefined, "patch-diagnostics");
  const picker = element("div", undefined, "button-group analysis-windows");
  function selectPatch(index) {
    comparison.highlight(index);
    [...picker.children].forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    diagnostics.replaceChildren(patchReview(patches[index]));
  }
  const comparison = spatialReview(area, source, versions, patches, quality?.support_overlay, selectPatch, lighting);
  section.append(element("h3", "Image comparison"), comparison.view);
  if (!quality) return section;

  section.append(element("h3", "Spectral quality"));
  const coverage = quality.tested_windows ? percent(quality.supported_area_fraction) : "—";
  const scale = quality.pixels_per_mm == null ? "Unavailable" : `${number(quality.pixels_per_mm)} px/mm`;
  const scaleNote = quality.scale_method === "mediapipe_world_landmarks" ? "Uncalibrated landmark estimate"
    : quality.pixels_per_mm == null ? "Draw a scale line to use mm" : "Calibrated from reference line";
  const metrics = element("dl", undefined, "quality-metrics");
  const faint = quality.faint_windows ? ` · ${quality.faint_windows} faint windows also agreed` : "";
  const coverageNote = quality.corroborated_windows && quality.supported_area_fraction === 0
    ? "Local windows agree. Mapping also requires a stable center within a window."
    : `${percent(quality.sampled_area_fraction)} of the region sampled by window centers`;
  for (const [label, value, note] of [
    ["Periodicity", patchLabels[quality.status], `${quality.corroborated_windows} of ${quality.tested_windows} windows had strong agreement${faint}`],
    ["Mapped area", coverage, coverageNote],
    ["Image scale", scale, scaleNote],
  ]) {
    const metric = element("div");
    metric.append(element("dt", label), element("dd", value), element("dd", note, "muted"));
    metrics.append(metric);
  }
  section.append(metrics);
  const spacing = quality.supported_spacing_px;
  if (spacing) section.append(element("p", `Median spacing ${spacing.median} px across agreeing windows. Middle half ${spacing.p25}–${spacing.p75} px.`, "muted"));
  if (patches.length) {
    const labels = {supported: "Agrees", candidate: "Tentative", faint: "Faint", unconfirmed: "Unverified"};
    patches.forEach((patch, index) => {
      const button = element("button", `${index + 1} · ${labels[patch.status]}`);
      button.type = "button";
      button.addEventListener("click", () => selectPatch(index));
      picker.append(button);
    });
    picker.setAttribute("role", "group");
    picker.setAttribute("aria-label", "Analysis window");
    section.append(picker, diagnostics);
    selectPatch(0);
  }
  return section;
}

function enhancementStudyView(study) {
  if (!study) return;
  const details = element("details", undefined, "enhancement-study");
  details.id = "enhancement-study-results";
  const source = study.source_quality;
  const sourceLabel = source
    ? `${patchLabels[source.status] || source.status} · ${source.corroborated_windows} supported of ${source.tested_windows} windows`
    : "Source spectral assessment unavailable";
  details.append(element("summary", `Automatic enhancement comparison · ${study.method_count} methods · ${sourceLabel}`));
  details.append(element("p",
    `${study.analysis_size_px.join(" × ")} px analysis raster · ${number(study.analysis_scale)}× source scale. ` +
    "The method set ran automatically; source-guided methods require corroborated source ridges and unavailable models are identified.",
    "muted"));
  details.append(element("p", study.warning, "review-text"));
  const grid = element("div", undefined, "enhancement-grid");
  const preservationLabels = {
    "source-consistent": "Source reference windows match",
    "source-dominated": "Source detail mostly retained · some output remains unverified",
    partial: "Some source patterns preserved",
    "not-preserved": "Source pattern not preserved",
    "possible-new-structure": "Possible new structure",
    "no-source-reference": "No source pattern to compare",
    "not-comparable": "Not comparable at source scale",
  };
  for (const method of study.methods) {
    const card = element("article", undefined, "enhancement-card");
    card.append(element("strong", method.label), element("p", method.source, "muted"));
    if (method.preview) {
      const image = element("img");
      image.src = method.preview;
      image.alt = `${method.label} preview`;
      image.loading = "lazy";
      image.decoding = "async";
      card.append(image);
    } else {
      card.append(element("p", method.reason, method.status === "unavailable" ? "review-text" : "muted"));
    }
    if (method.comparison) {
      const comparison = method.comparison;
      card.append(element("p", preservationLabels[comparison.preservation] || comparison.preservation,
        comparison.preservation === "possible-new-structure" ? "review-text" : "muted"));
      if (comparison.retained_source_area_fraction != null) card.append(element("p",
        `Mapped area: ${percent(comparison.retained_source_area_fraction)} retained source · ${percent(comparison.lost_source_area_fraction)} changed source · ${percent(comparison.unmatched_output_area_fraction)} unverified output.`, "muted"));
      if (comparison.compared_windows) card.append(element("p", `${comparison.compared_windows} fixed source windows checked across the crop.`, "muted"));
      if (comparison.source_reference_windows) {
        const ratios = comparison.windows.map(row => row.frequency_ratio).filter(value => value != null);
        const correlations = comparison.windows.map(row => row.band_correlation).filter(value => value != null);
        const angles = comparison.windows.map(row => row.direction_delta_deg).filter(value => value != null);
        const median = values => {
          if (!values.length) return "—";
          const sorted = [...values].sort((a, b) => a - b);
          const middle = Math.floor(sorted.length / 2);
          return number(sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2);
        };
        card.append(element("p",
          `Matching source windows ${comparison.matched_source_windows}/${comparison.source_reference_windows}` +
          ` (${comparison.source_supported_windows} strongly supported)` +
          ` · median spacing ratio ${median(ratios)} · direction change ${median(angles)}°` +
          ` · band correlation ${median(correlations)}`,
          "muted"));
      }
      if (comparison.newly_periodic_windows) {
        card.append(element("p", `${comparison.newly_periodic_windows} windows became periodic without a confirmed source pattern; ${comparison.newly_corroborated_windows || 0} agree across window sizes, ${comparison.unmatched_corroborated_windows || 0} fail the original-waveform check.`,
          "review-text"));
      } else if (comparison.reason) {
        card.append(element("p", comparison.reason, "muted"));
      }
    }
    if (method.status === "ready" && method.selection_eligible !== true) {
      card.append(element("p", `Excluded from automatic selection · ${method.selection_reason || "This output is not comparable at the source scale."}`, "review-text"));
    }
    const quality = method.nfiq2;
    if (quality) {
      const value = quality.status === "scored" ? `NFIQ 2 · ${quality.score}/100${method.selection_eligible === true ? "" : " · diagnostic only"}`
        : `NFIQ 2 · ${quality.status.replaceAll("-", " ")}${quality.reason ? ` · ${quality.reason}` : ""}`;
      card.append(element("p", value, "muted"));
    }
    grid.append(card);
  }
  details.append(grid);
  return details;
}

function nfiqScoreValue(quality) {
  return quality?.status === "scored" && Number.isFinite(quality.score) ? quality.score : null;
}

function nfiqScoreText(quality, fallback) {
  const score = nfiqScoreValue(quality);
  if (score !== null) return `${number(score)}/100`;
  if (quality?.status === "not-comparable") return "Not comparable · resampled/generated pixels";
  if (quality?.detail?.includes("FRFXLL_ERR_FB_TOO_SMALL_AREA")) {
    return "Not scored · too few minutiae or ridge foreground";
  }
  if (quality?.status === "rejected") return "Rejected by FingerJet";
  const reason = quality?.reason || fallback;
  return reason ? `Not scored · ${reason}` : `Not scored · ${quality?.status?.replaceAll("-", " ") || "unavailable"}`;
}

function updateEnhancementSummary(study) {
  const summary = byId("enhancement-live-summary");
  summary.replaceChildren();
  summary.hidden = !study;
  if (!study) return;

  const sourceScore = nfiqScoreValue(study.source_nfiq2);
  const sameScale = study.methods.filter(method => method.status === "ready" && method.scale_kind === "same-scale");
  const scoredCount = sameScale.filter(method => nfiqScoreValue(method.nfiq2) !== null).length;
  const rows = [[study.analysis_scale < 1 ? "Unenhanced analysis raster" : "Unenhanced source", nfiqScoreText(study.source_nfiq2), "—", "—", "Original"]];
  for (const method of study.methods) {
    const score = nfiqScoreValue(method.nfiq2);
    const delta = sourceScore !== null && score !== null
      ? `${score - sourceScore > 0 ? "+" : ""}${number(score - sourceScore)}`
      : sourceScore === null && score !== null ? "Source unscored" : "—";
    const check = method.comparison;
    const retained = check?.source_reference_windows ? `${check.matched_source_windows}/${check.source_reference_windows}` : "—";
    rows.push([method.label, nfiqScoreText(method.nfiq2, method.reason || method.status), delta, retained, method.selection_eligible === true ? "Eligible" : "Diagnostic only"]);
  }

  const note = sourceScore === null
    ? "The source could not be scored, so there is no numeric before/after delta. A method score alone does not prove recovered detail."
    : "Δ is the processed score minus the source score. A score change alone does not prove that lost image detail was recovered.";
  const scoreDetails = element("details", undefined, "enhancement-score-details");
  scoreDetails.append(
    element("summary", `NFIQ 2 outcomes · ${scoredCount}/${sameScale.length} same-scale methods scored`),
    table(["Processing", "NFIQ 2", "Δ vs source", "Source windows retained", "Selection"], rows),
  );
  const link = element("a", `View all ${study.method_count} methods and ridge-preservation checks`);
  link.href = "#enhancement-study-results";
  link.addEventListener("click", () => {
    const details = byId("enhancement-study-results");
    if (details) details.open = true;
  });
  summary.append(element("h3", "Enhancement results for this crop"));
  const methodById = new Map(study.methods.map(method => [method.id, method]));
  const qualityFor = id => id === "raw" ? study.source_nfiq2 : methodById.get(id)?.nfiq2;
  const sharpening = element("details");
  sharpening.append(element("summary", "Does sharpening help this crop?"),
    table(["Processing", "Without sharpening", "With sharpening"], [
      ["Grayscale", "raw", "unsharp-mask"],
      ["Lighting correction, sharpen last", "lighting-before-sharpen", "lighting-stack"],
      ["Ridge-scale contrast, sharpen first", "ridge-local-contrast", "sharpen-then-ridge"],
    ].map(([label, before, after]) => [label, nfiqScoreText(qualityFor(before)), nfiqScoreText(qualityFor(after))])));
  const calibrated = sameScale.find(method => method.id === "ridge-local-contrast");
  if (calibrated) {
    const check = calibrated.comparison;
    summary.append(element("p", `Raw: ${nfiqScoreText(study.source_nfiq2)} · Ridge-scale local contrast: ${nfiqScoreText(calibrated.nfiq2)}. ` +
      `${check.matched_source_windows}/${check.source_reference_windows} sampled source patterns retained.`));
  }
  summary.append(
    element("p", `${study.method_count} methods ran automatically and sequentially. NFIQ 2 is applied to every source-scale method when supported ridges and a valid scale are available; upscaling is not comparable.`),
    sharpening, scoreDetails,
    element("p", note, "muted"),
    link,
  );
}

function nfiqQuality(quality) {
  const panel = element("section", undefined, "nfiq-quality");
  panel.append(element("h3", "NFIQ 2 quality"));
  const statuses = {
    needs_scale: quality.capture === "contact_scan" ? "Scan resolution unavailable" : "No measured scale or corroborated ridge spacing",
    too_small: "Rescaling would leave an empty crop",
    too_large: "Crop too large at the scoring scale",
    no_pad_crop: "No fingertip outline available to score",
    no_ridge_support: "No corroborated ridge spacing in this review crop",
    dorsal: "The visible surface is the back of the hand",
    clipped: "Initial alignment crosses an edge. Automatic search tries in-frame crops.",
    unavailable: "NFIQ 2 tool unavailable",
    rejected: "NFIQ 2 rejected this input",
    engine_error: "NFIQ 2 could not score this input",
  };
  const readings = quality.lighting_corrected
    ? [["Unenhanced", quality], ["Lighting corrected", quality.lighting_corrected]]
    : [[null, quality]];
  if (quality.local_contrast) readings.push(["Ridge-scale local contrast", quality.local_contrast]);
  for (const [label, reading] of readings) {
    const insufficientArea = reading.detail?.includes("FRFXLL_ERR_FB_TOO_SMALL_AREA");
    const value = reading.status === "scored" ? `${reading.score} / 100`
      : insufficientArea ? "FingerJet found too few minutiae or too little ridge foreground" : statuses[reading.status];
    if (label) panel.append(element("h4", label));
    panel.append(element("p", value, reading.status === "scored" ? "nfiq-score" : "review-text"));
    if (reading.fingerjet_minutiae != null) {
      panel.append(element("p", `FingerJet detected ${reading.fingerjet_minutiae} candidate minutiae (ridge endings or forks).`, "muted"));
    }
    if (reading.detail && !insufficientArea) panel.append(element("p", reading.detail, "muted"));
  }
  if (quality.source_size_px) {
    const sizes = [`${quality.source_size_px.map(number).join(" × ")} source px`];
    if (quality.input_size_px) sizes.push(quality.scale_method === "ridge_spacing"
      ? `${quality.input_size_px.map(number).join(" × ")} px after ridge normalization`
      : `${quality.input_size_px.map(number).join(" × ")} px at ${quality.input_ppi} PPI`);
    if (quality.resampling && quality.resampling !== "native") sizes.push(quality.resampling);
    panel.append(element("p", sizes.join(" · "), "muted"));
  }
  if (quality.scale_method === "ridge_spacing") {
    panel.append(element("p", `Observed median spacing ${number(quality.ridge_spacing_px.median)} source px (middle 50%: ${number(quality.ridge_spacing_px.p25)}–${number(quality.ridge_spacing_px.p75)} px). Normalized to ${quality.nominal_ridge_period_px} px between ridges for scoring. Physical scale is unknown.`, "muted"));
  } else if (quality.source_ppi != null) {
    const method = {reference_line: "reference-line calibration", scan_metadata: "scan metadata",
      mediapipe_world_landmarks: "uncalibrated landmark estimate"}[quality.scale_method] || quality.scale_method;
    panel.append(element("p", `Source scale ${number(quality.source_ppi)} PPI · ${method}`, "muted"));
  }
  if (quality.supported_area_fraction != null) {
    panel.append(element("p", `Spectral check found stable ridge texture in ${percent(quality.supported_area_fraction)} of the analyzed area.`, "muted"));
  }
  if (quality.experimental) panel.append(element("p", "Experimental photo assessment. NIST calibrated the score on contact scans at 500 PPI.", "muted"));
  return panel;
}

function opticalReference() {
  return (dataset.value === "fingerprint-reference" && currentSample?.group === "Optical scan")
    || (dataset.value === "reference-matching" && currentSample?.capture_type === "contact_scan");
}

function searchResults(panel, result, job) {
  const {best, attempts, scored} = result;
  panel.replaceChildren(element("p", `${scored} of ${attempts.length} variants scored`, "muted"));
  if (best) {
    const variant = `${best.crop} · ${best.processing}${best.edge_adjusted ? " · fitted to image edge" : ""}`;
    const sizes = `${best.source_size_px.map(number).join(" × ")} source px · ${best.input_size_px.join(" × ")} scoring px`;
    const figure = cropFigure("Best scoring input", best.preview, `${variant} · ${sizes}`);
    const images = element("div", figure, "crop-panels surface-panels");
    const locate = element("button", "Show best crop in original photo");
    locate.type = "button";
    locate.addEventListener("click", () => {
      searchOutline = best.polygon;
      renderOverlay();
      image.scrollIntoView({block: "center", inline: "center"});
    });
    if (best.scale_method === "mediapipe_world_landmarks") {
      panel.append(element("p", "Experimental score using hand-landmark scale. The source crop lacks corroborated ridge spacing.", "review-text"));
    }
    const applied = appliedSearches.get(padResult) === job;
    const orientation = job?.fingerUp
      ? best.rotation_delta_deg === 0 ? "Finger-up alignment" : `${number(best.rotation_delta_deg)}° from finger-up alignment`
      : `${number(best.rotation_delta_deg)}° from seed angle`;
    const apply = element("button", applied ? "Best crop is driving analysis below" : "Use best crop for analysis & enhancements");
    apply.type = "button";
    apply.disabled = applied;
    apply.addEventListener("click", () => { void applyBestCrop(job); });
    panel.append(
      element("p", `Best tested score · ${best.score} / 100 · ${orientation}`, "nfiq-score"),
      images, locate, apply,
    );
  } else {
    panel.append(element("p", "NFIQ 2 returned no score for these variants.", "review-text"));
  }
  const details = element("details");
  const rows = [...attempts].sort((a, b) => (b.score ?? -1) - (a.score ?? -1));
  details.append(element("summary", `All ${attempts.length} variants`),
    table(["Crop", "Rotation", "Processing", "Ridge pitch", "Source px", "Scoring px", "Spectral support", "NFIQ 2"],
      rows.map(row => [
        `${row.crop}${row.edge_adjusted ? " · edge fitted" : ""}`,
        job?.fingerUp
          ? row.rotation_delta_deg === 0 ? "Finger-up alignment" : `${number(row.rotation_delta_deg)}° from finger-up`
          : `${number(row.rotation_delta_deg)}° from seed`,
        row.processing, row.target_ridge_period_px,
        row.source_size_px?.map(number).join(" × "), row.input_size_px?.join(" × "), percent(row.supported_area_fraction),
        row.status === "scored" ? `${row.score} / 100`
          : row.detail?.includes("FRFXLL_ERR_FB_TOO_SMALL_AREA") ? "Insufficient FingerJet features" : row.status.replaceAll("_", " "),
      ])));
  panel.append(details);
}

function enqueueCropSearch(record, rectangle, contactScan = false, fingerUp = false) {
  const existing = cropSearchJobs.get(record);
  if (existing) return existing;
  const query = new URLSearchParams({rectangle: rectangle.join(",")});
  if (contactScan) query.set("contact_scan", "true");
  if (scaleCalibration) {
    query.set("reference_length_px", scaleCalibration.referenceLengthPx);
    query.set("reference_length_mm", scaleCalibration.referenceLengthMm);
  }
  const fallbackPpi = record.nfiq2?.fallback_landmark_ppi
    ?? (record.nfiq2?.scale_method === "mediapipe_world_landmarks" ? record.nfiq2.source_ppi : undefined);
  if (!scaleCalibration && !contactScan && fallbackPpi) {
    query.set("landmark_ppi", fallbackPpi);
  }
  const job = {
    record, query, source: file, seed_crop: {
      center_x_px: rectangle[0], center_y_px: rectangle[1], width_px: rectangle[2],
      height_px: rectangle[3], angle_deg: rectangle[4],
    }, contactScan, fingerUp, status: "Waiting for crop search…",
  };
  const handIndex = result?.hands.findIndex(hand => hand.regions.includes(record)) ?? -1;
  const partialIndex = result?.partial_fingertips.indexOf(record) ?? -1;
  if ((handIndex >= 0 && record.kind === "fingertip") || partialIndex >= 0) {
    job.handIndex = Math.max(0, handIndex);
    job.regionIndex = handIndex >= 0 ? result.hands[handIndex].regions.indexOf(record) : undefined;
    job.partialIndex = partialIndex >= 0 ? partialIndex : undefined;
    job.label = handIndex >= 0 ? `Hand ${handIndex + 1} · ${record.name}` : record.name;
    job.state = "queued";
    photoSearchJobs.push(job);
  }
  cropSearchJobs.set(record, job);
  cropSearchQueue.push(job);
  return job;
}

function updateCropSearch(job) {
  if (!job.output) return;
  if (job.record.nfiq_search) {
    searchResults(job.output, job.record.nfiq_search, job);
  } else {
    const feedback = element("p", job.status, "muted");
    feedback.setAttribute("role", "status");
    job.output.replaceChildren(feedback);
  }
}

function activeCropSearchMode(job) {
  if (selectedCropMode === "candidate" && job.record === selectedCandidateRecord) return "candidate";
  if (selectedCropMode === "manual" && job.record === padResult && !padResult.selected_source_crop) return "manual";
  return undefined;
}

async function inspectSearchedCrop(job, signal) {
  if (job.inspection) return job.inspection;
  if (job.inspectionPromise) return job.inspectionPromise;
  const best = job.record.nfiq_search?.best;
  const sourceCrop = best?.source_crop ?? job.seed_crop;
  const query = new URLSearchParams({rectangle: [sourceCrop.center_x_px, sourceCrop.center_y_px,
    sourceCrop.width_px, sourceCrop.height_px, sourceCrop.angle_deg].join(",")});
  for (const key of ["contact_scan", "landmark_ppi", "reference_length_px", "reference_length_mm"]) {
    if (job.query.has(key)) query.set(key, job.query.get(key));
  }
  job.inspectionPromise = (async () => {
    const response = await fetch(`/api/inspect-candidate?${query}`, {method: "POST", body: job.source, signal});
    const payload = await response.json();
    if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Crop inspection failed.");
    payload.selected_source_crop = {...payload.selected_source_crop,
      label: job.label || job.record.name || "Selected area", crop_variant: best?.crop ?? "Original candidate crop",
      processing: best?.processing, search_score: best?.score, search_scale_method: best?.scale_method,
      rotation_delta_deg: best?.rotation_delta_deg ?? 0, finger_up: job.fingerUp, search_applied: Boolean(best)};
    if (signal?.aborted || job.source !== file) return;
    appliedSearches.set(payload, job);
    job.inspection = payload;
    return payload;
  })();
  try { return await job.inspectionPromise; }
  finally { job.inspectionPromise = undefined; }
}

async function applyBestCrop(job) {
  if (!job || !job.record.nfiq_search) return;
  const mode = activeCropSearchMode(job);
  if (!mode || job.source !== file || appliedSearches.get(padResult) === job || applyingCropSearch === job) return;
  const controller = new AbortController();
  padRequest?.abort();
  padRequest = controller;
  applyingCropSearch = job;
  try {
    const payload = await inspectSearchedCrop(job, job.controller?.signal || controller.signal);
    if (!payload || controller.signal.aborted || mode !== activeCropSearchMode(job) || job.source !== file) return;
    padResult = payload;
    inspectedCrop = undefined;
    analysis.hidden = false;
    renderStages();
    renderOverlay();
  } catch (error) {
    if (!controller.signal.aborted) status.textContent = error.message;
  } finally {
    if (applyingCropSearch === job) applyingCropSearch = undefined;
  }
}

function bestPhotoJob(handIndex) {
  const completed = photoSearchJobs.filter(job => job.state === "complete" && job.inspection
    && (handIndex === undefined || job.handIndex === handIndex && job.partialIndex === undefined));
  const rank = job => {
    const best = job.inspection.best_result;
    return [best.source_supported ? best.score != null && job.record.geometry_eligible === true ? 0 : 1 : best.score == null ? 3 : 2,
      -(best.score ?? -1), -best.source_support];
  };
  return completed.sort((a, b) => {
    const first = rank(a), second = rank(b);
    return first[0] - second[0] || first[1] - second[1] || first[2] - second[2];
  })[0];
}

// The downloaded report and collection runner export this actual UI selection.
// No second score/crop selector is implemented by the batch runner.
function automaticPhotoResult() {
  const job = bestPhotoJob();
  const best = job?.inspection?.best_result;
  const geometry = job?.record.geometry_eligible === true;
  const group = !job ? "nothing_found" : best.source_supported
    ? best.score != null && geometry ? "review_first" : "possible_detail" : "weak_candidate";
  return {
    state: result?.automatic_search?.state ?? (result && !automaticPhotoSearch ? "complete" : undefined),
    review_group: group,
    best_result: best || null,
    source_crop: job?.inspection?.selected_source_crop || null,
    label: job?.label || null,
    geometry_eligible: geometry,
    hand_index: job?.handIndex, region_index: job?.regionIndex, partial_index: job?.partialIndex,
    hands: result?.hands.length || 0,
    fingertip_regions: result?.automatic_search?.total_candidates ?? (result
      ? result.hands.reduce((n, hand) => n + hand.regions.filter(r => r.kind === "fingertip").length, 0) + result.partial_fingertips.length : 0),
    candidates: result?.automatic_search?.candidates || [],
    failed: result?.automatic_search?.failed || 0,
  };
}

function showPhotoJob(job) {
  if (!job?.inspection || job.source !== file) return;
  padRequest?.abort();
  activeHand = job.handIndex;
  focusedRegion = job.regionIndex;
  focusedPartial = job.partialIndex;
  selectedCandidateRecord = job.record;
  selectedCropMode = "candidate";
  padResult = job.inspection;
  inspectedCrop = undefined;
  applyingCropSearch = undefined;
  renderStages();
  renderOverlay();
}

function updatePhotoSearch() {
  const panel = byId("automatic-photo-search");
  panel.hidden = !automaticPhotoSearch || !result;
  if (panel.hidden) return;
  const total = result.hands.reduce((sum, hand) => sum + hand.regions.filter(r => r.kind === "fingertip").length, 0)
    + result.partial_fingertips.length;
  const complete = photoSearchJobs.filter(job => job.state === "complete").length;
  const failed = photoSearchJobs.filter(job => job.state === "failed").length;
  const skipped = total - photoSearchJobs.length;
  const done = complete + failed === photoSearchJobs.length;
  panel.dataset.state = done ? failed ? "partial" : "complete" : "running";
  byId("automatic-search-status").textContent = `${done ? "Search finished" : "Searching all hands"} · ${complete}/${photoSearchJobs.length} crops analyzed` +
    (skipped ? ` · ${skipped} candidates have no searchable pad` : "") + (failed ? ` · ${failed} failed` : "") +
    (done ? " · image orientations 0°, 90°, 180°, 270° checked." : " · crop rotations and all enhancement methods run automatically.");
  result.automatic_search = {state: panel.dataset.state, total_candidates: total, completed: complete, failed, skipped,
    candidates: photoSearchJobs.map(job => ({label: job.label, hand_index: job.handIndex, region_index: job.regionIndex,
      partial_index: job.partialIndex, state: job.state, error: job.state === "failed" ? job.status : undefined,
      geometry_eligible: job.record.geometry_eligible === true,
      best_result: job.inspection?.best_result, source_crop: job.inspection?.selected_source_crop,
      variants_tested: job.record.nfiq_search?.attempts.length}))};
  const best = bestPhotoJob();
  const reading = best?.inspection.best_result;
  byId("automatic-search-best").textContent = best
    ? `Best found: ${best.label} · ${reading.method} · ${reading.score == null ? "no numeric score" : `NFIQ 2 ${reading.score}/100`}` +
      (reading.source_supported ? " · supported source detail" : " · weak source detail; inspect with care") +
      (best.record.geometry_eligible === true ? "" : " · pad outline/pose unconfirmed")
    : done ? "No searchable finger pad was found in this image." : "No completed crop yet.";
  byId("show-best-result").disabled = !best;
  byId("show-best-result").textContent = followBestPhotoResult ? "Following best result" : "Show best found";
  for (const button of stages.querySelectorAll(".fingertip-card")) {
    const job = cropSearchJobs.get(button.regionRecord);
    const badge = button.querySelector(".candidate-search-state");
    if (!badge) continue;
    const value = job?.inspection?.best_result;
    badge.textContent = job ? value ? `${job === best ? "Best found · " : ""}${value.score == null ? "No score" : `NFIQ 2 ${value.score}/100`} · ${value.method}`
      : job.state === "failed" ? "Search failed" : job.state === "searching" ? "Analyzing…" : "Waiting for full search"
      : "No searchable pad; landmark remains available";
    if (value) {
      const method = job.inspection.enhancement_study.methods.find(method => method.id === value.method_id);
      const img = button.querySelector("img");
      if (img && method?.preview) img.src = method.preview;
    }
  }
}

byId("show-best-result").addEventListener("click", () => {
  followBestPhotoResult = true;
  showPhotoJob(bestPhotoJob());
  updatePhotoSearch();
});

async function runNextCropSearch() {
  if (queueingPhotoSearch || activeCropSearch || !cropSearchQueue.length) return;
  const job = cropSearchQueue.shift();
  const controller = new AbortController();
  job.controller = controller;
  activeCropSearch = job;
  job.state = "searching";
  updatePhotoSearch();
  job.status = "Testing crop sizes, positions, rotations and scoring scales…";
  updateCropSearch(job);
  try {
    const response = await fetch(`/api/nfiq2/search?${job.query}`, {method: "POST", body: job.source, signal: controller.signal});
    const payload = await response.json();
    if (controller.signal.aborted) return;
    if (response.ok) {
      job.record.nfiq_search = payload;
      if (automaticPhotoSearch && photoSearchJobs.includes(job)) {
        await inspectSearchedCrop(job, controller.signal);
        if (controller.signal.aborted || job.source !== file) return;
        job.state = "complete";
        if (followBestPhotoResult) showPhotoJob(bestPhotoJob());
        else if (activeCropSearchMode(job) === "candidate") await applyBestCrop(job);
      } else if (activeCropSearchMode(job) === "candidate") await applyBestCrop(job);
    } else {
      job.state = "failed";
      job.status = typeof payload.detail === "string" ? payload.detail : "Crop search failed.";
    }
    updateCropSearch(job);
  } catch (error) {
    if (!controller.signal.aborted) {
      job.state = "failed";
      job.status = `Could not finish crop search: ${error.message}`;
      updateCropSearch(job);
    }
  } finally {
    if (activeCropSearch === job) {
      activeCropSearch = undefined;
      updatePhotoSearch();
      runNextCropSearch();
    }
  }
}

function nfiqSearch(record, rectangle, contactScan = false, fingerUp = false) {
  const panel = element("section", undefined, "nfiq-search");
  const job = enqueueCropSearch(record, rectangle, contactScan, fingerUp);
  job.output = element("div");
  panel.append(element("h4", "Automatic crop search"), job.output);
  if (fingerUp) {
    panel.append(element("p", "The fingertip is aligned to point up; NFIQ 2 also tests rotations of ±12° and ±25°.", "muted"));
  }
  updateCropSearch(job);
  const index = cropSearchQueue.indexOf(job);
  if (index > 0) cropSearchQueue.unshift(...cropSearchQueue.splice(index, 1));
  runNextCropSearch();
  return panel;
}

function fingertipSearchRectangle(region) {
  const aligned = region.alignment;
  if (!region.nfiq2 || region.nfiq2.status === "dorsal") return;
  const estimated = region.landmark_review_area;
  if ((!aligned?.to_source || region.location !== "outlined") && estimated && Math.min(estimated.width, estimated.height) >= 8) {
    return [estimated.x + estimated.width / 2, estimated.y + estimated.height / 2, estimated.width, estimated.height, 0];
  }
  if (!aligned?.to_source || Math.min(region.width_px, region.height_px) < 8) return;
  const [a, b, c, d, e, f] = aligned.to_source;
  const x = aligned.width / 2, y = aligned.height / 2;
  return [a * x + b * y + c, d * x + e * y + f, region.width_px, region.height_px,
    Math.atan2(d, a) * 180 / Math.PI];
}

function queueFingertipSearches() {
  const regions = [...result.hands.flatMap(hand => hand.regions.filter(region => region.kind === "fingertip")), ...result.partial_fingertips];
  for (const region of regions) {
    const rectangle = fingertipSearchRectangle(region);
    if (rectangle) {
      enqueueCropSearch(region, rectangle, region.nfiq2.capture === "contact_scan", region.kind === "fingertip");
    }
  }
  queueingPhotoSearch = false;
  updatePhotoSearch();
  runNextCropSearch();
}

function resetCropSearches() {
  cropSearchQueue = [];
  photoSearchJobs = [];
  followBestPhotoResult = true;
  queueingPhotoSearch = false;
  automaticPhotoSearch = false;
  byId("automatic-photo-search").hidden = true;
  cropSearchJobs = new WeakMap();
  activeCropSearch?.controller.abort();
  activeCropSearch = undefined;
  searchOutline = undefined;
}

function renderCropStages(container, region, fingerprintName, landmarkPpi) {
  container.replaceChildren();
  if (!region) return;
  if (!region.source_crop?.preview || !region.preview) {
    if (region.kind === "fingertip") {
      container.append(element("h3", `${region.name} · landmark estimate`),
        element("p", "A dashed point marks the estimate. The source outline could not be verified.", "muted"));
    }
    const area = region.landmark_review_area;
    if (area) {
      const inspect = element("button", `Analyze texture at estimated ${region.name.toLowerCase()}`);
      inspect.type = "button";
      inspect.addEventListener("click", () => {
        const {width, height} = result.image;
        inspectSelectedPad(
          [area.x / width, area.y / height, (area.x + area.width) / width, (area.y + area.height) / height],
          landmarkPpi,
        );
      });
      container.append(inspect);
    }
    if (region.nfiq2) container.append(nfiqQuality(region.nfiq2));
    return;
  }
  const {source_crop: source, alignment: aligned, normalization: normalized} = region;
  container.append(element("h3", `${region.name} crop stages`));
  if (region.kind === "fingertip" && !fingerprintName && region.reasons.length) {
    container.append(element("p", `Review crop · ${reasonText(region.reasons)}`, "review-text"));
  }
  container.append(element("p", regionMeasurement(region), "muted"));
  if (region.nfiq2) {
    const quality = nfiqQuality(region.nfiq2);
    const rectangle = fingertipSearchRectangle(region);
    if (rectangle && !(currentSample && catalog?.[currentDataset]?.fingerprints === false)) {
      quality.append(nfiqSearch(region, rectangle, region.nfiq2.capture === "contact_scan", true));
    }
    container.append(quality);
  }
  if (fingerprintName && normalized?.preview) {
    const png = cropFigure("Fingerprint PNG", normalized.preview,
      `${fingerprintName} · ${normalized.width} × ${normalized.height} px · transparent outside the crop`,
      `Fingerprint PNG from ${fingerprintName}`);
    png.classList.add("fingerprint-output");
    const save = element("a", "Download normalized PNG");
    save.href = normalized.preview;
    save.download = `${fingerprintName.toLowerCase().replace(" · ", "-").replaceAll(" ", "-")}-fingerprint.png`;
    png.append(save);
    container.append(png);
  }
  const showNormalized = normalized?.preview && !fingerprintName;
  const panels = element("div", undefined, showNormalized ? "crop-panels" : "crop-panels surface-panels");
  const margin = region.crop_scale > 1 ? ` · +${Math.round((region.crop_scale - 1) * 100)}% width and height` : "";
  const diagnostics = [
    ["Source crop", source.preview, `${source.width} × ${source.height} px in the original image`],
    ["Aligned crop", region.preview, rotationCaption(
      aligned, source, margin,
    )],
  ];
  if (showNormalized) {
    const scale = normalized.scale >= 1 ? "upsampled" : "downsampled";
    diagnostics.push(["Normalized crop", normalized.preview,
      `${normalized.width} × ${normalized.height} px grayscale · ${scale} ${number(normalized.scale)}×`]);
  }
  for (const [title, preview, caption] of diagnostics) {
    panels.append(cropFigure(title, preview, caption, `${title} of ${region.name.toLowerCase()}`));
  }
  if (region.review_previews) {
    container.append(regionReview(source, source.preview, region.review_previews, region.texture?.spectral_quality, region.lighting));
    const geometry = element("details");
    geometry.append(element("summary", "Crop geometry"), panels);
    container.append(geometry);
  } else {
    container.append(panels);
  }
  if (region.sharpened?.preview) {
    const comparison = element("details");
    const pair = element("div", undefined, "crop-panels surface-panels");
    pair.append(cropFigure("Original aligned", region.preview, "Lossless preview"),
      cropFigure("Sharpened aligned", region.sharpened.preview, "Preview only. Screening measures the inner pad before sharpening."));
    comparison.append(element("summary", "Compare sharpening"), pair);
    container.append(comparison);
  }
}

function renderPadResult(container = stages) {
  if (!padResult) return;
  const {analysis_area: area, source, sharpened, lighting_corrected: corrected, review_previews: previews, texture, lighting} = padResult;
  const selectedCrop = padResult.selected_source_crop;
  const panel = element("section", undefined, "stage full-stage");
  panel.id = "selected-crop-analysis";
  panel.append(element("h3", selectedCropMode === "candidate" ? "Selected fingertip crop analysis" : "Selected area texture"));
  container.append(panel);
  if (selectedCrop) {
    const rotation = selectedCrop.rotation_delta_deg
      ? ` · ${number(selectedCrop.rotation_delta_deg)}° from ${selectedCrop.finger_up ? "finger-up alignment" : "seed orientation"}`
      : selectedCrop.finger_up ? " · finger-up alignment" : " · original orientation";
    panel.append(element("p",
      `${selectedCrop.label} · ${selectedCrop.crop_variant}${selectedCrop.processing ? ` · ${selectedCrop.processing}` : ""} · ${number(selectedCrop.width_px)} × ${number(selectedCrop.height_px)} source px${rotation}`,
      "muted"));
    if (selectedCrop.search_score != null) {
      panel.append(element("p", `Crop-search NFIQ 2 · ${selectedCrop.search_score} / 100 · ${selectedCrop.search_scale_method === "mediapipe_world_landmarks" ? "landmark-estimated scale, unconfirmed ridge spacing" : "experimental selection only"}`,
        "review-text"));
    } else {
      panel.append(element("p", "No searched crop variant scored; the detected source crop is used.", "review-text"));
    }
  }
  const bestResult = padResult.best_result;
  if (bestResult) panel.append(element("p", `${bestResult.score == null ? "Original shown" : "Best eligible result"} · ${bestResult.method} · ${bestResult.score == null ? "No validated quality score" : `NFIQ 2 ${bestResult.score}/100`}`, "nfiq-score"));
  if (bestResult && !bestResult.source_supported) panel.append(element("p", bestResult.reason, "review-text"));
  if (padResult.nfiq2) {
    const quality = nfiqQuality(padResult.nfiq2);
    if (!selectedCrop && selectedCropMode === "manual") {
      quality.append(nfiqSearch(padResult, [area.x + area.width / 2, area.y + area.height / 2,
        area.width, area.height, 0], padResult.nfiq2.capture === "contact_scan"));
    }
    panel.append(quality);
  }
  const comparisonRecord = padResult, comparisonFile = file;
  const comparisonCrop = selectedCrop
    ? [selectedCrop.center_x_px, selectedCrop.center_y_px, selectedCrop.width_px, selectedCrop.height_px, selectedCrop.angle_deg]
    : [area.x + area.width / 2, area.y + area.height / 2, area.width, area.height, 0];
  panel.append(BioReferences.panel(comparisonRecord, {file: comparisonFile, crop: comparisonCrop,
    contactScan: opticalReference(), scale: scaleCalibration,
    isCurrent: () => file === comparisonFile && padResult === comparisonRecord}));
  const enhancementStudy = enhancementStudyView(padResult.enhancement_study);
  updateEnhancementSummary(padResult.enhancement_study);
  if (enhancementStudy) panel.append(enhancementStudy);
  const bestMethod = padResult.enhancement_study?.methods.find(method => method.id === bestResult?.method_id);
  panel.append(regionReview(area, source.preview, {...previews, sharpened: sharpened.preview, lighting: corrected.preview,
    best: bestMethod?.preview || previews.gray || source.preview, bestLabel: bestResult?.method},
    texture.spectral_quality, lighting));
  if (Math.max(area.width, area.height) <= 512) {
    const save = element("a", "Download selected pixels as PNG");
    save.href = source.preview;
    save.download = "selected-texture.png";
    panel.append(element("p", save));
  }
}

function fingertipCard(region, label, eligible) {
  const card = element("button", undefined, "region-card fingertip-card");
  card.regionRecord = region;
  card.append(element("span", "Waiting for full search", "candidate-search-state muted"));
  card.type = "button";
  card.append(element("strong", label), element("span",
    eligible ? "Fingerprint PNG" : region.preview ? "Review crop" : region.landmark_review_area ? "Estimated review area" : "Landmark only", eligible ? "ready" : "review-text"));
  if (region.location_source) card.append(element("span", region.location_source, "muted"));
  const area = region.landmark_review_area;
  if (region.preview || area?.preview) {
    const image = element("img");
    image.src = region.preview || area.preview;
    image.alt = `${area ? "Estimated" : "Aligned"} ${label.toLowerCase()} crop`;
    card.append(image, element("span", `${number(region.width_px ?? area.width)} × ${number(region.height_px ?? area.height)} source px`, "muted"));
  }
  return card;
}

function renderFingertipCrops(hand, recovered) {
  const tips = hand?.regions.filter(region => region.kind === "fingertip") ?? [];
  if (!tips.length && !recovered.length) return;

  const inputs = hand?.fingerprint_inputs ?? [];
  const section = stage("Fingertip crops", [[inputs.length
    ? `Fingerprint PNGs from Hand ${activeHand + 1} · ${inputs.join(", ")}`
    : "No fingerprint PNGs available.", inputs.length ? "ready" : "muted"]], "full-stage");
  section.append(element("p",
    "Choose a fingertip to drive the NFIQ 2 and enhancement analysis below. The best searched crop uses original source pixels; scoring previews are not fed back.",
    "muted"));
  const inspector = element("section", undefined, "crop-stages");
  const locate = element("button", "Show in original photo");
  locate.type = "button";
  locate.addEventListener("click", () => {
    byId("overlay-controls").querySelector('input[value="regions"]').checked = true;
    renderOverlay();
    (overlay.querySelector(".tip-location.focus") ?? image).scrollIntoView({block: "center", inline: "center"});
  });
  const choices = [];
  const showSelection = () => {
    const selected = choices.find(item => item.partial ? item.index === focusedPartial : item.index === focusedRegion);
    choices.forEach(({button}) => button.setAttribute("aria-pressed", String(button === selected?.button)));
    const scale = hand?.scale_estimate;
    const landmarkPpi = scale?.method === "mediapipe_world_landmarks"
      ? scale.pixels_per_mm * 25.4 : undefined;
    if (padResult?.selected_source_crop && selectedCropMode === "candidate" && selected?.region === selectedCandidateRecord) {
      inspector.replaceChildren();
      renderPadResult(inspector);
      const original = element("details");
      const originalStages = element("div");
      original.append(element("summary", "Original detected crop · before crop search"), originalStages);
      original.addEventListener("toggle", () => {
        if (original.open) renderCropStages(originalStages, selected.region, selected.fingerprintName, landmarkPpi);
      });
      inspector.append(original);
    } else {
      renderCropStages(inspector, selected?.region, selected?.fingerprintName, landmarkPpi);
    }
    if (selected?.region.tip_position) inspector.prepend(element("div", locate, "locate-crop"));
  };

  function addGroup(title, group, partial) {
    if (!group.length) return;
    const heading = element("h4", title);
    const list = element("div", undefined, "region-grid");
    list.setAttribute("role", "group");
    list.setAttribute("aria-label", title);
    for (const [groupIndex, region] of group.entries()) {
      const index = partial ? groupIndex : hand.regions.indexOf(region);
      const eligible = !partial && inputs.includes(region.name);
      const button = fingertipCard(region, region.name, eligible);
      button.dataset.regionIndex = index;
      choices.push({button, region, index, partial, fingerprintName: eligible ? `Hand ${activeHand + 1} · ${region.name}` : undefined});
      button.addEventListener("click", () => {
        followBestPhotoResult = false;
        searchOutline = undefined;
        focusedPartial = partial ? index : undefined;
        focusedRegion = partial ? undefined : index;
        selectedCropMode = "candidate";
        selectedCandidateRecord = region;
        padRequest?.abort();
        padResult = undefined;
        inspectedCrop = undefined;
        applyingCropSearch = undefined;
        updateEnhancementSummary();
        byId("overlay-controls").querySelector('input[value="regions"]').checked = true;
        renderStages();
        renderOverlay();
      });
      list.append(button);
    }
    section.append(heading, list);
  }

  addGroup(`From Hand ${activeHand + 1} landmarks`, tips, false);
  addGroup("Recovered candidates · review only", recovered, true);
  if (focusedRegion === undefined && focusedPartial === undefined) {
    const initial = choices.find(item => item.fingerprintName) ??
      choices.find(({region}) => region.nfiq2?.status === "scored" || region.nfiq2?.lighting_corrected?.status === "scored" || region.nfiq2?.local_contrast?.status === "scored") ??
      choices.find(item => !item.partial && item.region.preview) ??
      choices.find(item => item.partial) ?? choices[0];
    if (initial.partial) focusedPartial = initial.index;
    else focusedRegion = initial.index;
  }
  const currentSelection = choices.find(item => item.partial
    ? item.index === focusedPartial : item.index === focusedRegion);
  if (selectedCropMode === undefined && currentSelection) {
    selectedCropMode = "candidate";
    selectedCandidateRecord = currentSelection.region;
  }
  section.append(inspector);
  showSelection();
  for (const {button, region, partial, index} of choices) {
    button.setAttribute("aria-pressed", String(
      selectedCropMode === "candidate" && region === selectedCandidateRecord
      && (partial ? index === focusedPartial : index === focusedRegion),
    ));
  }
  if (selectedCropMode === "candidate" && currentSelection) {
    const job = cropSearchJobs.get(currentSelection.region);
    if (job?.record.nfiq_search) void applyBestCrop(job);
  }

  const surface = hand?.regions.find(region => region.kind === "hand_surface");
  if (surface) {
    const debug = element("details");
    const diagnostic = element("div", undefined, "crop-stages");
    debug.append(element("summary", surface.texture ? "Inspect palm texture" : "Inspect hand surface"), diagnostic);
    debug.addEventListener("toggle", () => { if (debug.open) renderCropStages(diagnostic, surface); });
    section.append(debug);
  }
}

function renderCurrentUsefulness(failure) {
  const panel = byId("photo-usefulness");
  const cards = byId("photo-usefulness-cards");
  cards.replaceChildren();
  panel.hidden = !result?.usefulness && !padResult?.usefulness && !failure;
  if (panel.hidden) return;
  byId("photo-usefulness-title").textContent = `Current photo · ${byId("image-name").textContent}`;
  const counts = result?.usefulness?.groups;
  byId("photo-findings").textContent = result
    ? `${result.hands.length} hand(s) found · ${Object.values(counts || {}).reduce((a, b) => a + b, 0)} candidate crop(s) checked in the photo. ` +
      "Selecting another crop updates its assessment below; the whole-photo assessment keeps the initial detection results."
    : failure || "Selected area analysis";
  if (result?.usefulness) {
    cards.append(BioUsefulness.card(result.usefulness,
      result.mode === "selected_area" ? "Initial analysis of the selected area" : "Initial whole-photo analysis", selected => {
        const region = selected.partial_index != null ? result.partial_fingertips[selected.partial_index]
          : result.hands[selected.hand_index]?.regions[selected.region_index];
        if (!region) return;
        followBestPhotoResult = false;
        padRequest?.abort();
        activeHand = selected.hand_index ?? 0;
        focusedPartial = selected.partial_index;
        focusedRegion = selected.region_index;
        padResult = inspectedCrop = undefined;
        selectedCropMode = "candidate";
        selectedCandidateRecord = region;
        applyingCropSearch = undefined;
        byId("overlay-controls").querySelector('input[value="regions"]').checked = true;
        renderStages();
        renderOverlay();
        byId("analysis").scrollIntoView({block: "start"});
      }));
  }
  if (padResult?.usefulness) cards.append(BioUsefulness.card(padResult.usefulness, "Currently selected crop · outline needs human confirmation"));
  if (failure) cards.append(BioUsefulness.card({group: "analysis_failed", label: "Could not analyze", reason: failure}, "Current request"));
}

function renderStages() {
  renderCurrentUsefulness();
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
      followBestPhotoResult = false;
      const bestForHand = bestPhotoJob(index);
      if (bestForHand) {
        showPhotoJob(bestForHand);
        byId("hand-picker").children[index].focus();
        return;
      }
      padRequest?.abort();
      activeHand = index;
      focusedRegion = focusedPartial = undefined;
      padResult = inspectedCrop = undefined;
      selectedCropMode = undefined;
      selectedCandidateRecord = undefined;
      applyingCropSearch = undefined;
      updateEnhancementSummary();
      renderStages();
      byId("hand-picker").children[index].focus();
      renderOverlay();
    });
    handPicker.append(button);
  });

  const {analysis_area: area, hands, mode, detection} = result;
  const hand = hands[activeHand];
  renderFingertipCrops(hand, result.partial_fingertips ?? []);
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
  if (currentSample?.boxes) detected.push([`${currentSample.boxes.length} annotated hands`, "muted"]);
  stage("Detection & landmarks", detected, hand ? "" : "full-stage");
  if (hand) {
    const orientation = [
      [`${hand.handedness || "Unknown side"} · ${displayView(hand.surface.view)}`],
      [`Handedness score ${percent(hand.handedness_score)} · Palm frontality ${number(hand.surface.frontality)}`, "muted"],
    ];
    if (currentSample?.view) {
      orientation.push([`Dataset label · ${currentSample.side} · ${displayView(currentSample.view)}`, "muted"]);
    }
    stage("Surface & handedness", orientation);
  }
  if (selectedCropMode !== "candidate" || !padResult?.selected_source_crop) renderPadResult();
  updatePhotoSearch();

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
    balanced: "0.20 detection · 0.50 presence · grid + half frames · 0.10 fallback on miss",
  };
  byId("profile-info").textContent = settings[profile.value];
}

async function analyze(rectangle, rotateOnMiss = false) {
  if (!file) return;
  resetCropSearches();
  padRequest?.abort();
  padResult = inspectedCrop = undefined;
  selectedCropMode = undefined;
  selectedCandidateRecord = undefined;
  applyingCropSearch = undefined;
  updateEnhancementSummary();
  analyzedCrop = rectangle;
  scanRequest?.abort();
  const controller = new AbortController();
  scanRequest = controller;
  result = undefined;
  renderStages();
  overlay.replaceChildren();
  tryRotation.hidden = true;
  analysis.hidden = true;
  status.textContent = "Analyzing image…";
  const query = new URLSearchParams({profile: profile.value, previews: "true", all_rotations: "true"});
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
      analysis.hidden = false;
      renderCurrentUsefulness(status.textContent);
      return;
    }
    result = payload;
    automaticPhotoSearch = !(currentSample && catalog?.[currentDataset]?.fingerprints === false);
    queueingPhotoSearch = automaticPhotoSearch;
    tryRotation.hidden = true;
    activeHand = 0;
    focusedRegion = undefined;
    focusedPartial = undefined;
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
    if (scanRequest !== controller) return;
    if (currentSample && catalog?.[currentDataset]?.fingerprints === false) {
      // No photo in this dataset shows a fingerprint, so skip the NFIQ 2 crop search.
      status.textContent += " · hand detection only, fingertip analysis skipped";
      return;
    }
    queueFingertipSearches();
  } catch (error) {
    if (error.name !== "AbortError" && scanRequest === controller) {
      status.textContent = "Could not analyze the image.";
      analysis.hidden = false;
      renderCurrentUsefulness(status.textContent);
    }
  }
}

async function inspectSelectedPad(rectangle, fallbackPpi) {
  if (!file || !rectangle) return;
  const previousSearch = padResult && cropSearchJobs.get(padResult);
  if (previousSearch) {
    cropSearchQueue = cropSearchQueue.filter(job => job !== previousSearch);
    previousSearch.controller?.abort();
  }
  followBestPhotoResult = false;
  selectedCropMode = "manual";
  selectedCandidateRecord = undefined;
  applyingCropSearch = undefined;
  padResult = undefined;
  updateEnhancementSummary();
  renderStages();
  searchOutline = undefined;
  const controller = new AbortController();
  padRequest?.abort();
  padRequest = controller;
  selection.hidden = true;
  status.textContent = "Inspecting selected pixels…";
  const query = new URLSearchParams({crop: rectangle.join(",")});
  if (opticalReference()) query.set("contact_scan", "true");
  const landmarkPpi = fallbackPpi ?? handLandmarkPpiForArea(rectangle);
  if (!scaleCalibration && !opticalReference() && landmarkPpi) {
    query.set("landmark_ppi", landmarkPpi);
  }
  if (scaleCalibration) {
    query.set("reference_length_px", scaleCalibration.referenceLengthPx);
    query.set("reference_length_mm", scaleCalibration.referenceLengthMm);
  }

  function handLandmarkPpiForArea(rectangle) {
    if (!result || scaleCalibration || opticalReference()) return undefined;
    const [left, top, right, bottom] = rectangle;
    const x = (left + right) * 0.5 * result.image.width;
    const y = (top + bottom) * 0.5 * result.image.height;
    const hand = result.hands.find(({box}) =>
      x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height);
    const scale = hand?.scale_estimate;
    if (scale?.method !== "mediapipe_world_landmarks" || !Number.isFinite(scale.pixels_per_mm)) return undefined;
    return scale.pixels_per_mm * 25.4;
  }
  try {
    const response = await fetch(`/api/inspect-pad?${query}`, {method: "POST", body: file, signal: controller.signal});
    const payload = await response.json();
    if (controller.signal.aborted) return;
    if (!response.ok) {
      status.textContent = typeof payload.detail === "string" ? payload.detail : "Pad inspection failed.";
      return;
    }
    padResult = payload;
    inspectedCrop = rectangle;
    status.textContent = payload.enhancement_study
      ? `Enhancement comparison complete · ${payload.enhancement_study.method_count} methods · scores above, previews below`
      : result && !result.hands.length ? "No hands detected · selected texture inspected" : "Selected texture inspected";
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
  const inspectSample = byId("inspect-sample");
  inspectSample.hidden = !currentSample?.texture_crop && !opticalReference();
  inspectSample.textContent = opticalReference() ? "Score optical reference" : "Inspect reference crop";
  const enhancementHint = byId("enhancement-hint");
  enhancementHint.hidden = false;
  enhancementHint.textContent = "Choose Analyze texture, then drag around one fingerprint area. The score summary appears above; expand the method comparison below for previews and ridge checks.";
  preview.hidden = byId("controls").hidden = byId("overlay-controls").hidden = false;
  byId("empty").hidden = true;
  analyze();
}

function sampleLabel(item) {
  if (item.label) return item.label;
  if (item.original_id) return `${item.original_id} · ${item.group} ${item.group === "original" ? "" : item.level}`.trim();
  return `${item.id} · ${[item.view, item.side, item.group].filter(Boolean).join(" ")}`;
}

function options(select, entries) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
}

function updateSamples(id) {
  const items = catalog[dataset.value].samples;
  const [split, category, selection] = group.value.split(":");
  const filtered = items.filter(item => (!split || item.split === split) &&
    (!category || item.group === category || item.view === category) && (!selection || item.selection === selection));
  options(sample, filtered.map(item => [item.id, sampleLabel(item)]));
  if (id && filtered.some(item => item.id === id)) sample.value = id;
  byId("previous").disabled = byId("next").disabled = filtered.length < 2;
  window.dispatchEvent(new CustomEvent("collection-context", {detail: {
    dataset: dataset.value, name: catalog[dataset.value].name, filter: group.value,
    filterName: group.selectedOptions[0]?.textContent, total: filtered.length,

  }}));
}

function selectDataset(id, requestedFilter) {
  const items = catalog[dataset.value].samples;
  const filters = new Map([["", "All samples"]]);
  for (const item of items) {
    const split = item.split || "";
    if (split) filters.set(split, split === "holdout" ? "Held-out" : "Development");
    const category = item.group || item.view;
    if (category) filters.set(`${split}:${category}`, split ? `${filters.get(split)} · ${category}` : category);
    if (split && category && item.selection) {
      filters.set(`${split}:${category}:${item.selection}`, `${filters.get(split)} · ${category} · ${item.selection}`);
    }
  }
  options(group, [...filters]);
  byId("group-control").hidden = filters.size === 1;
  if (filters.has(requestedFilter)) group.value = requestedFilter;
  else if (!id && filters.has("holdout")) group.value = "holdout";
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
  byId("photo-usefulness").hidden = true;
  overlay.replaceChildren();
  status.textContent = "Loading dataset image…";
  const datasetName = dataset.value;
  try {
    const response = await fetch(`/api/samples/${datasetName}/${encodeURIComponent(item.id)}`, {signal: controller.signal});
    if (!response.ok) throw new Error("Dataset image unavailable");
    const source = await response.blob();
    if (controller.signal.aborted) return;
    currentSample = item;
    currentDataset = datasetName;
    photo.value = "";
    const handsOnly = catalog[datasetName].fingerprints === false
      ? "Hand detection showcase · no visible fingerprints, so fingertip analysis is skipped" : null;
    const info = [handsOnly, item.split === "holdout" ? "Held-out" : item.split,
      item.boxes ? `${item.boxes.length} annotated hands` : null, item.view && displayView(item.view)]
      .filter(Boolean).join(" · ");
    byId("sample-info").textContent = info;
    byId("sample-info").hidden = !info;
    const versions = {"open-images": "open-images-native", "open-images-native": "open-images",
      hagrid: "hagrid-native", "hagrid-native": "hagrid"};
    const alternate = item.paired_id ? datasetName : versions[datasetName];
    const pairedId = item.paired_id || item.id;
    const paired = catalog[alternate]?.samples.find(entry => entry.id === pairedId);
    const version = byId("sample-version");
    version.hidden = !paired;
    if (paired) {
      const link = version.querySelector("a");
      link.href = `${location.pathname}?${new URLSearchParams({dataset: alternate, sample: pairedId})}`;
      link.textContent = item.paired_id
        ? (item.texture_crop ? "Open native camera frame" : "Open paired normalized palm")
        : (datasetName.endsWith("-native") ? "Open smaller copy" : "Open higher-resolution copy");
    }
    const url = new URL(location.href);
    url.searchParams.set("dataset", datasetName);
    url.searchParams.set("sample", item.id);
    url.searchParams.delete("filter");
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
  url.searchParams.delete("filter");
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

async function applyScaleCalibration() {
  if (applyScaleButton.disabled || !pendingScaleLine) return;
  const referenceLengthPx = referenceLinePixels(pendingScaleLine);
  const referenceLengthMm = Number(referenceLength.value);
  scaleCalibration = {referenceLengthPx, referenceLengthMm, line: pendingScaleLine};
  pendingScaleLine = undefined;
  scaleControls.hidden = true;
  setSelecting();
  renderOverlay();
  const selectedPad = inspectedCrop;
  const scan = analyze(analyzedCrop);
  const request = scanRequest;
  const previousPadRequest = padRequest;
  await scan;
  if (selectedPad && result && scanRequest === request && padRequest === previousPadRequest) {
    await inspectSelectedPad(selectedPad);
  }
}

selectArea.addEventListener("click", () => startSelection("hand"));
inspectPadButton.addEventListener("click", () => startSelection("texture"));
byId("inspect-sample").addEventListener("click", () => {
  clearSelection();
  inspectSelectedPad(opticalReference() ? [0, 0, 1, 1] : currentSample?.texture_crop);
});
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
  const data = {...result, automatic_result: automaticPhotoResult(), ...(padResult ? {selected_pad: padResult} : {})};
  const imageFields = new Set(["preview", "review_previews", "gray_pixels", "ridge_preview_pixels", "log_power", "support_overlay"]);
  const payload = JSON.stringify(data, (key, value) => imageFields.has(key) ? undefined : value, 2);
  const url = URL.createObjectURL(new Blob([payload], {type: "application/json"}));
  const link = element("a");
  link.href = url;
  link.download = `${currentSample?.id || file.name?.replace(/\.[^.]+$/, "") || "scan"}-analysis.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function startPage() {
  profileHint();
  try {
    const response = await fetch(`/api/samples?section=${section}`);
    if (!response.ok) return;
    catalog = await response.json();
    const entries = Object.entries(catalog).map(([key, value]) => [key, `${value.name} · ${value.samples.length}`]);
    if (!entries.length) return;
    const categories = new Map();
    for (const [key, label] of entries) {
      const name = catalog[key].category;
      if (!categories.has(name)) categories.set(name, Object.assign(document.createElement("optgroup"), {label: name}));
      categories.get(name).append(new Option(label, key));
    }
    dataset.replaceChildren(...categories.values());
    byId("sample-picker").hidden = false;
    const query = new URLSearchParams(location.search);
    const requested = query.get("dataset");
    dataset.value = catalog[requested] ? requested : catalog.smoke ? "smoke" : entries[0][0];
    if (file || query.get("upload") === "1") { updateSamples(); return; }
    selectDataset(query.get("sample"), query.get("filter"));
  } catch {
    byId("sample-info").textContent = "Local dataset catalog is unavailable.";
  }
}
startPage();
