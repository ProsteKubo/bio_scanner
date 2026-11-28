/* Optional reference comparison of the currently selected source crop. */
window.BioReferences = (() => {
  const node = (tag, text, className) => {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = text;
    if (className) item.className = className;
    return item;
  };
  function panel(record, options) {
    const details = node('details'); details.id = 'reference-comparison';
    details.append(node('summary', 'Compare selected crop with references'));
    details.append(node('p', 'Raw source pixels · controlled optical gallery · similarity is separate from NFIQ quality.', 'muted'));
    const button = node('button', 'Compare with reference gallery');
    button.type = 'button'; button.id = 'reference-match';
    const output = node('div'); output.id = 'reference-match-result'; output.setAttribute('aria-live', 'polite');
    details.append(button, output);
    function render(result, target = output) {
      target.replaceChildren(node('p', result.verdict === 'reference_candidate' ? 'Reference candidate above threshold' :
        result.verdict === 'insufficient_material' ? 'Insufficient material for comparison' : 'Comparison inconclusive', 'nfiq-score'),
        node('p', result.reason, result.verdict === 'reference_candidate' ? 'muted' : 'review-text'));
      if (result.threshold != null) target.append(node('p', `${result.engine} · threshold ${result.threshold.toFixed(2)} · ${result.minutiae} minutiae · ${result.processing}`, 'muted'));
      if (result.self_references_excluded) target.append(node('p', 'The original image was excluded from its own reference candidates.', 'muted'));
      if (result.candidates?.length) {
        const list = node('ol');
        for (const candidate of result.candidates) list.append(node('li', `${candidate.reference} · similarity ${candidate.score.toFixed(2)}`));
        target.append(list);
      }
    }
    if (record.reference_comparison) render(record.reference_comparison);
    button.addEventListener('click', async () => {
      button.disabled = true; output.replaceChildren(node('p', 'Comparing selected source pixels…', 'muted'));
      const query = new URLSearchParams({rectangle: options.crop.join(',')});
      if (options.contactScan) query.set('contact_scan', 'true');
      if (options.scale) {
        query.set('reference_length_px', options.scale.referenceLengthPx);
        query.set('reference_length_mm', options.scale.referenceLengthMm);
      } else if (Number.isFinite(record.nfiq2?.implied_source_ppi)) query.set('nominal_ppi', record.nfiq2.implied_source_ppi);
      try {
        const response = await fetch(`/api/reference-match?${query}`, {method: 'POST', body: options.file});
        const result = await response.json();
        if (!options.isCurrent()) return;
        if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Reference comparison failed');
        record.reference_comparison = result;
        const current = details.isConnected ? output : document.getElementById('reference-match-result');
        if (current) render(result, current);
      } catch (error) {
        if (options.isCurrent()) output.replaceChildren(node('p', error.message, 'review-text'));
      } finally { button.disabled = false; }
    });
    return details;
  }
  return {panel};
})();
