// Run against the rebuilt app: PLAYWRIGHT_MODULE=/path/to/playwright node tests/browser_ui.cjs
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const base = process.env.BIO_UI_URL || 'http://127.0.0.1:8000';
const output = process.env.BIO_UI_OUTPUT || 'results/browser-refresh-repair';
const fresh = process.env.BIO_UI_FRESH === '1';
fs.mkdirSync(output, {recursive:true});

(async () => {
  const browser = await chromium.launch({headless:true});
  const results = [];
  try {
    for (const mode of ['stale-assets', 'normal-cache']) {
      const context = await browser.newContext({viewport:{width:1440,height:1000}});
      const page = await context.newPage();
      const errors = [], badResponses = [], requests = [];
      let staleRequests = 0;
      page.on('pageerror', e => errors.push(e.message));
      page.on('request', r => requests.push(r.url()));
      page.on('response', r => {if(r.status() >= 500) badResponses.push([r.status(),r.url()]);});
      if (mode === 'stale-assets') {
        await page.route('**/static/*', route => {
          const url = new URL(route.request().url());
          if (url.searchParams.has('v')) return route.continue();
          if (url.pathname.endsWith('.js') || url.pathname.endsWith('.css')) {
            staleRequests++;
            return route.fulfill({contentType:url.pathname.endsWith('.js')?'text/javascript':'text/css',
              body:url.pathname.endsWith('.js')?"throw new Error('STALE SCRIPT EXECUTED');":'body{width:4000px}'});
          }
          return route.continue();
        });
      }
      const urls = [
        `${base}/?dataset=smoke&sample=hands-01-612x612`,
        `${base}/?dataset=smoke&sample=hands-01-612x612`,
        `${base}/?dataset=smoke&sample=hands-01-612x612`,
        `${base}/?dataset=pad-audit&sample=pexels-2126879`,
        `${base}/?dataset=pad-audit&sample=pexels-2126879`,
        `${base}/controlled`,
        `${base}/controlled`,
        `${base}/static/index.html?dataset=smoke&sample=hands-01-612x612`,
      ];
      for (let index=0;index<urls.length;index++) {
        const response = index > 0 && urls[index] === urls[index-1] ? await page.reload({waitUntil:'domcontentloaded'})
          : await page.goto(urls[index],{waitUntil:'domcontentloaded'});
        assert.match(response.headers()['cache-control'],/no-store/);
        await page.waitForFunction(() => document.querySelector('#image').naturalWidth > 0 && !document.querySelector('#analysis').hidden, null, {timeout:90000});
        assert.equal(await page.locator('#collection-review').evaluate(e=>e.open), false);
        assert.equal(await page.locator('#photo-usefulness').evaluate(e=>e.tagName), 'SECTION');
        assert.ok(await page.locator('#photo-usefulness-cards').isVisible());
        assert.ok((await page.locator('#photo-usefulness-title').textContent()).includes(await page.locator('#image-name').textContent()));
        assert.equal(await page.locator('#study-summary, #benchmark').count(),0);
        assert.equal(await page.getByText('How to interpret this',{exact:true}).count(),0);
        const assets = await page.locator('script[src],link[rel="stylesheet"]').evaluateAll(nodes=>nodes.map(e=>e.src||e.href));
        assert.ok(assets.every(url=>/\?v=[a-f0-9]{16}$/.test(url)),JSON.stringify(assets));
        const dimensions = await page.evaluate(() => {
          const image=document.querySelector('#image').getBoundingClientRect();
          return {documentWidth:document.documentElement.scrollWidth,viewport:innerWidth,imageWidth:image.width,imageHeight:image.height};
        });
        assert.ok(dimensions.documentWidth <= dimensions.viewport+1,JSON.stringify(dimensions));
        assert.ok(dimensions.imageHeight <= 0.64*1000,JSON.stringify(dimensions));
        assert.ok(dimensions.imageWidth > 0 && dimensions.imageWidth <= dimensions.viewport,JSON.stringify(dimensions));
        results.push({mode,url:page.url(),dimensions});
      }
      assert.equal(staleRequests,0,'Page requested unversioned stale assets');
      assert.ok(!requests.some(url=>url.includes('/api/benchmark') || url.includes('study-summary.json')));
      assert.ok(!requests.some(url=>url.includes('/api/collection')),'Closed collection started fetching gallery data');
      await page.locator('#dataset').selectOption('pad-audit');
      await page.locator('#collection-link').click();
      await page.waitForFunction(()=>document.querySelector('#collection-status').textContent.startsWith('Nothing runs') || document.querySelector('.collection-image img'));
      if (!fresh) await page.locator('.collection-image img').first().waitFor();
      assert.equal(await page.locator('#collection-review').evaluate(e=>e.open),true);
      const thumbnails = await page.locator('.collection-image img').evaluateAll(images=>images.map(e=>({width:e.getBoundingClientRect().width,height:e.getBoundingClientRect().height})));
      assert.equal(thumbnails.length,fresh ? 0 : 5);
      assert.ok(thumbnails.every(r=>r.width<=129 && r.height<=97),JSON.stringify(thumbnails));
      // Dataset and filter switches must clear the previous collection and update the scope.
      await page.locator('#dataset').selectOption('open-images');
      await page.waitForFunction(()=>document.querySelector('#collection-title').textContent.includes('Open Images'));
      assert.equal(await page.locator('#collection-limit').inputValue(),'0','The whole current collection must be the default');
      assert.ok((await page.locator('#rank-collection').textContent()).includes(String(await page.locator('#sample option').count())));
      await page.locator('#group').selectOption('holdout:large');
      await page.waitForFunction(()=>document.querySelector('#collection-title').textContent.includes('Held-out · large'));
      assert.equal(await page.locator('.collection-item').count(),0);
      const filteredCount = await page.locator('#sample option').count();
      const allLabel = await page.locator('#collection-limit option[value="0"]').textContent();
      assert.equal(allLabel, `All ${filteredCount} photos`);
      assert.equal(await page.locator('#collection-limit').inputValue(),'0');
      assert.match(await page.locator('#rank-collection').textContent(),new RegExp(`all ${filteredCount} photos`));
      const scopeResponse = await page.request.get(`${base}/api/collection?dataset=open-images&filter=holdout:large&limit=0`);
      assert.equal((await scopeResponse.json()).total,filteredCount);
      await page.locator('#dataset').selectOption('coco-hand');
      await page.waitForFunction(()=>!document.querySelector('#rank-collection').disabled);
      assert.equal(await page.locator('#collection-limit').inputValue(),'0');
      assert.match(await page.locator('#collection-summary').textContent(),/COCO/);
      const cocoCount = await page.locator('#sample option').count();
      const coco = await (await page.request.get(`${base}/api/collection?dataset=coco-hand&filter=holdout&limit=0`)).json();
      assert.equal(coco.dataset,'coco-hand');assert.equal(coco.total,cocoCount);
      assert.equal(await page.locator('.collection-item').count(),0);
      await page.locator('#dataset').selectOption('pad-audit');
      if (fresh) await page.waitForFunction(()=>document.querySelector('#collection-status').textContent.startsWith('Nothing runs'));
      else await page.locator('.collection-image img').first().waitFor();
      assert.equal(await page.locator('.collection-image img').count(),fresh ? 0 : 5);

      await page.locator('#dataset').selectOption('showcase');
      await page.waitForFunction(()=>document.querySelector('#collection-title').textContent.includes('Showcase'));
      assert.equal(await page.locator('#sample option').count(),10);
      assert.equal(await page.locator('#collection-limit').inputValue(),'0');
      assert.match(await page.locator('#rank-collection').textContent(),/all 10 photos/);
      const showcase = await (await page.request.get(`${base}/api/collection?dataset=showcase&limit=0`)).json();
      assert.equal(showcase.dataset,'showcase');
      assert.equal(showcase.total,10);

      await page.setViewportSize({width:390,height:844});
      await page.waitForFunction(()=>document.querySelector('.workspace').getBoundingClientRect().width<=390);
      const mobile = await page.evaluate(()=>({width:innerWidth,documentWidth:document.documentElement.scrollWidth}));
      assert.ok(mobile.documentWidth <= mobile.width+1,JSON.stringify(mobile));
      assert.deepEqual(errors,[]);
      assert.deepEqual(badResponses,[]);
      await page.screenshot({path:path.join(output,`${mode}-mobile.png`),fullPage:false,mask:[page.locator('img')]});
      results.push({mode,thumbnails,mobile,errors,badResponses});
      await context.close();
    }
    if (process.env.BIO_UI_SCOPE_ONLY === '1') {
      fs.writeFileSync(path.join(output,'browser-results.json'),JSON.stringify(results,null,2));
      console.log('Passed: sixteen real loads/refreshes, stale assets, real photo analysis rendering, desktop/mobile bounds and current collection controls.');
      return;
    }
    const context = await browser.newContext({viewport:{width:1440,height:1000}});
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(`${base}/?dataset=pad-audit&sample=pexels-2126879`);
    await page.waitForFunction(()=>['complete','partial'].includes(document.querySelector('#automatic-photo-search').dataset.state),null,{timeout:600000});
    const automatic = await page.evaluate(()=>({hands:result.hands.length, rotations:result.rotation_attempts,
      search:result.automatic_search, selected:padResult.selected_source_crop, best:padResult.best_result,
      jobs:photoSearchJobs.map(job=>({label:job.label,state:job.state,best:job.inspection?.best_result})),
      following:followBestPhotoResult, selectedGeometry:selectedCandidateRecord.geometry_eligible,
      selectedIsBest:selectedCandidateRecord===bestPhotoJob()?.record}));
    assert.ok(automatic.hands>=2);
    assert.deepEqual(automatic.rotations.map(row=>row.rotation_deg_ccw),[90,-90,180]);
    assert.equal(automatic.search.failed,0);
    assert.equal(automatic.search.completed+automatic.search.skipped,automatic.search.total_candidates);
    assert.ok(automatic.jobs.every(job=>job.state==='complete'));
    assert.ok(automatic.following && automatic.selectedIsBest);
    assert.ok(automatic.best.source_supported);
    const anyCheckedPad = automatic.search.candidates.some(c=>c.geometry_eligible && c.best_result.source_supported && c.best_result.score!=null);
    if(anyCheckedPad) assert.equal(automatic.selectedGeometry,true,'An estimated/blocked pad must not outrank a checked, scored pad');
    const eligibility = await page.evaluate(()=>{
      if(padResult.best_result.method_id==='raw') return true;
      const method=padResult.enhancement_study.methods.find(m=>m.id===padResult.best_result.method_id);
      return method.selection_eligible===true && method.comparison.comparison_scope==='full-source-grid'
        && ['source-consistent','source-dominated'].includes(method.comparison.preservation)
        && method.comparison.retained_source_area_fraction>method.comparison.lost_source_area_fraction
        && method.comparison.retained_source_area_fraction>method.comparison.unmatched_output_area_fraction;
    });
    assert.ok(eligibility,'Automatic best must pass full-grid validation; old high scores are not a target');
    fs.writeFileSync(path.join(output,'automatic-photo-result.json'),JSON.stringify(automatic,null,2));
    const initialRequests = [];
    page.on('request',request=>{if(request.url().includes('/api/inspect-candidate')) initialRequests.push(request.url());});
    await page.locator('#selected-crop-analysis').waitFor({timeout:180000});
    assert.equal(await page.locator('#selected-crop-analysis').count(),1);
    assert.equal(await page.locator('#enhancement-study-results').count(),1);
    assert.ok(await page.locator('#photo-usefulness-cards').isVisible());
    assert.equal(await page.locator('#photo-usefulness-cards .usefulness-card').count(),2);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    const cropImages = await page.locator('#selected-crop-analysis img:visible').evaluateAll(nodes=>nodes.map(e=>e.getBoundingClientRect().width));
    assert.ok(cropImages.every(width=>width<=390));
    await page.setViewportSize({width:1440,height:1000});
    for (let handIndex=0;handIndex<automatic.hands;handIndex++) {
      await page.locator('#hand-picker button').nth(handIndex).click();
      assert.ok(await page.evaluate(index=>!bestPhotoJob(index) || selectedCandidateRecord===bestPhotoJob(index).record,handIndex));
    }
    await page.locator('#show-best-result').click();
    const firstCrop = await page.locator('#selected-crop-analysis > p').first().textContent();
    const alternative = page.locator('.fingertip-card[aria-pressed="false"]').first();
    await alternative.click();
    await page.locator('#selected-crop-analysis').waitFor({timeout:180000});
    assert.equal(await page.locator('#selected-crop-analysis').count(),1);
    assert.equal(await page.locator('#enhancement-study-results').count(),1);
    const nextCrop = await page.locator('#selected-crop-analysis > p').first().textContent();
    assert.notEqual(nextCrop,firstCrop);
    assert.equal(initialRequests.length,0,'Completed fingers must reuse cached full analyses');
    assert.equal(await page.locator('#selected-crop-analysis select[aria-label="Image transformation"]').inputValue(),'best');
    await page.locator('#show-best-result').click();
    assert.equal(await page.locator('#selected-crop-analysis > p').first().textContent(),firstCrop);
    assert.ok(await page.evaluate(()=>selectedCandidateRecord===bestPhotoJob().record));

    assert.equal(await page.locator('.fingertip-card[aria-pressed="true"]').count(),1);
    // Manual texture selection must remain selected while background searches finish.
    await page.locator('#inspect-pad').click();
    const imageBox = await page.locator('#image').boundingBox();
    await page.mouse.move(imageBox.x+imageBox.width*.4,imageBox.y+imageBox.height*.4);
    await page.mouse.down();
    await page.mouse.move(imageBox.x+imageBox.width*.46,imageBox.y+imageBox.height*.46,{steps:5});
    await page.mouse.up();
    await page.waitForFunction(()=>document.querySelector('#selected-crop-analysis > h3')?.textContent==='Selected area texture',null,{timeout:180000});
    assert.equal(await page.locator('#selected-crop-analysis').count(),1);
    assert.equal(await page.locator('.fingertip-card[aria-pressed="true"]').count(),0);
    // Start one genuine collection job through the UI, isolated from the saved demo.
    await page.locator('#dataset').selectOption('smoke');
    await page.locator('#collection-link').click();
    await page.locator('#collection-limit').selectOption('1');
    await page.waitForFunction(()=>!document.querySelector('#rank-collection').disabled);
    const started = page.waitForResponse(r=>r.url().includes('/api/collection?') && r.request().method()==='POST');
    await page.locator('#rank-collection').click();
    assert.equal((await started).status(),200);
    await page.waitForFunction(()=>document.querySelector('#collection-status').textContent.startsWith('Finished.'),null,{timeout:240000});
    assert.equal(await page.locator('.collection-item').count(),1);
    assert.match(await page.locator('.collection-item a').getAttribute('href'),/dataset=smoke/);
    const csv = await page.request.get(new URL(await page.locator('#collection-csv').getAttribute('href'),base).href);
    assert.equal(csv.status(),200);
    assert.match(await csv.text(),/review_group/);
    assert.deepEqual(errors,[]);
    const collectionResult = await (await page.request.get(`${base}/api/collection?dataset=smoke&limit=1`)).json();
    fs.writeFileSync(path.join(output,'collection-result.json'),JSON.stringify(collectionResult,null,2));
    results.push({interaction:'real crop switching, manual selection, one-photo collection run',firstCrop,nextCrop,
      collectionState:collectionResult.state,collectionCompleted:collectionResult.completed,errors});
    await page.goto(`${base}/controlled`);
    await page.waitForFunction(()=>document.querySelector('#dataset').value==='fingerprint-reference');
    await page.locator('#collection-link').click();
    await page.waitForFunction(()=>!document.querySelector('#rank-collection').disabled);
    assert.equal(await page.locator('#collection-limit').inputValue(),'0');
    assert.match(await page.locator('#collection-summary').textContent(),/Controlled fingerprint references/);
    await page.locator('#dataset').selectOption('lighting');
    await page.waitForFunction(()=>!document.querySelector('#rank-collection').disabled);
    assert.equal(await page.locator('#collection-limit').inputValue(),'0');
    const lightingCount = await page.locator('#sample option').count();
    assert.match(await page.locator('#rank-collection').textContent(),new RegExp(`all ${lightingCount} photos`));
    await page.waitForFunction(()=>!document.querySelector('#analysis').hidden,null,{timeout:90000});
    // A failed analysis of the next photo must not expose the previous photo's stages.
    await page.route('**/api/analyze?**', route=>route.fulfill({status:422,contentType:'application/json',body:JSON.stringify({detail:'Analysis failure regression check'})}));
    await page.locator('#next').click();
    await page.waitForFunction(()=>document.querySelector('#photo-usefulness-cards').textContent.includes('Could not analyze'));
    assert.equal(await page.locator('#stages > *').count(),0);
    assert.ok((await page.locator('#photo-usefulness-title').textContent()).includes(await page.locator('#image-name').textContent()));
    results.push({interaction:'failed next-photo request clears previous photo results'});
    await context.close();
    fs.writeFileSync(path.join(output,'browser-results.json'),JSON.stringify(results,null,2));
    console.log('Passed: sixteen real page loads/refreshes, stale-asset rejection, actual analysis rendering, desktop/mobile bounds, visible current-photo summaries, dataset/filter controls, crop switching, manual selection, a real collection job and bounded thumbnails.');
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exit(1);});
