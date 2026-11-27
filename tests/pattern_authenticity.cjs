// Regression for a real weak-source crop that received an FFT score of 38.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');const path=require('node:path');
const base=process.env.BIO_UI_URL||'http://127.0.0.1:8000';
const output=process.env.BIO_UI_OUTPUT||'results/pattern-authenticity-audit';
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(`${base}/?dataset=pad-audit&sample=pexels-33554029#enhancement-study-results`);
  await page.waitForFunction(()=>['complete','partial'].includes(document.querySelector('#automatic-photo-search').dataset.state),null,{timeout:900000});
  await page.locator('#hand-picker button').first().click();
  await page.locator('.fingertip-card').filter({has:page.locator('strong').filter({hasText:/^Ring$/})}).first().click();
  await page.locator('#selected-crop-analysis').waitFor({timeout:30000});
  const measured=await page.evaluate(()=>{
   const method=padResult.enhancement_study.methods.find(m=>m.id==='ridge-bandpass');
   return {selected:padResult.selected_source_crop,best:padResult.best_result,
    method:{id:method.id,score:method.nfiq2.score,eligible:method.selection_eligible,
     reason:method.selection_reason,comparison:Object.fromEntries(Object.entries(method.comparison).filter(([k])=>k!=='windows'))},
    completed:result.automatic_search.completed,failed:result.automatic_search.failed};
  });
  assert.equal(measured.method.score,38);
  assert.equal(measured.method.eligible,false);
  assert.equal(measured.method.comparison.preservation,'possible-new-structure');
  assert.equal(measured.method.comparison.compared_windows,528);
  assert.ok(measured.method.comparison.unmatched_output_area_fraction>measured.method.comparison.retained_source_area_fraction);
  assert.equal(measured.best.method_id,'raw');assert.equal(measured.best.score,null);
  assert.equal(measured.best.source_supported,false);assert.equal(measured.failed,0);
  await page.locator('#enhancement-study-results > summary').click();
  const card=page.locator('.enhancement-card').filter({has:page.locator('strong').filter({hasText:/^FFT ridge-frequency band-pass$/})});
  assert.match(await card.textContent(),/38\/100 · diagnostic only/);
  assert.match(await card.textContent(),/Excluded from automatic selection/);
  assert.equal(await page.getByText('Source pattern preserved',{exact:true}).count(),0);
  assert.equal(await page.getByText('How to interpret this',{exact:true}).count(),0);
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
  assert.deepEqual(errors,[]);
  fs.mkdirSync(output,{recursive:true});
  fs.writeFileSync(path.join(output,'suspect-browser-result.json'),JSON.stringify({...measured,cardText:await card.textContent(),errors},null,2));
  console.log('Passed: reported crop retains diagnostic 38, rejects the FFT result, defaults to original, no tutorial or whole-pattern claim, mobile bounds.');
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
