// Real UI/API parity against the recorded controlled experiment.
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const base = process.env.BIO_UI_URL || 'http://127.0.0.1:8000';
const output = process.env.BIO_UI_OUTPUT || 'results/reference-matching-development/browser-matching';
fs.mkdirSync(output,{recursive:true});
(async()=>{
  const browser=await chromium.launch({headless:true});
  try {
    const context=await browser.newContext({viewport:{width:1440,height:1000}});
    const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const trials=JSON.parse(fs.readFileSync('results/reference-matching/matching-trials.json')).baseline.test;
    const cases=[trials.find(r=>r.expected!==null),trials.find(r=>r.expected===null)];
    for(const trial of cases){
      await page.goto(`${base}/controlled?dataset=reference-matching&sample=${trial.sample}`);
      await page.waitForFunction(()=>document.querySelector('#image').naturalWidth>0 && !document.querySelector('#analysis').hidden,null,{timeout:90000});
      await page.locator('#inspect-sample').click();
      await page.locator('#reference-match').waitFor({state:'attached',timeout:90000});
      await page.locator('#reference-comparison summary').click();
      await page.locator('#reference-match').click();
      await page.waitForFunction(()=>padResult?.reference_comparison?.status==='compared',null,{timeout:30000});
      const actual=await page.evaluate(()=>padResult.reference_comparison);
      assert.ok(Math.abs(actual.candidates[0].score-trial.best_score)<1e-8);
      assert.equal(actual.verdict,trial.expected===null?'inconclusive':'reference_candidate');
      assert.match(await page.locator('#reference-match-result').innerText(),new RegExp(actual.candidates[0].score.toFixed(2).replace('.','\\.')));
      const download=page.waitForEvent('download');await page.locator('#download').click();
      const exported=await download;const file=path.join(output,`${trial.sample}.json`);await exported.saveAs(file);
      assert.deepEqual(JSON.parse(fs.readFileSync(file)).selected_pad.reference_comparison,actual);
      await page.reload({waitUntil:'domcontentloaded'});
      await page.waitForFunction(()=>document.querySelector('#image').naturalWidth>0,null,{timeout:90000});
    }
    // New reference UI must not change the existing photo winner or crop geometry.
    await page.goto(`${base}/?dataset=showcase&sample=24253cd29a433da1`);
    await page.waitForFunction(()=>result && ['complete','partial'].includes(automaticPhotoResult().state),null,{timeout:180000});
    const actual=await page.evaluate(()=>JSON.parse(JSON.stringify(automaticPhotoResult())));
    const expected=JSON.parse(fs.readFileSync('results/showcase-20261128/expected-medal-ui.json'));
    assert.deepEqual(actual,expected,'Existing automatic photo result regressed');
    await page.locator('#reference-comparison summary').click();
    await page.locator('#reference-match').click();
    await page.waitForFunction(()=>padResult.reference_comparison,null,{timeout:30000});
    assert.equal(await page.evaluate(()=>padResult.reference_comparison.verdict),'inconclusive');
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    assert.deepEqual(errors,[]);
    await page.screenshot({path:path.join(output,'matching-mobile.png'),mask:[page.locator('img')]});
    console.log('Passed: known/unknown browser scores equal benchmark; JSON export, refresh, original photo winner and mobile bounds.');
    await context.close();
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
