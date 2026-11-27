// Picker scope is isolated from single-photo analysis; collection jobs here are real.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');const fs=require('node:fs');const path=require('node:path');
const base=process.env.BIO_UI_URL||'http://127.0.0.1:8000';
const output=process.env.BIO_UI_OUTPUT||'results/current-collection-scope';
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1440,height:1000}});const errors=[];const scopes=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/api/analyze?**',route=>route.abort());
  for(const section of ['wild','controlled']) {
   const catalog=await(await page.request.get(`${base}/api/samples?section=${section}`)).json();
   await page.goto(`${base}${section==='wild'?'/':'/controlled'}`);
   await page.locator('#dataset option').first().waitFor({state:'attached'});
   await page.locator('#collection-link').click();
   for(const [dataset,entry] of Object.entries(catalog)) {
    await page.locator('#dataset').selectOption(dataset);
    await page.waitForFunction(()=>!document.querySelector('#rank-collection').disabled);
    const filter=await page.locator('#group').inputValue();
    const count=await page.locator('#sample option').count();
    assert.equal(await page.locator('#collection-limit').inputValue(),'0');
    assert.match(await page.locator('#rank-collection').textContent(),new RegExp(`all ${count} photos`));
    assert.ok((await page.locator('#collection-summary').textContent()).includes(entry.name));
    const response=await page.request.get(`${base}/api/collection?${new URLSearchParams({dataset,filter,limit:0})}`);
    assert.equal(response.status(),200);
    const data=await response.json();assert.equal(data.dataset,dataset);assert.equal(data.total,count);
    scopes.push({section,dataset,filter,count,enabled:true,default:'all'});
   }
  }
  for(const method of ['get','post','delete']) assert.equal((await page.request[method](`${base}/api/collection`)).status(),422);
  assert.equal((await page.request.get(`${base}/api/collection/review.csv`)).status(),422);
  const legacy=await(await page.request.get(`${base}/api/collection/demo`)).json();
  assert.equal(legacy.dataset,'pad-audit');assert.equal(legacy.completed,5);
  const explicitLegacy=await(await page.request.get(`${base}/api/collection/demo?dataset=smoke`)).json();
  assert.equal(explicitLegacy.dataset,'smoke');assert.equal(explicitLegacy.total,4);
  // A previously blocked collection starts and finishes in its own scope.
  await page.goto(`${base}/?dataset=coco-hand&filter=holdout`);
  await page.locator('#dataset option').first().waitFor({state:'attached'});
  await page.waitForFunction(()=>document.querySelector('#dataset').value==='coco-hand');
  await page.locator('#collection-link').click();
  await page.locator('#collection-limit').selectOption('1');
  await page.waitForFunction(()=>!document.querySelector('#rank-collection').disabled);
  const started=page.waitForResponse(r=>r.request().method()==='POST' && r.url().includes('/api/collection?'));
  await page.locator('#rank-collection').click();
  const post=await started;assert.equal(post.status(),200);assert.equal((await post.json()).dataset,'coco-hand');
  await page.waitForFunction(()=>document.querySelector('#collection-status').textContent.startsWith('Finished.'),null,{timeout:240000});
  const actual=await(await page.request.get(`${base}/api/collection?dataset=coco-hand&filter=holdout&limit=1`)).json();
  assert.equal(actual.state,'complete');assert.equal(actual.completed,1);assert.equal(actual.total,1);
  assert.ok(actual.items.every(i=>i.image_url.startsWith('/api/samples/coco-hand/') && i.inspect_url.includes('dataset=coco-hand')));
  const csv=await page.request.get(new URL(await page.locator('#collection-csv').getAttribute('href'),base).href);assert.equal(csv.status(),200);
  const preserved=await(await page.request.get(`${base}/api/collection?dataset=pad-audit`)).json();assert.equal(preserved.completed,5);
  assert.deepEqual(errors,[]);fs.mkdirSync(output,{recursive:true});
  fs.writeFileSync(path.join(output,'collection-scopes.json'),JSON.stringify({scopes,actual,errors},null,2));
  console.log(`Passed: all ${scopes.length} offered dataset/filter scopes default to all photos; no fallback without dataset; real COCO job and CSV; demo preserved.`);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
