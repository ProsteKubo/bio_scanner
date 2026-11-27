// Real-photo regression: background search must preserve a manual selection.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const base=process.env.BIO_UI_URL || 'http://127.0.0.1:8000';
const output=process.env.BIO_UI_OUTPUT || 'results/automatic-photo-search';
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1440,height:1000}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto(`${base}/?dataset=pad-audit&sample=pexels-2126879`);
  await page.locator('#selected-crop-analysis').waitFor({timeout:180000});
  assert.equal(await page.locator('#automatic-photo-search').getAttribute('data-state'),'running');
  await page.locator('#inspect-pad').click();
  const box=await page.locator('#image').boundingBox();
  await page.mouse.move(box.x+box.width*.4,box.y+box.height*.4);
  await page.mouse.down();
  await page.mouse.move(box.x+box.width*.46,box.y+box.height*.46,{steps:5});
  await page.mouse.up();
  await page.waitForFunction(()=>document.querySelector('#selected-crop-analysis > h3')?.textContent==='Selected area texture',null,{timeout:180000});
  const before=await page.evaluate(()=>({completed:photoSearchJobs.filter(j=>j.state==='complete').length,
    area:padResult.analysis_area,score:padResult.best_result,mode:selectedCropMode,following:followBestPhotoResult}));
  assert.equal(before.mode,'manual');assert.equal(before.following,false);
  await page.waitForFunction(count=>photoSearchJobs.filter(j=>j.state==='complete').length>count,before.completed,{timeout:180000});
  const after=await page.evaluate(()=>({completed:photoSearchJobs.filter(j=>j.state==='complete').length,
    area:padResult.analysis_area,score:padResult.best_result,mode:selectedCropMode,following:followBestPhotoResult}));
  assert.equal(after.mode,'manual');assert.equal(after.following,false);
  assert.deepEqual(after.area,before.area);assert.deepEqual(after.score,before.score);
  assert.equal(await page.locator('#selected-crop-analysis').count(),1);
  assert.equal(await page.locator('.fingertip-card[aria-pressed="true"]').count(),0);
  assert.deepEqual(errors,[]);
  fs.mkdirSync(output,{recursive:true});
  fs.writeFileSync(path.join(output,'manual-background-result.json'),JSON.stringify({before,after,errors},null,2));
  console.log(`Passed: manual crop unchanged while completed background fingers increased ${before.completed} → ${after.completed}.`);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
