// Run with Playwright Core and @sparticuz/chromium installed outside the repository.
const {chromium}=require('playwright-core')
const serverless=require('@sparticuz/chromium')
const assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const path=require('node:path')
;(async()=>{
 const browser=await chromium.launch({args:serverless.args,executablePath:await serverless.executablePath()})
 try {
 const page=await browser.newPage()
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 const url=pathToFileURL(path.join(__dirname,'index.html')).href
 await page.goto(url)
 assert.deepEqual(errors,[])
 assert.equal(await page.locator('.lab:visible').count(),5)
 for(const width of [1280,390,320]){
   await page.setViewportSize({width,height:820})
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
   await page.evaluate(()=>window.scrollTo(0,0))
   if(process.env.SNAPSHOTS) await page.screenshot({path:path.join(process.env.SNAPSHOTS,'intro-'+width+'.png')})
   for(const [k,v] of [['pair','地主出完'],['K','地主过'],['7','拆 8']]){
     await page.click('[data-play="'+k+'"]')
     assert.ok((await page.textContent('#answer')).includes(v))
   }
   for(const [v,str] of [[60,'对 7 更'],[150,'胜算相同'],[240,'单张更']]){
     await page.locator('#chance').fill(String(v))
     assert.ok((await page.textContent('#odds')).includes(str))
   }
   await page.locator('#turn').fill('0')
   await page.locator('#turn').press('End')
   await page.click('#reveal')
   assert.ok((await page.textContent('#reality')).includes('下家剩牌'))
   await page.click('#reveal')
   for(const model of ['uniform','learned','rules']) await page.selectOption('#model',model)
   for(let i=0;i<6;i++){
     await page.selectOption('#example',{index:i})
     await page.locator('#runs').press('Home')
     await page.locator('#runs').press('End')
     assert.equal(await page.textContent('#n'),'192')
     assert.doesNotMatch(await page.textContent('#decision'),/NaN|undefined/)
     await page.locator('#actual > summary').click()
     const branches = page.locator('.branch')
     assert.equal(await branches.count(),2)
     for(const branch of await branches.all()){
       await branch.locator('summary').click()
       assert.ok(await branch.locator('li').count()>0)
       assert.doesNotMatch(await branch.innerText(),/undefined|landlord/)
       assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
     }
     if(i===1){
       assert.match(await branches.first().innerText(),/地主\s+2\s/)
       assert.match(await branches.last().innerText(),/地主\s+2 2\s/)
       assert.match(await branches.last().innerText(),/4 4 4 7/)
     }
     await page.locator('#actual > summary').click()
   }
   if(process.env.SNAPSHOTS) await page.locator('#search').screenshot({path:path.join(process.env.SNAPSHOTS,'chart-'+width+'.png')})
   await page.click('#open')
   assert.match(await page.textContent('#view'),/100.0%/)
   await page.click('#blind')
   assert.match(await page.textContent('#view'),/66.7%/)
   console.log(width,'OK')
 }
 assert.deepEqual(errors,[])
 const staticPage=await browser.newPage({javaScriptEnabled:false})
 await staticPage.goto(url)
 assert.ok(await staticPage.locator("article table").count()>=7)
 assert.ok((await staticPage.locator("article").innerText()).includes("数据与复现"))
 assert.equal(await staticPage.locator(".lab:visible").count(),0)
 console.log("No-script OK")
 }finally{await browser.close()}
})().catch(e=>{console.error(e); process.exitCode=1})
