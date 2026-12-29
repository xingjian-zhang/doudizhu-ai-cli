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
 assert.equal(await page.locator('.lab').count(),13)
 assert.equal(await page.locator('.lab:visible').count(),6)
 for(const width of [1280,390,320]){
   await page.setViewportSize({width,height:820})
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
   await page.evaluate(()=>window.scrollTo(0,0))
   if(process.env.SNAPSHOTS) await page.screenshot({path:path.join(process.env.SNAPSHOTS,'intro-'+width+'.png')})
   await page.click('#contents summary')
   await page.keyboard.press('Escape')
   assert.equal(await page.locator('#contents div').isVisible(),false)
   await page.click('#contents summary')
   await page.locator('#contents a').last().click()
   assert.equal(await page.locator('#contents div').isVisible(),false)
   assert.ok(await page.locator('article h2').last().evaluate(h=>h.getBoundingClientRect().top<innerHeight))
   await page.click('header a[href="#top"]')
   assert.deepEqual(await page.locator('.effect b').allTextContents(),['+0.012','+0.133','+0.002'])
   assert.equal(await page.locator('article > details[open]').count(),0)
   const mainText=await page.locator('article').innerText()
   assert.equal(mainText.split('agent').length,2)
   assert.doesNotMatch(mainText,/77K|地主出 A|单 6|对 J/)
   for(const v of ['0.954','0.865','0.041','0.133','0.119','0.141','0.0045','0.0281']) assert.ok(mainText.includes(v))
   assert.equal(await page.locator('#hand').isVisible(),false)
   assert.equal(await page.locator('#search').isVisible(),false)
   for(const [action,expected] of [['Home','40.0%'],['End','20.0%']]){
     await page.locator('#draws').press(action)
     assert.ok((await page.textContent('#winRates')).includes(expected))
   }
   await page.locator('#draws').fill('9')
   assert.match(await page.textContent('#winRates'),/28\.7%/)
   await page.locator('[data-sees="yes"]').click()
   assert.match(await page.textContent('#fusionScore'),/100%/)
   await page.locator('[data-sees="no"]').click()
   assert.match(await page.textContent('#fusionScore'),/80%/)
   for(const n of [1,36,27]){
     await page.locator('#moves').fill(String(n))
     assert.deepEqual(await page.locator('.tiles').evaluateAll(a=>a.map(g=>g.children.length)),[n,1,n])
   }
   if(process.env.SNAPSHOTS){
     for(const id of ['effects','bias','sharing','fusion','time']){
       await page.locator('#'+id).screenshot({path:path.join(process.env.SNAPSHOTS,id+'-'+width+'.png')})
     }
   }
   const notes=page.locator('article > details')
   assert.equal(await notes.count(),14)
   for(const note of await notes.all()){
     await note.locator(':scope > summary').click()
     assert.ok(await note.locator('p').first().isVisible())
     assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
     await note.locator(':scope > summary').click()
   }
   await page.locator('article > details').evaluateAll(a=>a.forEach(el=>el.open=true))
   assert.equal(await page.locator('.lab:visible').count(),13)
   for(const [k,v] of [['pair','地主出完'],['K','地主过'],['7','拆 8']]){
     await page.click('[data-play="'+k+'"]')
     assert.ok((await page.textContent('#answer')).includes(v))
   }
   for(const [v,str] of [[60,'对 7 更'],[150,'胜算相同'],[240,'单张更']]){
     await page.locator('#chance').fill(String(v))
     assert.ok((await page.textContent('#odds')).includes(str))
   }
   for(const [i,totals] of [[[29,15],[55,39]],[[33,36],[38,45]],[[51,57],[87,79]]].entries()){
     await page.selectOption('#versions',{index:i})
     for(const [j,suite] of ['dev100','test200'].entries()){
       await page.click('[data-suite="'+suite+'"]')
       const numbers=await page.locator('.ledgerScore strong').allTextContents()
       assert.deepEqual(numbers.map(Number),totals[j])
       assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
       if(i===0&&j===0){
         assert.equal((await page.locator('.version span').allTextContents()).filter(x=>x.includes('102 胜')).length,2)
         if(process.env.SNAPSHOTS) await page.locator('#ledger').screenshot({path:path.join(process.env.SNAPSHOTS,'ledger-'+width+'.png')})
       }
     }
   }
   await page.locator('#turn').fill('0')
   await page.click('#reveal')
   for(const [i,n] of [17,17,16,15,15,15,15,15].entries()){
     await page.locator('#turn').fill(String(i))
     const actual = await page.textContent('#reality')
     assert.ok(actual.includes('（'+n+' 张）'))
     assert.equal(actual.split('　')[1].split(' ').length,n)
   }
   await page.click('#reveal')
   await page.locator('#turn').press('End')
   await page.click('#reveal')
   assert.ok((await page.textContent('#reality')).includes('下家剩牌'))
   await page.click('#reveal')
   for(const model of ['uniform','learned','rules']) await page.selectOption('#model',model)
   for(let i=0;i<6;i++){
     await page.selectOption('#example',{index:i})
     await page.click('#before summary')
     assert.equal(await page.locator('#publicPlay li').count(),[3,13,8,2,3,7][i])
     if(i===1) assert.match(await page.innerText('#publicPlay'),/4 J K[\s\S]*地主\s+小王\s+地主下家\s+大王/)
     assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
     await page.click('#before summary')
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
   for(const sampler of ['uniform','actual','learned']){
      await page.selectOption('#sampler',sampler)
      for(const policy of ['student','hybrid','raw']){
         await page.selectOption('#continuationModel',policy)
         const txt=await page.textContent('#contrast')
         const chance={learned:'14.1%',uniform:'44.9%',actual:'一对 2'}
         assert.ok((await page.textContent('#twos')).includes(chance[sampler]))
         const expected = sampler==='learned' && policy!=='raw'?'还分不清哪手好':
            sampler==='actual' && policy!=='raw'?'两种出法同分':
            sampler!=='uniform' && policy==='raw'?'出 2 得分更高':'过牌得分更高'
         assert.ok(txt.includes(expected),txt)
         assert.doesNotMatch(txt,/undefined|NaN/)
         assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width)
      }
   }
   if(process.env.SNAPSHOTS) await page.locator('#continuation').screenshot({path:path.join(process.env.SNAPSHOTS,'two-'+width+'.png')})
   await page.locator('#search').evaluate(el=>el.closest('details').open=false)
   await page.click('#openPaths')
   assert.ok(await page.locator('#paths').isVisible())
   assert.equal(await page.locator('#example').inputValue(),'1')
   await page.locator('#includeBig').uncheck()
   assert.match(await page.textContent('#tailResult'),/0\.005/)
   await page.locator('#includeBig').check()
   assert.match(await page.textContent('#tailResult'),/0\.036/)
   assert.match(await page.textContent('.tally'),/四个 Q → 64/)
   assert.match(await page.textContent('.tally'),/7\.75[\s\S]*8\.42/)
   await page.click('#open')
   assert.match(await page.textContent('#view'),/100.0%/)
   await page.click('#blind')
   assert.match(await page.textContent('#view'),/66.7%/)
   assert.equal(await page.locator('.scroll').evaluateAll(tables=>tables.every(el=>
      el.scrollWidth<=el.clientWidth+2 || el.previousElementSibling.classList.contains('scrollHint')
      && !el.previousElementSibling.hidden)),true)
   if(process.env.SNAPSHOTS) await page.locator('.scroll').nth(2).screenshot({path:path.join(process.env.SNAPSHOTS,'results-'+width+'.png')})
   await page.locator('article > details').evaluateAll(a=>a.forEach(el=>el.open=false))
   console.log(width,'OK')
 }
 assert.deepEqual(errors,[])
 const staticPage=await browser.newPage({javaScriptEnabled:false})
 await staticPage.goto(url)
 assert.equal(await staticPage.locator("article table").count(),9)
 await staticPage.locator("article > details summary").first().click()
 assert.ok(await staticPage.locator("article > details p").first().isVisible())
 assert.ok((await staticPage.locator("article").innerText()).includes("数据与复现"))
 assert.equal(await staticPage.locator(".lab:visible").count(),0)
 console.log("No-script OK")
 }finally{await browser.close()}
})().catch(e=>{console.error(e); process.exitCode=1})
