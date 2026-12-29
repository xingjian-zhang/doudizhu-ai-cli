const $=s=>document.querySelector(s)
const menu=$('#contents details')
menu.addEventListener('click',e=>{
 if(e.target.closest('a')) menu.open=false
})
document.addEventListener('click',e=>{
 if(!menu.contains(e.target)) menu.open=false
})
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&menu.open){
    menu.open=false
    menu.querySelector('summary').focus()
 }
})
const sections=[...document.querySelectorAll('article h2')]
const links=[...menu.querySelectorAll('a')]
function activeSection(){
 const idx=sections.findLastIndex(h=>h.getBoundingClientRect().top<115)
 links.forEach((link,i)=>{
   if(i===idx)link.setAttribute('aria-current','location')
   else link.removeAttribute('aria-current')
 })
}
menu.addEventListener('toggle',()=>{if(menu.open) activeSection()})
document.querySelectorAll('.scroll').forEach(table=>{
 const hint=document.createElement('div')
 hint.className='scrollHint'
 hint.textContent='可左右滑动表格 →'
 table.before(hint)
 function showHint(){
   hint.hidden=table.scrollWidth<=table.clientWidth+2
 }
 if(window.ResizeObserver)new ResizeObserver(showHint).observe(table)
 showHint()
})
const pct=p=>(100*p).toFixed(1)+'%'
const val=x=>(x>0?'+':'')+x.toFixed(3)
const label=x=>({BJ:'小王',RJ:'大王',11:'J',12:'Q',13:'K',14:'A',17:'2',20:'小王',30:'大王'})[x]||x
const cards=xs=>'<span class="cards">'+xs.map(x=>'<span class="card">'+label(x)+'</span>').join('')+'</span>'
function bar(title,p,alt=false){
  return '<div class="bar"><span>'+title+'</span><div class="track"><div class="fill '+(alt?'alt':'')+'" style="width:'+100*p+'%"></div></div><b>'+pct(p)+'</b></div>'
}
function section(id,tag,title,body){
 const element=$('#'+id)
 element.innerHTML='<div class="tag">'+tag+'</div><h3>'+title+'</h3>'+body
 element.hidden=false
}
// Adjacent contrasts on the same 2,000 deals, with paired 95% intervals.
// https://github.com/xingjian-zhang/doudizhu-ai-cli/blob/a8d61a1/docs/experiments/report-20261229.csv
const comparisons=[
 ['直接出牌 → 随机分牌试打',.01150,-.01859,.04159],
 ['随机分牌 → 根据牌谱分牌',.13325,.09457,.17193],
 ['再开启明牌求解',.00200,-.01930,.02330]
]
const position=x=>100*(x+.05)/.25
const effectRows=comparisons.map(([name,d,lo,hi])=>`
 <div class="effect">
   <div class="row"><span>${name}</span><b>${val(Math.round(d*1000)/1000)}</b></div>
   <div class="estimate" aria-hidden="true">
     <i style="left:${position(lo)}%;width:${position(hi)-position(lo)}%"></i>
     <em style="left:${position(d)}%"></em>
   </div>
   <div class="bounds">95% 区间　${val(lo)} 到 ${val(hi)}</div>
 </div>`).join('')
section('effects','2,000 副新牌 · 同一个对手','每改一处，每局多赚几分',effectRows+
 '<div class="ticks" aria-hidden="true">'+['−0.05','0','0.05','0.10','0.15','0.20'].map((v,i)=>'<span style="--tick:'+i+'">'+v+'</span>').join('')+'</div>'+
 '<p class="note">每行都跟上一步比。圆点是平均分差，横线是配对估计的 95% 区间，虚线表示打平。各组搜索每步最多用一秒。</p>')

// Exact binomial majority probability for an odd number of independent draws.
function majority(n,p){
 let mass=(1-p)**n, sum=0
 for(let k=1;k<=n;k++){
   mass*=((n-k+1)/k)*p/(1-p)
   if(k>n/2)sum+=mass
 }
 return sum
}
const rate=(n,p)=>.2+.6*majority(n,p)
const plotX=n=>(n-1)/98*100
const plotY=y=>100*(1-y)
function curve(p){
 return Array.from({length:50},(_,i)=>{
   const n=2*i+1
   return plotX(n)+','+plotY(rate(n,p))
 }).join(' ')
}
section('bias','假设的两种走法 · 真实概率 80%','多试几次，最后选得更好吗？',`
 <div class="key"><span>按 80% 分牌</span><span>按 ⅓ 分牌</span></div>
 <div class="plotWrap">
   <div class="plot" aria-hidden="true">
    ${[0,20,40,60,80,100].map(y=>`<span style="bottom:${y}%">${y}%</span>`).join('')}
    <svg viewBox="0 0 100 100" preserveAspectRatio="none">
      <polyline points="${curve(.8)}" fill="none" stroke="#056456" stroke-width="3" vector-effect="non-scaling-stroke"/>
      <polyline points="${curve(1/3)}" fill="none" stroke="#a3402a" stroke-width="3" stroke-dasharray="6 4" vector-effect="non-scaling-stroke"/>
    </svg>
    <div id="cross"><i></i><i></i></div>
   </div>
   <div class="plotLabels">${[1,25,51,75,99].map(n=>`<span style="--mark:${plotX(n)}%">${n}</span>`).join('')}</div>
 </div>
 <label for="draws">每种走法各试 <b id="drawCount"></b> 次</label>
 <input id="draws" type="range" min="1" max="99" step="2" value="9">
 <output for="draws" id="winRates"></output>
 <div class="note">横轴是模拟次数，纵轴是最终选定走法在这批局面中的平均胜率。只取奇数次，避免平票。两条线都由二项分布直接算出。</div>`)
function updateDraws(){
 const n=Number($('#draws').value)
 $('#drawCount').textContent=n
 $('#cross').style.left=plotX(n)+'%'
 $('#cross i').style.top=plotY(rate(n,.8))+'%'
 $('#cross i:last-child').style.top=plotY(rate(n,1/3))+'%'
 $('#winRates').innerHTML='按 80% 分牌，胜率 <b>'+pct(rate(n,.8))+'</b>。按三分之一分牌，胜率 <strong>'+pct(rate(n,1/3))+'</strong>。'
}
$('#draws').oninput=updateDraws
updateDraws()

section('flow','一次决策','每次发完牌，把还在考虑的走法都试一遍',`
 <div class="flow">
  <div><b>b</b><span>根据公开记录和自己的手牌，给另外两家分牌。</span></div>
  <div><b>π</b><span>复制同一副牌，分别从甲、乙开始往后打。轮到谁，谁只能看自己的牌和公开记录。</span></div>
  <div><b>N</b><span>重复 N 次，比较两种走法的平均得分。实际程序会提前淘汰落后者。</span></div>
 </div>`)

section('fusion','同一条出牌记录 · 两种暗牌','下一步能看到什么？',`
 <div class="choices"><button data-sees="no" aria-pressed="true">暗牌看不见</button>
 <button data-sees="yes" aria-pressed="false">提前看见暗牌</button></div>
 <div class="tree">
   <span id="info"></span>
   <div><span>有关键牌 · 80%</span><b>选甲，赢</b></div>
   <div><span>没有 · 20%</span><b id="branchB"></b></div>
 </div>
 <output id="fusionScore"></output>`)
function chooseFuture(sees){
 document.querySelectorAll('[data-sees]').forEach(b=>b.setAttribute('aria-pressed',String((b.dataset.sees==='yes')===sees)))
 $('#info').textContent=sees?'可以分别选':'两边必须选同一个'
 $('#branchB').textContent=sees?'选乙，赢':'选甲，输'
 $('#fusionScore').innerHTML=sees?'摊开牌，最高胜率 <b>100%</b>。':'只用公开记录，每次都选甲，最高胜率 <b>80%</b>。'
}
document.querySelectorAll('[data-sees]').forEach(b=>b.onclick=()=>chooseFuture(b.dataset.sees==='yes'))
chooseFuture(false)

section('sharing','两种网络结构','同一份手牌，要算几遍？',`
 <label for="moves">合法出法共 <b id="moveCount"></b> 种</label>
 <input type="range" min="1" max="36" value="27" id="moves">
 <output id="sharedWork"></output>
 <div class="note">每格代表一份输入。可以并行处理，格数不代表耗时。</div>`)
function updateWork(){
 const n=Number($('#moves').value)
 $('#moveCount').textContent=n
 const tiles=m=>'<div class="tiles" aria-hidden="true">'+'<i></i>'.repeat(m)+'</div>'
 $('#sharedWork').innerHTML='<div>原版　局面和动作一起算 <b>'+n+'</b> 份</div>'+tiles(n)+
   '<div>拆开后　算 <b>1</b> 份局面</div>'+tiles(1)+
   '<div>再分别处理 <b>'+n+'</b> 份动作和余牌</div>'+tiles(n)
}
$('#moves').oninput=updateWork
updateWork()

section('hand','试着出牌','轮到你先出',`
  你　${cards([7,7,13])}　→　地主　${cards(['?','?'])}　→　搭档　${cards(['?'])}
  <div class="choices"><button data-play="pair">出对 7</button><button data-play="K">出 K</button><button data-play="7">拆一张 7</button></div>
  <output id="answer">选一手牌，看看地主拿两张 8 或一张 8 和一张 A 时的结果。</output>
  <label for="chance">你估计搭档手里是 A 的概率</label>
  <input id="chance" type="range" min="0" max="300" value="100">
  <div id="odds"></div>`)
function odds(){
 const p=$('#chance').value/300
 $('#chance').setAttribute('aria-valuetext',pct(p))
 $('#odds').innerHTML=bar('出对 7 赢',1-p)+bar('出单张赢',p,true)+'<p class="note">搭档有 A 的概率为 '+pct(p)+'。'+(p===0.5?'两种出法胜算相同。':p>0.5?'单张更有利。':'对 7 更有利。')+'</p>'
}
$('#chance').oninput=odds
odds()
document.querySelectorAll('[data-play]').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('[data-play]').forEach(x=>x.setAttribute('aria-pressed',x===b))
 const pair=b.dataset.play==='pair'
 $('#answer').innerHTML='地主拿 88，搭档拿 A。<b>'+(pair?'地主出完，你输。':b.dataset.play==='K'?'地主过，搭档出 A，你赢。':'地主即便拆 8，搭档也能用 A 走完。')+'</b><br>地主拿 8A，搭档拿 8。<b>'+(pair?'都接不了，你出 K 走完。':'地主出 A 再出 8，你输。')+'</b>'
})
// The same versions on two sets of deals, always against the original ResNet.
section('ledger','实验记录','两版程序的成绩单',`
 <label for="versions">比较哪两版</label>
 <select id="versions">
   <option value="v1.0 v1.1-ar">初次尝试自回归</option>
   <option value="v2.1-dp v2.1">换了训练数据后再试</option>
   <option value="v2.7 v2.9">后期两个搜索版本</option>
 </select>
 <div class="choices" role="group" aria-label="切换对局">
   <button data-suite="dev100" aria-pressed="true">开发牌 100 副</button>
   <button data-suite="test200" aria-pressed="false">测试牌 200 副</button>
 </div>
 <div id="resultCards" aria-live="polite"></div>
 <p class="note">每副换边打两局，对手固定为原版 ResNet。长条表示每局净分，标尺相同。两批牌都反复用过，分数接近时，换一批牌名次就可能变。</p>`)
const suiteButtons=[...document.querySelectorAll('[data-suite]')]
function showLedger(){
 const suite=suiteButtons.find(b=>b.getAttribute('aria-pressed')==='true').dataset.suite
 const versions=$('#versions').value.split(' ')
 const rows=versions.map(v=>samples.ledger[v][suite])
 const ledgerCard=(row,i)=>{
   const total=Math.round(row.score*row.games)
   return `<div class="experiment"><div class="version"><b>${versions[i]}</b><span>${row.wins} 胜 · ${row.games-row.wins} 负</span></div>
    <div class="ledgerScore"><span>共赢 <strong>${total}</strong> 分</span><span>每局 +${row.score.toFixed(4)}</span></div>
    <div class="track"><div class="fill" style="width:${row.score/.30*100}%"></div></div>
    <div class="ledgerError">每局净分的标准误　${row.se.toFixed(4)}</div></div>`
 }
 const delta=Math.round((rows[1].score-rows[0].score)*rows[0].games)
 $('#resultCards').innerHTML=rows.map(ledgerCard).join('')+
   '<p>'+versions[1]+' 比 '+versions[0]+(delta>0?' 多赢了 ':' 少赢了 ')+Math.abs(delta)+' 分。</p>'
}
suiteButtons.forEach(button=>button.onclick=()=>{
 suiteButtons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)))
 showLedger()
})
$('#versions').onchange=showLedger
showLedger()
const frames=samples.frames
section('belief','对局回放','坐在地主的位置，猜下家有什么',`
  <p class="note">每次停在地主出牌前。只用当时可见的记录，分别分牌 128 次。</p>
  <div id="history"></div>
  <details><summary>看自己的牌</summary><p id="self"></p></details>
  <label for="turn">轮到地主行动　<b id="turnlabel"></b></label>
  <input type="range" id="turn" min="0" max="${frames.length-1}" value="1">
  <div class="row"><select aria-label="选择猜牌方法" id="model"><option value="learned">神经网络</option><option value="uniform">均匀随机</option><option value="rules">手写规则</option></select>
  <button id="reveal" aria-pressed="false">翻开下家的牌</button></div>
  <output id="reality"></output><div id="events"></div>`)
const pretty=xs=>xs.length?xs.map(label).join(' '):'过'
function frame(){
 const i=Number($('#turn').value), row=frames[i], names=['小王','大王','有 2','至少两张 A','四张同点数','王炸']
 $('#turnlabel').textContent=(i+1)+' / '+frames.length
 $('#history').textContent=row.last.length?'上一轮　'+row.last.map((m,k)=>['地主','下家','上家'][k]+' '+pretty(m)).join(' → '):'刚发完牌，还没有人出过。'
 $('#self').textContent='地主手牌　'+pretty(row.hand)
 $('#turn').setAttribute('aria-valuetext','第 '+(i+1)+' 次轮到地主')
 const open=$('#reveal').getAttribute('aria-pressed')==='true'
 $('#reality').textContent=open?'下家剩牌（'+row.actual.length+' 张）　'+pretty(row.actual):'下家还剩 '+row.actual.length+' 张'
 $('#events').innerHTML=row[$('#model').value].map((p,i)=>bar(names[i],p)).join('')
}
$('#turn').oninput=$('#model').onchange=frame
$('#reveal').onclick=function(){
 const open=this.getAttribute('aria-pressed')!=='true'
 this.setAttribute('aria-pressed',open)
 this.textContent=open?'扣回去':'翻开下家的牌'
 frame()
}
frame()
section('search','两种出法重算一次','多算一秒，换了哪手牌',`
 <select aria-label="选择复盘案例" id="example"></select>
 <p id="situation"></p>
 <details id="before"><summary>看底牌和此前的出牌顺序</summary><div id="publicPlay"></div></details>
 <svg viewBox="0 0 500 206" role="img" aria-label="横轴为模拟次数，纵轴为每次改选的平均分差，阴影表示正负两个标准误"></svg>
 <label for="runs">模拟次数　<b id="n"></b></label><input id="runs" type="range" min="0" max="23" value="5">
 <output id="decision"></output>
 <details id="actual"><summary>翻开这局的牌，看两条路怎么走</summary><div id="paths"></div></details>
 <p class="note">绿线表示改选后平均多得几分，阴影是上下两个标准误。每 8 次记录一次。分差不计先前炸弹的翻倍。这里只重算两种出法，不限时，也不中途淘汰。</p>`)
$('#example').innerHTML=samples.cases.map((c,i)=>'<option value="'+i+'">'+c.title+'</option>').join('')
const seats = {landlord:'地主', landlord_down:'地主下家', landlord_up:'地主上家'}
function chart(){
 const c=samples.cases[$('#example').value], i=Number($('#runs').value), p=c.points[i], points=c.points.slice(0,i+1)
 const ymax=Math.max(.1,...c.points.map(t=>Math.abs(t.difference)+2*t.se))
 const x=t=>62+(t.n-8)*420/184, y=v=>95-78*v/ymax
 const coords=(pts,k)=>pts.map(t=>x(t)+','+y(t.difference+k*t.se)).join(' ')
 $('#situation').textContent='你是'+seats[c.paths[0][0][0]]+'，手牌　'+c.hand.replaceAll('BJ','小王').replaceAll('RJ','大王')+'。'+(c.last.length?'跟 '+pretty(c.last):'自由出牌')+'。从「'+pretty(c.moves[0])+'」改为「'+pretty(c.moves[1])+'」。'
 $('#search svg').innerHTML=[-ymax,0,ymax].map(v=>`<path stroke="#b2bfb9" d="M60 ${y(v)}H485"/><text x="1" y="${y(v)+5}">${v.toFixed(2)}</text>`).join('')+
 [8,48,96,144,192].map(n=>`<text x="${x({n})}" y="199" text-anchor="middle">${n}</text>`).join('')+
 `<polygon fill="#9dcabd" opacity=".55" points="${coords(points,2)} ${coords(points.slice().reverse(),-2)}"/>
 <polyline points="${coords(points,0)}" fill="none" stroke="#056456" stroke-width="3"/><circle cx="${x(p)}" cy="${y(p.difference)}" r="5" fill="#a3402a"/>`
 $('#n').textContent=p.n
 $('#runs').setAttribute('aria-valuetext',p.n+' 次')
 $('#decision').innerHTML='平均分差 <b>'+val(p.difference)+'</b>，标准误 '+p.se.toFixed(3)+'。按中盘规则，'+(p.switch?'改出「'+pretty(c.moves[1])+'」。':'仍选「'+pretty(c.moves[0])+'」。')+'<br>另抽 768 次的平均分差为 '+val(c.mean)+'。'
}
function plays(history){
 return '<ol>'+history.map(([seat,move]) =>
   '<li><span>'+seats[seat]+'</span><span'+(move.length?'':' class="pass"')+'>'+pretty(move)+'</span></li>'
 ).join('')+'</ol>'
}
function replay() {
 const c = samples.cases[$('#example').value]
 const actor = c.paths[0][0][0]
 $('#publicPlay').innerHTML = '<p>底牌　'+pretty(c.bottom)+'</p>'+plays(c.before)+'<p>轮到你了。</p>'
 const hands = Object.entries(c.hands).map(([seat,hand]) =>
   '<div><b>'+seats[seat]+(seat===actor?'（你）':'')+'</b>　'+pretty(hand)+'</div>'
 ).join('')
 const branches = c.paths.map((history,index) => {
   const rows = plays(history)
   const score = c.scores[index]
   return '<details class="branch"><summary>'+(index?'搜索选择':'原选择')+'　'+pretty(c.moves[index])+
     '　'+(score>0?'+':'')+score+' 分</summary>'+rows+'</details>'
 }).join('')
 $('#paths').innerHTML = hands+'<p class="note">只指定你的第一手，接下来三家交给原版网络。得分算在你这一方，计入此前炸弹的翻倍。</p>'+branches
}
$('#runs').oninput=chart
$('#example').onchange=()=>{
 $('#actual').open = false
 $('#before').open = false
 chart()
 replay()
}
chart()
replay()
section('continuation','地主出了 A','先选分牌办法，再换陪练',`
  <p>你坐在地主下家，手里还有一张 2。用它管住 A，还是过？</p>
  <div class="field"><label for="sampler">另外两家拿什么牌</label>
    <select id="sampler"><option value="learned">按牌谱猜</option><option value="uniform">均匀分牌</option><option value="actual">翻开原来那副牌</option></select></div>
  <div class="field"><label for="continuationModel">三家接下来怎么打</label>
    <select id="continuationModel"><option value="hybrid">搜索里的快慢两套网络</option><option value="student">全程用小网络</option><option value="raw">全程用原版网络</option></select></div>
  <output id="contrast"></output>
  <div id="range"></div>
  <div id="twos"></div>
  <p class="note">分差按农民一方算。换出牌模型时，另外两家的牌保持不变。换分牌方法时，重新抽一批牌。</p>
  <button id="openPaths">回看原版网络打的两条路线</button>`)
function contrast(){
 const sampler=$('#sampler').value
 const policy=$('#continuationModel').value
 const outcome=samples.sensitivity[sampler][policy]
 const actual=sampler==='actual'
 const delta=actual?outcome[1]-outcome[0]:outcome.mean
 const uncertain=!actual && outcome.ci[0]<=0 && outcome.ci[1]>=0
 const wording=uncertain?'还分不清哪手好':delta===0?'两种出法同分':delta>0?'过牌得分更高':'出 2 得分更高'
 const diff=actual?'这副牌上，出 2 得 '+outcome[0]+' 分，过牌得 '+outcome[1]+' 分。':
   '抽 '+outcome.n.toLocaleString('en-US')+' 次牌，过牌比出 2 平均'+(delta>0?'多得 ':'少得 ')+Math.abs(delta).toFixed(3)+' 分。'
 $('#contrast').innerHTML=diff+'<b>'+wording+'</b>。'
 if(actual){
   $('#range').innerHTML=''
   $('#twos').textContent='地主手里恰好有一对 2。'
   return
 }
 const counts=samples.sensitivity[sampler].landlord_twos
 const atLeastTwo=counts[2].n+counts[3].n
 $('#twos').innerHTML=bar('地主至少两张 2',atLeastTwo/outcome.n)
 const [lo,hi]=outcome.ci
 const caption='过牌得分减去出 2 的得分，95% 区间为 '+val(lo)+' 到 '+val(hi)+'。'+
    (lo<=0&&hi>=0?'这个差别可能只是抽牌的波动。':'')
 const x=d=>50+d*200
 $('#range').innerHTML='<div class="axis" aria-hidden="true"><i style="left:'+x(lo)+'%;width:'+(x(hi)-x(lo))+'%"></i><b style="left:'+x(delta)+'%"></b></div>'+
   '<div class="ends" aria-hidden="true"><span>出 2 好</span><span>0</span><span>过牌好</span></div><p class="note">'+caption+'</p>'
}
$('#sampler').onchange=$('#continuationModel').onchange=contrast
$('#openPaths').onclick=()=>{
 $('#search').closest('details').open=true
 $('#example').value='1'
 $('#example').onchange()
 $('#actual').open=true
 $('#actual summary').focus()
 $('#actual').scrollIntoView({block:'start'})
}
contrast()
const tail=samples.tail
function doubles(path){
 const route=tail[path]
 const bombs=route.bombs.map(a=>a.length===2?'王炸':'四个 '+label(a[0]))
 return '<div class="route"><b>先出 '+pretty(route.action)+'</b><small>估计 '+route.simulated.toFixed(2)+' 分</small><span>已经炸过一次，计 2 分</span>'+
    bombs.map((b,i)=>'<span>'+b+' → '+2**(i+2)+'</span>').join('')+'</div>'
}
section('tail','一副高分牌','一副牌对平均分的影响',
  '<div class="tally">'+doubles('learned')+doubles('learned_mean')+'</div>'+
  '<p class="note">只列出这手之后的炸弹。两条路都是农民赢。把 64 和 8 的差计入总分，会怎样？</p>'+
  '<label class="toggle"><input type="checkbox" id="includeBig" checked> 计入这副牌</label>'+
  '<output id="tailResult"></output>'+
  '<p class="note">正式结果计入这副牌。去掉勾选，可以看其余 1,857 题合起来差几分。</p>')
function sensitivity(){
 const all=$('#includeBig').checked
 const n=tail.n-(all?0:1), d=tail.total-(all?0:tail.delta)
 $('#tailResult').innerHTML='直接选模拟均分最高的出法，合计多得 '+d+' 分。除以 '+n.toLocaleString('en-US')+
    ' 题，平均每题多得 <b>'+ (d/n).toFixed(3)+' 分</b>。'
}
$('#includeBig').onchange=sensitivity
sensitivity()
section('vision','明牌与暗牌','拿着 77K，能不能看见对手的牌',`
 <div class="choices"><button id="blind" aria-pressed="true">只能看自己的牌</button><button id="open" aria-pressed="false">看见全部手牌</button></div>
 <output id="view"></output><div class="note">两种情况沿用均匀发牌概率。这里比较的是在什么时刻获得信息。</div>`)
function view(open){
 $('#blind').setAttribute('aria-pressed',!open)
 $('#open').setAttribute('aria-pressed',open)
 $('#view').innerHTML=(open?'地主有对 8 时，出 K。地主拿 8A 时，出对 7。':'你只看得见 77K。两种情况下都得按同一套信息选，最佳出法是对 7。')+bar('最高胜率',open?1:2/3)
}
$('#blind').onclick=()=>view(false)
$('#open').onclick=()=>view(true)
view(false)
function progress(){ $('#progress').style.width=100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight)+'%' }
addEventListener('scroll',progress,{passive:true})
progress()
const timings=[[0,.0423],[.25,.1202],[.5,.1313],[1,.1467],[2,.1537]]
const xy=([t,y])=>[56+t*197,167-y*900]
section('time','历史对照','从直接出牌到想两秒',
 '<svg viewBox="0 0 486 210" role="img" aria-label="按真实时间间隔排列的净分曲线，数据见下方展开表格">'+
 [0,.05,.10,.15].map(v=>`<text x="0" y="${xy([0,v])[1]+4}">${v.toFixed(2)}</text><path d="M56 ${xy([0,v])[1]}H450" stroke="#bfcdc6"/>`).join('')+
 '<polyline fill="none" stroke="#056456" stroke-width="3" points="'+timings.map(xy).join(' ')+'"/>'+
 timings.map(t=>`<circle cx="${xy(t)[0]}" cy="${xy(t)[1]}" r="5" fill="#056456"/><text x="${xy(t)[0]}" y="192" text-anchor="middle">${t[0]}</text>`).join('')+
 '</svg><div class="note">纵轴为每局净分，横轴为每步上限（秒）。折线只连接测过的五个点，未显示误差范围。</div>')
