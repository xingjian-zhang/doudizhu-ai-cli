const $=s=>document.querySelector(s)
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
section('hand','01　/　试着出牌','轮到你先出',`
  你　${cards([7,7,13])}　→　地主　${cards(['?','?'])}　→　搭档　${cards(['?'])}
  <div class="choices"><button data-play="pair">出对 7</button><button data-play="K">出 K</button><button data-play="7">拆一张 7</button></div>
  <output id="answer">选一手牌，再看看两种分配下会发生什么。</output>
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
const frames=samples.frames
section('belief','02　/　对局回放','坐在地主的位置，猜下家有什么',`
  <p class="note">每次停在地主出牌前。只用当时可见的记录，分别分牌 128 次。</p>
  <div id="history"></div>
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
 const open=$('#reveal').getAttribute('aria-pressed')==='true'
 $('#reality').textContent=open?'下家剩牌　'+pretty(row.actual):'下家还剩 '+row.actual.length+' 张'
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
section('search','03　/　两种出法重算一次','多模拟几次，还愿意换吗？',`
 <select aria-label="选择复盘案例" id="example"></select>
 <p id="situation"></p>
 <svg viewBox="0 0 500 206" role="img" aria-label="横轴为模拟次数，纵轴为每次改选的平均分差，阴影表示正负两个标准误"></svg>
 <label for="runs">模拟次数　<b id="n"></b></label><input id="runs" type="range" min="0" max="23" value="5">
 <output id="decision"></output>
 <details id="actual"><summary>翻开这局的牌，看两条路怎么走</summary><div id="paths"></div></details>
 <p class="note">绿线为新出法减原出法，阴影为上下两个标准误。每 8 次记录一次。这里只重算两种出法，不还原原局的计时和多候选淘汰。</p>`)
$('#example').innerHTML=samples.cases.map((c,i)=>'<option value="'+i+'">'+c.title+'</option>').join('')
function chart(){
 const c=samples.cases[$('#example').value], i=Number($('#runs').value), p=c.points[i], points=c.points.slice(0,i+1)
 const ymax=Math.max(.1,...c.points.map(t=>Math.abs(t.difference)+2*t.se))
 const x=t=>62+(t.n-8)*420/184, y=v=>95-78*v/ymax
 const coords=(pts,k)=>pts.map(t=>x(t)+','+y(t.difference+k*t.se)).join(' ')
 $('#situation').textContent='手牌　'+c.hand.replaceAll('BJ','小王').replaceAll('RJ','大王')+'。'+(c.last.length?'跟 '+pretty(c.last):'自由出牌')+'。从「'+pretty(c.moves[0])+'」改为「'+pretty(c.moves[1])+'」。'
 $('#search svg').innerHTML=[-ymax,0,ymax].map(v=>`<path stroke="#b2bfb9" d="M60 ${y(v)}H485"/><text x="1" y="${y(v)+5}">${v.toFixed(2)}</text>`).join('')+
 [8,48,96,144,192].map(n=>`<text x="${x({n})}" y="199" text-anchor="middle">${n}</text>`).join('')+
 `<polygon fill="#9dcabd" opacity=".55" points="${coords(points,2)} ${coords(points.slice().reverse(),-2)}"/>
 <polyline points="${coords(points,0)}" fill="none" stroke="#056456" stroke-width="3"/><circle cx="${x(p)}" cy="${y(p.difference)}" r="5" fill="#a3402a"/>`
 $('#n').textContent=p.n
 $('#decision').innerHTML='平均分差 <b>'+val(p.difference)+'</b>，标准误 '+p.se.toFixed(3)+'。按中盘规则，'+(p.switch?'改出后一手。':'保留原选择。')+'<br>另抽 768 次的平均分差为 '+val(c.mean)+'。实际发到的牌上，两条路都由原版网络接手，得分分别为 '+c.scores.join('、')+'。'
}
const seats = {landlord:'地主', landlord_down:'地主下家', landlord_up:'地主上家'}
function replay() {
 const c = samples.cases[$('#example').value]
 const actor = c.paths[0][0][0]
 const hands = Object.entries(c.hands).map(([seat,hand]) =>
   '<div><b>'+seats[seat]+(seat===actor?'（你）':'')+'</b>　'+pretty(hand)+'</div>'
 ).join('')
 const branches = c.paths.map((history,index) => {
   const rows = history.map(([seat,move]) =>
     '<li><span>'+seats[seat]+'</span><span'+(move.length?'':' class="pass"')+'>'+pretty(move)+'</span></li>'
   ).join('')
   const score = c.scores[index]
   return '<details class="branch"><summary>'+(index?'搜索选择':'原选择')+'　'+pretty(c.moves[index])+
     '　'+(score>0?'+':'')+score+' 分</summary><ol>'+rows+'</ol></details>'
 }).join('')
 $('#paths').innerHTML = hands+'<p class="note">只指定你的第一手，接下来三家都按原版网络出牌。分数从你这一方看。</p>'+branches
}
$('#runs').oninput=chart
$('#example').onchange=()=>{
 $('#actual').open = false
 chart()
 replay()
}
chart()
replay()
section('vision','04　/　明牌与暗牌','回到 77K，先决定谁能看牌',`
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
section('time','05　/　历史对照','把每一步都多算一会儿',
 '<svg viewBox="0 0 486 210" role="img" aria-label="按真实时间间隔排列的净分曲线，数据见上表">'+
 [0,.05,.10,.15].map(v=>`<text x="0" y="${xy([0,v])[1]+4}">${v.toFixed(2)}</text><path d="M56 ${xy([0,v])[1]}H450" stroke="#bfcdc6"/>`).join('')+
 '<polyline fill="none" stroke="#056456" stroke-width="3" points="'+timings.map(xy).join(' ')+'"/>'+
 timings.map(t=>`<circle cx="${xy(t)[0]}" cy="${xy(t)[1]}" r="5" fill="#056456"/><text x="${xy(t)[0]}" y="192" text-anchor="middle">${t[0]}s</text>`).join('')+
 '</svg><div class="note">纵轴为每局净分，横轴为每步上限。折线只连接测过的五个点，未显示误差范围。</div>')
