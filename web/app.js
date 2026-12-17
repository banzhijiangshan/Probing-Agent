const $=id=>document.getElementById(id)
const node=(tag,text,cls)=>{let n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n}
let session,cat
async function api(path,data){
  const r=await fetch('/v1/'+path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{})
  const value=await r.json()
  if(!r.ok)throw Error(value.error)
  return value
}
async function guard(fn){
  $('notice').textContent='正在处理…'
  document.querySelectorAll('button,select').forEach(b=>b.disabled=true)
  try{await fn();$('notice').textContent=''}
  catch(e){$('notice').textContent='请求未完成 · '+e.message}
  finally{document.querySelectorAll('button,select').forEach(b=>b.disabled=false)}
}
function tab(b){
  $('panel').hidden=b;$('metrics').hidden=!b
  $('invest').classList.toggle('selected',!b);$('compare').classList.toggle('selected',b)
}
function detail(obj){
  const d=node('details')
  d.append(node('summary','查看原始记录'),node('pre',JSON.stringify(obj,null,2)))
  return d
}
function show(s){
  session=s;tab(false)
  $('intro').hidden=true
  const el=$('result');el.replaceChildren()
  const head=node('article')
  const src=s.case?cat.captures[s.case.capture].backend+' · '+s.case.profile+' · 窗口 '+s.case.trial:cat.live
  head.append(node('small',src+'  /  '+s.mode+'  /  剩余预算 '+s.remaining+' / '+s.budget),
    node('h2',s.question),node('p',s.source==='training'?'多故障诊断 · 预期 '+s.initial.expected+' 个成员':s.source==='live'?'Rank 0 通信时间（ms） '+(s.initial.rank0_collective_ms||[]).join(' · '):
    'Rank 0 AllReduce 约 '+s.initial.allreduce_ms_rounded+' ms · 观测粒度 40 ms'),detail(s.probe||s.initial))
  el.append(head)
  for(const e of s.events){
    const a=node('article',null,'event')
    a.append(node('small','第 '+e.turn+' 轮 · '+e.by+' · '+e.ms+' ms · 花费 '+e.cost),
      node('h3',cat.tools[e.action]||cat.answers[e.action]||(s.source==='training'?e.action:'输出格式无效')))
    if(e.observation)a.append(node('pre',(e.observation.status||'已查询')+'   '+JSON.stringify(e.observation.data??e.observation.detail??e.observation)))
    a.append(detail(e));el.append(a)
  }
  if(s.native){
    const a=node('article',null,'event'),n=s.native
    a.append(node('small','Probing 原生证据 · '+n.mcp_calls+' 次 MCP 工具调用'),
      node('h3',(n.selected||'多时间尺度复核')+' · '+n.status),
      node('p','补充线索单独展示，归因以核验结果为准。'),
      ...(n.findings||[]).map(line=>node('p',line)),detail(n))
    el.append(a)
  }
  if(s.result){
    const a=node('article',null,'verdict'),r=s.result
    a.append(node('small','证据核验 · '+r.reason),node('h2',r.title),
    node('p',s.source==='training'?'涉及 rank '+(r.ranks.join(', ')||'未定位')+' · '+r.verified:'原始判断 '+(r.reason==='invalid_output'?'无效':cat.answers[r.raw])+' · 已用预算 '+r.cost),
    ...(s.basis||[]).map(line=>node('p',line)),node('p',r.advice),detail(r));el.append(a)
  }
  if(s.status==='cancelled')el.append(node('p','会话已关闭'))
  $('controls').hidden=s.status!=='active';$('export').hidden=false
  $('actions').replaceChildren()
  for(const [action,cost] of Object.entries(s.available)){
    const btn=node('button',cat.tools[action]+'  −'+cost)
    btn.onclick=()=>change('step',{action});$('actions').append(btn)
  }
}
async function historyList(){
  $('history').replaceChildren(new Option('从记录恢复',''))
  for(const s of await api('sessions'))$('history').add(new Option(s.status+' · '+s.mode+' · '+s.id.slice(0,6)+' '+s.question,s.id))
}
async function play(){
  while(session.status==='active'){
    $('notice').textContent='正在调查 · 第 '+(session.events.length+1)+' 轮'
    show(await api('sessions/'+session.id+'/step',{}))
    document.querySelectorAll('#actions button').forEach(b=>b.disabled=true)
  }
}
function change(cmd,data={}){guard(async()=>{show(await api('sessions/'+session.id+'/'+cmd,data));await historyList()})}
$('source').onchange=()=>{
  const training=$('source').value==='training'
  $('offline').hidden=$('source').value!=='replay'
  $('liveNote').hidden=!$('offline').hidden
  $('liveNote').textContent=cat.live+(training?' · 检查显存、取数、计算、集合通信与训练进展':' · 最近三步计时')
  $('init').hidden=training
  for(const o of $('mode').options)o.disabled=cat.rule_only?o.value!=='rule':training&&!['baseline','rule'].includes(o.value)
  if($('mode').selectedOptions[0]?.disabled)$('mode').value='rule'
  $('budget').min=training?1:0
  $('budget').max=training?6:7
}
$('form').onsubmit=e=>{
  e.preventDefault()
  const auto=e.submitter?.id!=='init'
  guard(async()=>{
    const body=Object.fromEntries(['source','question','mode'].map(k=>[k,$(k).value]))
    body.budget=Number($('budget').value)
    if(body.source!=='training'){
      for(const k of ['seed','capture','trial'])body[k]=Number($(k).value)
      body.profile=$('profile').value
    }
    show(await api('sessions',body))
    if(auto)await play()
    await historyList()
  })
}
$('history').onchange=()=>{if($('history').value)guard(async()=>show(await api('sessions/'+$('history').value)))}
$('cancel').onclick=()=>change('cancel');$('next').onclick=()=>change('step')
$('resume').onclick=()=>guard(async()=>{await play();await historyList()})
for(const kind of ['json','md'])$(kind).onclick=()=>guard(async()=>{
  const text=kind==='md'?(await api('sessions/'+session.id+'/report')).markdown:JSON.stringify(session,null,2)
  const a=node('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}))
  a.download=session.id+'.'+kind;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
})
async function metrics(){
  const id=$('bench').value
  if(!id)return
  const {manifest:m,stats}=await api('benchmarks/'+id)
  const table=node('table'),head=node('tr')
  for(const col of ['模式 / 预算 / 条件','回放','正确','错误','拒答','无效','核验错误','平均成本'])head.append(node('th',col))
  table.append(head)
  for(const [key,v] of Object.entries(stats).sort((a,b)=>Number(b[0].endsWith('all'))-Number(a[0].endsWith('all')))){
    const row=node('tr')
    for(const val of [key,v.n,v.correct,v.wrong,v.abstain,v.invalid,v.verified_wrong,v.avg_cost])row.append(node('td',val))
    table.append(row)
  }
  $('stats').replaceChildren(node('h2',m.model+' · '+m.episodes+' 次回放'),node('p','各条件重复使用相同窗口，all 为合计。原始判断与核验后的错误分开统计。'),detail(m),table)
}
$('invest').onclick=()=>tab(false)
$('compare').onclick=()=>guard(async()=>{tab(true);$('bench').replaceChildren()
 const jobs=await Promise.all((await api('benchmarks')).map(async id=>({id,n:(await api('benchmarks/'+id)).manifest.episodes})))
 for(const {id,n} of jobs.sort((a,b)=>b.n-a.n))$('bench').add(new Option(n+' 次回放 · '+id,id))
 await metrics()})
$('bench').onchange=()=>guard(metrics)
guard(async()=>{
  cat=await api('catalog')
  $('source').onchange()
  for(const x of cat.captures)$('capture').add(new Option((x.backend==='hccl'?'Ascend · HCCL':'CPU · Gloo')+' / '+(x.capture+1),x.capture))
  $('capture').value=cat.captures.length-1
  cat.profiles.forEach((p,i)=>$('profile').add(new Option(p+' · '+['完整观测','可追加查询','对端不可达','提交字段缺失','阶段计时超时','证据过期','仅对端汇总'][i],p)))
  $('profile').value='O01'
  await historyList()
  const h=await api('health')
  $('health').textContent='● '+(h.worker.model||'按需加载')+' · '+(h.worker.device||'CPU')
})
