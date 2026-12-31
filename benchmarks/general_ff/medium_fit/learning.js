(()=>{
'use strict'
const $=id=>document.getElementById(id)
const src=JSON.parse($('source').textContent)
const keys=Object.keys(src)
const tone=['#707c8e','#087d70','#1b5aa1','#ac4b2b']
const fmt=(n,d=4)=>Number(n).toFixed(d)
const show=n=>Number(n).toLocaleString('en-US')
const opt=(key,h)=>`<option value="${key}">${h}</option>`
const btn=(k,h)=>`<button type="button" data-name="${k}">${h}</button>`
const head=(q)=>q==='72A'?'分阶静电':q==='65A'?'短程读出':'静电与短程配套'
const table=(fields,rows,select=[])=>`<thead><tr>${fields.map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>${rows.map((r,i)=>'<tr class="'+(select[i]?'active':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody>`
let p,e,fields,all,main
function pick(k) {
 p=src[k];e=k==='72A'
 const f=p.formal,u=f.active
 document.querySelectorAll('nav button').forEach(v=>v.setAttribute('aria-pressed',String(v.dataset.name===k)))
 $('intro').textContent='冻结 3,769 万参数的 R1 主干。每种分子图先生成参数表，进入原生势函数后，每一步网络调用为零。'
 $('kpis').innerHTML=[['候选数 × 步数',p.count+' × '+show(p.steps)],['原子对容量',show(p.batch)],['每步中位耗时',fmt(p.step,2)+' ms'],['稳定段 GPU 均值',fmt(u.load,1)+'%']].map(([s,v])=>`<div class="kpi"><span class="small">${s}</span><b>${v}</b></div>`).join('')
 fields=e?['综合开发分','DES 静电','小分子静电','中等分子静电','小分子偶极','中等分子偶极']:['综合开发分','DES 能量','小分子能量','小分子合力','中等分子能量','中等分子合力']
 $('branch').innerHTML=(e?[['2','二阶 · 含四极'],['1','一阶 · 含偶极'],['0','零阶 · 电荷']]:[['mutual','P2 · 互极化'],['static','S2 · 静态']]).map(v=>opt(...v)).join('')
 $('metric').innerHTML=fields.map((f,i)=>opt(i,f)).join('')
 $('rule').textContent=(e?'每阶比较仅调指数的 K 与同时调电荷和指数的 QK。联合组加入中等分子，旧域组用于对照。':'τ 表示补充域中分给中等分子的权重，τ = 0 是等预算旧域对照。')+' 这里仅显示开发集。拖动滑块或点选曲线可查看每次验证。'
 $('criterion').textContent=e?'各阶基准分别归一到 1。两组偶极向量平均误差较起点上升不得超过 0.03 D。图中保留未通过偶极限制的原始分数，但这些点不能入选。颜色底纹表示入选的联合分支。':'归一化开发分越低越好。依次按 15%、15%、10%、30%、30% 加权，单项为逐对 MAE 与一半逐对 RMSE 之和。只在 τ 大于零的候选中选模，底纹表示选中的分支。'
 $('units').textContent=(e?'静电能量单位为 kcal/mol，偶极向量误差为 D。':'能量单位为 kcal/mol，合力指刚体片段三维合力残差的模，单位为 kcal/(mol·Å)。')+' 表内分项为逐对均值。数值仅适用于这里的气相分子对。'
 const cal=p.cal
 const gpu=(name,usage,period,seconds,ttl)=>[name,usage.count,fmt(usage.load,1)+'%',fmt(usage.median,1)+'%',show(usage.peak_MiB),period,fmt(seconds,1),ttl]
 $('gpu').innerHTML=table(['阶段','采样数','平均利用率','中位利用率','峰值 MiB','时间口径','耗时 s','回收 s'],[
 gpu('校准与恢复',cal.measured,'作业脚本',cal.job_s,fmt(cal.retained,1)),
 gpu('正式拟合',f.measured,'作业脚本',f.job_s,fmt(f.retained,1)),
 gpu('正式拟合稳定段',u,'步 256 至 8,192',f.checkpoint_span_s,'同一作业')])
 $('expenditure').textContent=`单张 A100 80 GB。首个检查点用时约 ${fmt(f.pre_first_s,1)} 秒。后续训练每秒约处理 ${fmt(p.speed/1e6,1)} 百万个原子接触。校准和正式任务均已回收。`
 $('seals').innerHTML='<p>单独拟合 '+p.tiny+' 步小样本。每次选择均通过原始图复算。这里不展示独立确认数据或分子身份。</p>'+[['校准作业',cal.id],['正式作业',f.id],['模型清单',p.seal],['开发复算',p.replay],['训练方案',p.spec],['资源记录',p.runtime]].map(([a,b])=>`<p>${a}　<code>${b}</code></p>`).join('')
 selectBranch()
}
function selectBranch(){
 const kind=$('branch').value
 const id=e?('r'+kind+'_joint'):kind
 main=p.choices[id]
 all=(e?['k_old','qk_old','k_joint','qk_joint'].map(x=>'r'+kind+'_'+x):['control','low','half','high'].map(x=>x+'_'+kind)).map((k,i)=>{
 const desc=e?['K 旧域','QK 旧域','K 联合','QK 联合'][i]:['τ = 0','τ = 0.2','τ = 0.5','τ = 0.8'][i]
 return {...p.arms[k],k,label:desc+(k===main?' · 入选':''),color:tone[i]}
 })
 $('legend').innerHTML=all.map(r=>`<span><i style="background:${r.color}"></i>${r.label}</span>`).join('')
 const rows=all.map(r=>{
 const v=r.curve[r.best/256]
 return [r.label,show(r.best),...v.slice(0,6).map(x=>fmt(x)),...(e?[v[6]?'通过':'未通过']:[])]
 })
 rows.unshift(['起点','0',...all[0].curve[0].slice(0,6).map(x=>fmt(x)),...(e?['基准']:[])])
 $('comparison').innerHTML=table(['候选','步数',...fields,...(e?['偶极限制']:[])],rows,[false,...all.map(r=>r.k===main)])
 locate()
}
function locate(){$('step').value=String(p.arms[main].best/256);render()}
function render(){
 let j=Number($('step').value),m=Number($('metric').value)
 const width=Math.max(240,$('chart').clientWidth),height=width<550?280:300,L=63,R=12,B=34,T=16
 const values=all.flatMap(row=>row.curve.map(z=>z[m]))
 let lo=Math.min(...values),hi=Math.max(...values)
 const pad=Math.max(.0005,(hi-lo)*.1);lo=Math.max(0,lo-pad);hi+=pad
 const X=i=>L+(width-L-R)*i/32, Y=v=>T+(height-T-B)*(hi-v)/(hi-lo)
 const text=(x,y,v,anchor='end')=>`<text x="${x}" y="${y}" fill="#4b616e" font-size="12" text-anchor="${anchor}">${v}</text>`
 let svg=''
 for(let i=0;i<=4;i++){
 const val=lo+(hi-lo)*i/4,y=Y(val)
 svg+=`<path d="M${L},${y}H${width-R}" fill="none" stroke="#e2eaea"/>`+text(L-8,y+4,fmt(val,hi-lo<.03?4:3))
 }
 for(let i=0;i<=32;i+=width<550?8:4)svg+=text(X(i),height-9,String(256*i),i===32?'end':i===0?'start':'middle')
 svg+=`<path d="M${X(j)},${T}V${height-B}" stroke="#70898c" stroke-dasharray="4 4"/>`
 const ordered=all.slice().sort((a,b)=>(a.k===main)-(b.k===main))
 for(const row of ordered) {
 const coords=row.curve.map((z,i)=>`${X(i)},${Y(z[m])}`).join(' ')
 svg+=`<polyline fill="none" points="${coords}" stroke="${row.color}" stroke-width="${row.k===main?3:1.9}" stroke-linejoin="round" ${(e?row.k.endsWith('_old'):row.k.startsWith('control'))?'stroke-dasharray="5 4"':''}/>`
 svg+=`<circle cx="${X(j)}" cy="${Y(row.curve[j][m])}" r="4" stroke="white" stroke-width="1.2" fill="${row.color}"/>`
 }
 $('chart').innerHTML=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${fields[m]} 随训练步数变化">${svg}</svg>`
 $('point').textContent='第 '+show(j*256)+' 步'
 const rows=all.map(row=>{
 const v=row.curve[j],base=row.curve[0][m],ratio=base>1e-12?(v[m]/base-1)*100:0
 return [row.label,fmt(v[m]),(ratio>0?'+':'')+fmt(ratio,2)+'%',fmt(v[0]),...(e?[v[6]?'通过':'超限']:[])]
 })
 $('detail').innerHTML=table(['候选',fields[m]+' 当前值','相对起点','开发分',...(e?['偶极限制']:[])],rows,all.map(r=>r.k===main))
 $('explain').textContent='入选检查点为 '+show(p.arms[main].best)+' 步。'+(e?'每阶单独选模，两个旧域加权误差的增幅上限为 10%。':'只使用开发分选择。旧域任一加权误差增加超过 12% 的分支不推荐。')
}
$('runs').innerHTML=keys.map(k=>btn(k,k+' · '+head(k))).join('')
$('runs').addEventListener('click',ev=>{if(ev.target.dataset.name)pick(ev.target.dataset.name)})
$('branch').onchange=selectBranch;$('metric').onchange=render;$('step').oninput=render;$('best').onclick=locate
$('chart').addEventListener('click',ev=>{const r=$('chart').getBoundingClientRect();$('step').value=String(Math.max(0,Math.min(32,Math.round((ev.clientX-r.left-63)/(r.width-75)*32))));render()})
window.addEventListener('resize',render)
pick(keys[0])
})()
