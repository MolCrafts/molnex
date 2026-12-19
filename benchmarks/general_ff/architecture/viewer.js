"use strict";
const $=id=>document.getElementById(id),put=(id,html)=>{$(id).innerHTML=html;};
const F=(v,p=3)=>Number(v).toFixed(p).replace(/^-/,"−"),signed=(v,p=3)=>(v>0?"+":"")+F(v,p),sci=v=>Number(v).toExponential(2),pct=(v,p=1)=>F(100*v,p)+"%";
const fill=(id,values,chosen)=>{put(id,Object.entries(values).map(([v,t])=>`<option value="${v}">${t}</option>`).join("")); if(chosen)$(id).value=chosen;};
const change=(ids,fn)=>ids.split(" ").forEach(id=>$(id).addEventListener("change",fn));
function tabs(id,fn){let buttons=$(id).querySelectorAll("button");buttons.forEach(b=>b.onclick=()=>{buttons.forEach(q=>q.setAttribute("aria-pressed",String(q===b)));fn(b.dataset.v)})}
function table(keys,rows,i=-1){
  const tr=(vals,k,hl)=>`<tr class="${hl?"mark":""}">${vals.map(s=>`<${k}>${s}</${k}>`).join("")}</tr>`;
  return `<div class="t"><table><thead>${tr(keys,"th",false)}</thead><tbody>${rows.map((r,j)=>tr(r,"td",j===i)).join("")}</tbody></table></div>`
}
function bars(values,chosen=1,digits=3){
 const top=Math.max(1e-15,...values.map(row=>row[1]));
 return '<div class="bars">'+values.map(([label,v],i)=>`<div class="barrow"><span>${label}</span><div class="track"><div style="width:${100*v/top}%;background:${i===chosen?"#00786b":i===0?"#c0643b":"#55678a"}"></div></div><strong>${F(v,digits)}</strong></div>`).join("")+"</div>";
}
const SC=D.scans, names={reference:"量化参考",...SC.models}, green="#007668",red="#bf582a",navy="#243159";
const metrics=["能量","扭矩"],unit=["kcal/mol","kcal/(mol·rad)"];
const lineKeys=["isopropanol-CO","tertbutanol-CO","propane-CC","isopropanol-CC","tertbutanol-CC","ethanol-CO","ethanol-CC","ethane-CC","methanol-CO","dme-CO"];
fill("scan",Object.fromEntries(lineKeys.map(k=>[k,SC.names[k]])));
fill("model",Object.fromEntries(Object.entries(SC.models).filter(([k])=>k!=="base")),"multiple");
fill("surface",names,"multiple");
let metric=0,cell=84,mapMode="energy",offset=null;
function plot(){
 const key=$("scan").value,m=$("model").value,profiles=SC.curves[key],ids=["reference","base",m],ix=+$("angleIndex").value;
 const series=ids.map(k=>metric?profiles[k].f.map(t=>t[0]):profiles[k].e);
 const colors=[navy,red,green];
 put("chartTitle",SC.names[key]);put("unit",unit[metric]);
 put("legend",ids.map((k,i)=>`<span class="${i===1?"dash":""}" style="--color:${colors[i]}">${names[k]}</span>`).join(""));
 const w=Math.max(280,Math.floor($("curve").clientWidth)),h=w<510?243:295;
 const L=43,R=w-10,T=14,B=h-35;
 const all=series.flat(),min=Math.min(0,...all),max=Math.max(0,...all),pad=(max-min)*.07;
 const lo=min-pad,hi=max+pad,X=i=>L+(R-L)*i/23,Y=y=>T+(B-T)*(hi-y)/(hi-lo);
 const line=(x1,y1,x2,y2,color="#dfe6e1",attr="")=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" ${attr}/>`;
 let content="";
 const step=[.05,.1,.2,.25,.5,1,2,2.5,5,10].find(s=>(hi-lo)/s<=6)||10;
 for(let a=Math.ceil(lo/step);a<=Math.floor(hi/step);a++){
  let y=Y(a*step);
  content+=line(L,y,R,y,a?"#e4e9e5":"#a6b5b0")+`<text x="${L-7}" y="${y+4}" text-anchor="end">${F(a*step,step<.1||step===.25?2:1)}</text>`;
 }
 for(let a of (w<480?[0,6,12,18,23]:[0,4,8,12,16,20,23])){
  content+=`<text x="${X(a)}" y="${B+23}" text-anchor="${a===23?"end":a===0?"start":"middle"}">${7.5+15*a}°</text>`
 }
 content+=line(X(ix),T,X(ix),B,"#819b98",'stroke-dasharray="3 3"');
 series.forEach((v,i)=>{
    let points=v.map((y,j)=>X(j)+","+Y(y)).join(" ");
    content+=`<polyline points="${points}" fill="none" stroke="${colors[i]}" stroke-width="${i===2?2.8:2.15}" stroke-linecap="round" stroke-linejoin="round" ${i===1?'stroke-dasharray="5 5"':""}/>`;
    if(!metric){
      let j=v.indexOf(Math.min(...v));
      content+=`<rect x="${X(j)-3.2}" y="${Y(v[j])-3.2}" width="6.4" height="6.4" fill="white" stroke="${colors[i]}" stroke-width="1.7"/>`;
    }
 });
 series.forEach((v,i)=>{content+=`<circle class="circle" cx="${X(ix)}" cy="${Y(v[ix])}" r="4.7" fill="${colors[i]}"/>`});
 put("curve",`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${SC.names[key]}三条${metrics[metric]}曲线">${content}</svg>`);
 offset={w,L,R};
 put("angle",(7.5+ix*15)+"°");
 put("readings",ids.map((k,i)=>`<div><span>${names[k]}</span><b style="color:${colors[i]}">${F(series[i][ix])}</b></div>`).join(""));
 const minimum=k=>profiles[k].min[0]+"°",original=profiles.base.mae[metric],improved=profiles[m].mae[metric];
 const isNew=lineKeys.indexOf(key)<5;
 put("insight",`<div class="kicker">${isNew?"新分子 · 未用于拟合":"已见分子 · 新几何"} / 24 个角度</div>
 <h3>${metrics[metric]}平均绝对误差</h3>
 <div class="focus"><div><b>${F(original)} → ${F(improved)}</b><span>60A P2 与 ${names[m]} · ${unit[metric]}</span></div></div>
 <h3>最低能量构象</h3>
 ${table(["方法","角度","参考能量代价"],ids.map(k=>[names[k],minimum(k),F(profiles.reference.e[(profiles[k].min[0]-7.5)/15]-Math.min(...profiles.reference.e))]),2)}
 <p class="help">取模型预测的最低点，读取该处比量化最低点高多少 kcal/mol。曲线连线用于引导视线。</p>
 <div class="sep small">固定其他项时，仅调三重项所能达到的${metrics[metric]} MAE 下界为 <b>${F(SC.bounds[key][metric?"torque_mae":"energy_mae"])}</b> ${unit[metric]}。</div>`);
}
function pick(x){
 if(!offset)return;
 const box=$("curve").getBoundingClientRect(),p=offset;
 const j=Math.max(0,Math.min(23,Math.round(((x-box.left)/box.width*p.w-p.L)*23/(p.R-p.L))));
 if(j!==+$("angleIndex").value){$("angleIndex").value=j;plot()}
}
$("curve").onclick=e=>pick(e.clientX);
$("curve").onpointermove=e=>{if(e.pointerType==="mouse"&&e.buttons===1)pick(e.clientX)};
$("angleIndex").oninput=plot;
change("scan",()=>{const v=SC.curves[$("scan").value].reference.min[0];$("angleIndex").value=(v-7.5)/15;plot()});
change("model",plot);
tabs("measure",k=>{metric=+k;plot()});
function profileTable(){
 const g=SC.groups[$("aggregate").value],keys=Object.keys(SC.models);
 put("profileTable",table(["方案","能量 MAE","扭矩 MAE","能量 RMSE","势垒 MAE"],keys.map(k=>[names[k],...["energy_mae","torque_mae","energy_rmse","barrier_mae"].map(z=>F(g[k][z]))]),keys.indexOf("multiple")));
}
function heat(){
 const m=$("surface").value,r=SC.curves["ethanol-map"],a=r[m],q=r.reference;
 const error=mapMode==="error",low=Math.min(...a.e);
 const values=a.e.map((v,i)=>error?v-q.e[i]:v-low),max=Math.max(...values.map(Math.abs),1e-10);
 const data=error?"#295d92,#f4f4ed,#b84529":"#eff5e9,#006b60";
 put("scale",`<span>${error?F(-max,1):0}</span><i style="background:linear-gradient(90deg,${data})"></i><span>${F(max,1)} kcal/mol</span>`);
 const refMin=q.e.indexOf(Math.min(...q.e));
 let out='<span class="corner">φ / °</span>';
 for(let i=0;i<12;i++)out+=`<span class="${i%2?"hide":"top"}">${7.5+i*30}</span>`;
 for(let j=0;j<8;j++){
  out+=`<span>${7.5+j*45}</span>`;
  for(let i=0;i<12;i++){
    const k=i*8+j,v=values[k],w=Math.abs(v)/max,base=error?[244,244,237]:[239,245,233],edge=error?(v<0?[41,93,146]:[184,69,41]):[0,107,96];
    const color=base.map((c,n)=>Math.round(c+(edge[n]-c)*w)).join(",");
    const label=`C–C ${7.5+i*30}° · C–O ${7.5+j*45}° · ${F(v)} kcal/mol`;
    out+=`<button class="${k===refMin?"qm":""}" data-cell="${k}" aria-label="${label}" title="${label}" aria-pressed="${k===cell}" style="background:rgb(${color});color:${w>.65?"white":"#132f35"}">${F(v,1)}</button>`
  }
 }
 put("heat",out);
 function select(k){
   cell=k;$("heat").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.cell===k)));
   put("surfaceInfo",`<div class="kicker">C–C ${7.5+Math.floor(k/8)*30}° &nbsp; C–O ${7.5+k%8*45}°</div>
    <h3>${names[m]} · ${error?"能量误差":"距自身最低点"}</h3>
    <div class="focus"><b>${F(values[k])} kcal/mol</b></div>
    ${table(["方法","能量","τ C–C","τ C–O"],[...new Set(["reference","base",m])].map(n=>[names[n],F(r[n].e[k]),...r[n].f[k].map(v=>F(v,2))]))}
    <p class="small">预测最低点 <b>${a.min.join("°, ")}°</b><br>参考最低点 <b>${q.min.join("°, ")}°</b></p>
    <p class="help">表中能量各自去均值。误差图显示去均值后的预测减参考。扭矩按两个转轴分别列出。</p>`);
 }
 $("heat").querySelectorAll("button").forEach(b=>b.onclick=()=>select(+b.dataset.cell));
 select(cell)
}
change("aggregate",profileTable);change("surface",heat);
tabs("mapMode",v=>{mapMode=v;heat()});

const subsets={all:"全部构型",near:"近接触",mid:"中距离",far:"远距离",category_P:"含磷",category_S:"含硫",category_halogen:"卤素层",category_light:"轻元素层",face_True:"面接触",face_False:"非面接触"};
fill("stratum",subsets);
const interval=(a,b,n)=>"["+F(a,n)+", "+F(b,n)+"]";
function total(){
 const k=$("stratum").value,mode=$("polar").value,c=D.static[k],p=mode==="mutual"?"p":"s";
 put("population",c.pairs+" 个分子对 · "+c.frames+" 帧");
 const a=c.metrics.r2.mae,b=c.metrics.r2_joint.mae,t=c.difference;
 const labels=["电荷","至偶极","至四极"];
 put("staticInfo",`<div class="row"><h2>永久静电的误差</h2><span class="unit">冻结单体密度的库仑能 · kcal/mol</span></div>
 <div class="duo">
 <div class="focus"><div><span>二阶静电 MAE，从 R1 到 72A</span><b>${F(a)} → ${F(b)}</b></div><div>误差减小的分子对占 ${pct(t.better)}</div></div>
 ${table(["最高阶","R1","72A","72A 的 P95"],labels.map((s,j)=>[s,F(c.metrics["r"+j].mae),F(c.metrics["r"+j+"_joint"].mae),F(c.metrics["r"+j+"_joint"].p95)]),2)}
 </div>
 <p class="help">二阶分支只修正穿透指数，保持电荷和永久多极不变。${k==="all"?"按分子对重采样的 MAE 差 95% 区间为 "+interval(t.pairs.lower,t.pairs.upper,3)+"，按重复单体重采样为 "+interval(t.endpoints.lower,t.endpoints.upper,3)+"。":"分组只作诊断，不单独选择模型。"}下方的总能另有参考，直接比较两种误差的大小不能确定哪一项有问题。</p>`);
 $("polarLabel").hidden=!D.total;
 if(!D.total){$("energyInfo").hidden=true;$("cancellation").hidden=true;$("controlInfo").hidden=true;return}
 const data=D.total.groups[k],h=data.branches[mode],v=data.m;
 const ids=[p+"60r2",p+"65r2","shift65_"+mode,p+"78r2","ff","pol"],model=["60A","65A","只换指数","78A 重拟合","ByteFF-26","ByteFF-Pol-25"];
 put("energyInfo",[0,1].map(i=>`<div class="panel"><div class="row"><h3>${i?"片段合力误差":"总相互作用能 MAE"}</h3><span class="unit">${i?"kcal/(mol·Å)":"kcal/mol"}</span></div>
 ${bars(ids.slice(0,4).map((k,j)=>[model[j],v[k][i]]),1)}
 ${table(["同一组构型","ByteFF-26","ByteFF-Pol-25"],[[i?"合力误差":"能量 MAE",...ids.slice(4).map(k=>F(v[k][i]))]])}
 <p class="help">${i?"先求每帧三维片段合力差的模，再对构型取平均。":"只换指数保留 65A 的短程表。78A 在修正后的永久场上重拟合短程系数。"}</p></div>`).join(""));
 const dec=ids.slice(0,4).map(i=>data.terms[i]);
 put("cancellation",`<h2>哪些帧出现误差抵消？</h2>
 <div class="duo"><div class="focus"><div><span>静电更准，但只换指数后总能变差</span><b>${h.conflict} / ${c.frames} 帧</b></div>
 <div>占本组 ${pct(h.fraction)}，其中 ${h.recovered} 帧在重拟合后比只换指数更准。</div></div>
 <div class="explain">把总能误差拆成永久静电误差和其余项的合计。两者异号时可能相互抵消。平方误差的交叉项越负，抵消越强。其余项含排斥、色散、诱导及参考方法的差异，无法单独归作诱导能。</div></div>
 ${table(["模型","总 RMSE","静电 RMSE","其余项 RMSE","交叉项","异号帧"],dec.map((x,i)=>[model[i],F(x.total.rmse),F(x.permanent.rmse),F(x.remainder.rmse),signed(x.cross),pct(x.different_sign)]),2)}
 <p class="help">RMSE 的单位为 kcal/mol。交叉项等于两部分误差乘积均值的两倍，单位为 (kcal/mol)²。所有帧的总能变化与单独更换穿透指数的静电变化相比，最大差为 ${sci(Math.max(...Object.values(D.total.checks)))} kcal/mol。</p>`);
 const verdicts=[D.total.first,D.total.second];
 const ci=(z,i)=>interval(z.lower[i],z.upper[i],3);
 put("controlInfo",`<h3>预先约定的主检验 · 全部 384 对，互极化</h3>
 ${table(["比较","能量误差差值","合力误差差值","两项均通过"],D.total.contrasts.map((z,j)=>[j?"78A − 65A":"65A − 60A",signed(z.mean[0]),signed(z.mean[1]),verdicts[j]?"是":"否"]))}
 ${table(["95% 区间","按分子对重采样","按重复单体重采样"],D.total.contrasts.flatMap((z,j)=>["能量","合力"].map((k,i)=>[(j?"78A − 65A":"65A − 60A")+" · "+k,ci(z.pairs,i),ci(z.endpoints,i)])))}
 <p class="help">近距离构型对 ByteFF-26 的误差影响很大。这里的构型来自指定接触采样，不能代表常温液体。两组检验共用同一批确认分子。推荐还要求在开发集达标，并且对分子对和重复单体分别重采样后，两项 95% 区间的上界均小于零。气相的统计选择不自动改变周期 MD 参数。ByteFF 的数值只在完整相互作用能与合力上并列。</p>`)
}
change("stratum polar",total);
const T=D.transfer,arms={element:"元素表",r1:"R1 环境",element_iso:"元素等迹",r1_iso:"R1 等迹",dipole:"均匀场拟合",gradient:"含场梯度拟合",pol:"ByteFF-Pol-25"};
function samples(){
 const key=$("subset").value;
 const keys=Object.keys(T.values).filter(k=>key==="all"||(key==="water")===k.startsWith("01"));
 fill("trimer",Object.fromEntries(keys.map(k=>[k,k.startsWith("01")?k+" · 水":k])),keys.includes("01c")?"01c":keys[0]);
 response()
}
function response(){
 const k=$("subset").value,id=$("trimer").value,s=T.scores[k],r=T.values[id];
 put("trimerBars",`<h3>三体能量 MAE · kcal/mol</h3>
 ${bars(T.variants.map(m=>[arms[m],s[m].mae]),T.variants.indexOf("element"))}
 <p class="help">相同永久二阶场。每次用三聚体相互作用能减去三个组成二聚体的能量。关闭穿透和短程。纯水只有一个家族、三个构型。</p>`);
 put("trimerValues",`<h3>构型 ${id} · 参考值 ${F(r.reference)} kcal/mol</h3>
 ${table(["方法","三体能量","有符号误差"],T.variants.map(m=>[arms[m],F(r[m]),signed(r[m]-r.reference)]),1)}
 <p class="help">R1 环境头只有单体均匀场监督。水没有出现在训练图中。原生复算保留固定的永久多极矩。</p>`);
}
function responseDetails(){
 const r=T.uniform.test.metrics;
 put("uniform",`<h2>单分子响应变准，三体能量仍可能变差</h2>
 <div class="duo">
 ${table(["单体模型","每原子张量误差","各向同性 MAE","相对误差"],["element","context","r1"].map((m,i)=>[["元素表","B5 环境","R1 环境"][i],F(r[m][0],4),F(r[m][1],4),F(r[m][3],2)+"%"]),2)}
 <div class="note">均匀场测试包含 2,460 个分子，按骨架分为 728 组。张量误差与各向同性误差单位为 Å³。下方 69 个三聚体检验邻近分子产生的局部场。当前 R1 环境头仅供诊断。</div></div>`);
 const f=T.field;
 if(f){
  const methods=T.variants.filter(k=>k!=="pol");
  put("field",`<h2>单体响应的大小与分配</h2>
  <p class="explain">对 24 种单体计算三种均匀场和五种场梯度。等迹解将两套模型的各向同性极化率分别校准到同一量化值。另两组各自从 R1 等迹解出发，用每个化学等价类的自由参数分别拟合 3 × 3 或 8 × 8 响应矩阵。</p>
  <div class="duo">
  <div><h3>水 · 量化参考 ${F(f.target)} Å³</h3>
   ${table(["模型","O 位点","H 位点","分子平均"],methods.map(k=>[arms[k],F(f.molecule[k].alpha[0]),F(f.molecule[k].alpha[1]),F(f.molecule[k].iso)]))}</div>
  <div><h3>24 个分子的平均响应误差</h3>
  ${table(["模型","均匀场","混合块","梯度块","整体相对"],methods.map(k=>[arms[k],F(f.stats[k].uniform),F(f.stats[k].mixed),F(f.stats[k].gradient),pct(f.stats[k].relative)]))}</div></div>
  <p class="help">场梯度采用 3 Å 特征长度，三个矩阵块的 Frobenius 误差均以 Å³ 表示。等迹初值处，均匀场雅可比在 ${f.stats.dipole.deficient} 个分子上缺秩，加入场梯度后为 ${f.stats.gradient.deficient} 个。局部满秩并不保证唯一解。</p>
  <div class="warning">等迹、均匀场拟合和含梯度拟合都使用了各自分子的量化参考。它们用于定位瓶颈，不能替新分子直接导表。</div>`)
 }else{$("field").hidden=true}
 const x=T.limits.filter(q=>q.family==="polyene");
 put("limits",`<h3>长链上最大的响应主值 · Å³</h3>
 ${table(["多烯","参考方法","文件主值","R1","自由位点拟合","张量误差"],x.map(r=>["C"+r.carbon,r.method,F(r.target,1),F(r.r1,1),F(r.best,1),pct(r.residual)]))}
 <p class="help">对每个分子单独放开所有等价类的标量极化率，保留 Thole 0.39 和位点范围。局部优化只说明已找到的解能达到什么水平。CCSD 和 B3LYP 分开解释。<a href="https://archive.materialscloud.org/records/rmp9p-1k216/" target="_blank" rel="noopener">AlphaML 数据说明</a></p>
 <p class="small">C₆₀ 的文件各向同性响应为 208.0 Å³，与<a href="https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.1.033158" target="_blank" rel="noopener">独立气相实验</a>的 87.4 Å³ 有明显冲突。当前几何下全碳等价标量模型的数值上界为 98.03 Å³。使用合适的标量能达到实验中心值，R1 的实际输出为 51.68 Å³。</p>`)
}
change("subset",samples);change("trimer",response);

function native(){
 const rank=+$("rank").value,pen=+$("pen").checked,polar=+$("induce").checked;
 const a=T.switches["rank"+rank+"-pen"+pen+"-polar"+polar],total=a[0]+a[1];
 put("switch",`<h2>按图和相互作用裁剪</h2>
 <div class="focus"><div><span>H、C、O 体系保留的 R1 参数</span><b>${a[0].toLocaleString("en-US")}</b><span>完整 R1 有 37,689,356 个参数。环境极化头另计 ${a[1].toLocaleString("en-US")} 个。</span></div></div>
 <div class="quick"><span>${a[2]} 个分片与清单文件</span><span>主干 2 次</span><span>每步回调 0 次</span></div>
 ${table(["原生单点核验","最大绝对差"],[["能量 · kcal/mol",sci(a[3])],["力 · kcal/(mol·Å)",sci(a[4])]])}
 <p class="help">这是 2 个甲醇和 1 个乙炔组成的孤立算例，关闭短程，仅做单点。${polar?"只在选用时读取环境极化头，缺少权重立即报错。":"不包含环境极化权重。"}完整与裁剪权重生成相同的原生输入。</p>`);
 put("periodic",`<h2>多谐波的原生周期复算</h2>
 <div class="quick"><span>24 个原子</span><span>2 个乙醇 + 2 个水</span><span>0.05 fs × 256 步</span></div>
 ${table(["PME 网格","记录帧数","能量差","原子力差"],["quick","full"].map(k=>{let v=D.periodic[k];return [v.grid[0]+"³ · "+v.grid[1]+" 阶",v.frames,sci(v.errors.total),sci(v.errors.site)]}))}
 <p class="small">由 MolPy 启动 LAMMPS。两套设置都直接读入含多谐波表的输入，独立核对记录点的能量和原子力。单位分别为 kcal/mol 和 kcal/(mol·Å)。</p>
 <div class="warning">此例使用原版 60A P2 的极化约定。每条 12.8 fs，仅验证参数导出与计算的一致性。</div>`);
}
change("rank pen induce",native);
function liquid(){
 const w=D.liquid;
 if(!w){$("water").hidden=true;return}
 const terms=w.terms.pressure.combined.contributions;
 put("water",`<div class="panel"><h2>729 个水分子 · 固定密度 NVT</h2>
 <p class="small">每个分支 3 个独立速度种子，每条 65,536 步，步长 1 fs。取最后 32.768 ps，密度固定为 997 kg/m³。LAMMPS 22 Jul 2025 Update 4，双精度 FFTW3 与 MPICH 5.0.2。</p>
 ${table(["60A","温度 K","压力 atm","种子间压力 SD","汽化焓估算 kcal/mol"],["S","P"].map(k=>{let a=w.summary[k];return [k+"2",F(a.temperature_K,2),F(a.pressure_atm,1),F(w.sd[k].pressure_atm,1),F(a.hvap_kcal_mol)]}))}
 <h3>同一构型交叉换表 · P2 相对 S2 的压力贡献</h3>
 ${table(["互极化","短程表","取样结构","质心动能","复算合计","完整时间窗"],[["field","table","structure","kinetic","replayed","window"].map(k=>signed(terms[k],1))])}
 <p class="help">单位为 atm。取每条轨迹的 8 个全原子构型，共 48 个，各算 8 种组合。该分解描述两个已观测轨迹集合，无法推断重新平衡后的密度。汽化焓仅按 RT−U/N 估算。</p></div>`)
}
const waterNames={base:"R1 原表",moment:"投影永久矩",uniform:"均匀场",local:"固定阻尼",joint:"完整矩阵",separate:"保留单源",cross:"全部交叉",allowed:"可共存交叉"};
const waterKeys=Object.keys(waterNames);
let selection=[1,3],mode="diff",outcome=0;
function contactGrid(restore=false){
 const d=D.near,n=+$("shell").value,m=$("waterModel").value,row=d.shells[n],a=d.models[m],p=a.blocks[n],q=row.matrix;
 const kind={single:"单源",overlap:"伙伴重叠",pair:"通过距离过滤"};
 const value=(i,j)=>mode==="diff"?p[i][j]-q[i][j]:mode==="ref"?q[i][j]:p[i][j];
 const high=Math.max(...row.cells.map(([i,j])=>Math.abs(value(i,j))),1e-12);
 const locate=(i,j)=>row.cells.find(v=>v[0]===Math.min(i,j)&&v[1]===Math.max(i,j));
 let grid="<span></span>"+q.map((_,j)=>"<span>"+(j+1)+"</span>").join("");
 for(let i=0;i<8;i++){
  grid+="<span>"+(i+1)+"</span>";
  for(let j=0;j<8;j++){
   const c=locate(i,j),z=value(i,j),amount=Math.abs(z)/high;
   const color=z<0?[27,94,130]:[186,68,30],bg=color.map(v=>Math.round(246-(246-v)*amount));
   const text=`${i+1} × ${j+1} · ${kind[c[4]]} · ${signed(z,5)} kcal/mol`;
   const css=c[4]==="overlap"?"conflict":i===j?"solo":"";
   grid+=`<button class="${css}" data-pos="${8*i+j}" title="${text}" aria-label="${text}" aria-pressed="${selection[0]===i&&selection[1]===j}" style="background-color:rgb(${bg.join(",")});color:${amount>.67?"white":"#152c36"}">${F(z,2)}</button>`;
  }
 }
 put("contact",grid);
 const marked=8*selection[0]+selection[1];
 $("contact").querySelectorAll("button").forEach(b=>{
  b.onclick=()=>{const j=+b.dataset.pos;selection=[Math.floor(j/8),j%8];contactGrid(true)};
  b.onkeydown=e=>{let diff={ArrowLeft:-1,ArrowRight:1,ArrowUp:-8,ArrowDown:8}[e.key];
    if(diff){e.preventDefault();let j=+b.dataset.pos+diff;if(j>=0&&j<64)$("contact").querySelector('[data-pos="'+j+'"]').click()}};
  if(restore&&+b.dataset.pos===marked)b.focus({preventScroll:true});
 });
 put("contactScale",`<span style="--color:#1b5e82">−${F(high,4)}</span><span style="--color:#d7dddb">0</span><span style="--color:#ba441e">+${F(high,4)}</span> · ${({diff:"预测减参考",model:"模型响应",ref:"电子响应"})[mode]}`);
 const [i,j]=selection,[,,oo,close,type]=locate(i,j);
 const totals={single:[0,0],overlap:[0,0],pair:[0,0]};
 row.cells.forEach(([x,y,,,k])=>{totals[k][0]++;totals[k][1]+=(p[x][y]-q[x][y])**2});
 const [ct,err]=totals.overlap;
 let kept=({joint:true,separate:type!=="overlap",cross:type!=="single",allowed:type==="pair",local:true})[m];
 const used=kept===undefined?"不使用该块训练":kept?"参与拟合":"不参与拟合";
 put("contactDetails",`<div class="row"><h2>外势 ${i+1} × ${j+1}</h2><span class="numeral">${kind[type]}</span></div>
 <div class="quick"><span>${waterNames[m]}</span><span>${used}</span></div>
 <div class="inspect"><span>量化 K<b>${F(q[i][j],4)}</b></span><span>预测 K<b>${F(p[i][j],4)}</b></span><span>残差<b>${signed(p[i][j]-q[i][j],4)}</b></span></div>
 <p class="explain">${type==="single"?"同一个来源在受体上产生的响应。K 的对角元等于单源二阶诱导能的负两倍。":"两个来源之间的 O–O 距离为 "+F(oo)+" Å，最短原子距离为 "+F(close)+" Å。交叉功等于 −Kᵢⱼ。"}</p>
 <div class="note">在 ${F(row.distance,2)} Å 这一层的 28 对组合里，有 ${ct} 对伙伴重叠。它们占当前方案交叉项平方误差的 <b>${pct(err/(err+totals.pair[1]))}</b>。</div>
 ${table(["组成","独立格数","各格 RMSE"],Object.entries(totals).map(([name,[n,v]])=>[kind[name],n,F(Math.sqrt(v/n),4)]))}
 <p class="help">统一用最短距离 1.45 Å、氧间距 2.40 Å 过滤训练伙伴。对角和非对角表内分别计数，非对角只取一次。验证组不做该过滤。</p>`);
 const bound=d.bounds;
 put("readoutInfo",`<h2>同一分子图的八套原生参数</h2>
 <p class="explain">冻结 R1。校准后水的分子偶极从 ${F(d.mu[0],4)} 到 ${F(d.mu[1],4)} e·Å。每套表在所有几何上共用。最后四行只改变拟合响应的监督范围，均允许 α 和 γ 变化。</p>
 ${table(["静态表","H 电荷 e","αO Å³","αH Å³","γ","均匀场","2.85 Å","3.65 Å","5.50 Å"],waterKeys.map(key=>[waterNames[key],...d.models[key].parameters.map(v=>F(v,4)),...d.models[key].errors.map(v=>pct(v))]),waterKeys.indexOf(m))}
 <p class="help">误差为完整训练块的相对 Frobenius 范数。保留单源会去除重叠的交叉项，全部交叉会去除对角，可共存交叉两者都去除。当前选择着色。原生引擎已完成 ${d.replay.count.toLocaleString("en-US")} 个单点，最大力差 ${sci(d.replay.force)} kcal/(mol·Å)。</p>
 <h3>任何三个位点的线性受体能解释多少</h3>
 ${table(["固定外场","互易 45 项","对称 16 项","再加半正定","近场 16 项","只留可共存交叉与均匀场"],["density","joint"].map((key,i)=>[i?"完整矩阵分支":"真实冻结场",...[0,1,2,4,5].map(j=>pct(bound[key][j],2))]))}
 <p class="help">前两列为固定外场下四块相对误差的均方根下界。半正定列为有对偶证书的可行上界，与下界相差小于 4×10⁻⁹。近场列仅用 2.85 Å 全矩阵。末列使用三层可共存交叉项和均匀场。两种目标的下界不能直接解释三体能的精度。</p>`);
}
function attribution(){
 const d=D.near,group=d.groups.all,methods=["element","r1","dipole","gradient"];
 put("transferInfo",`<h2>先前 69 个三聚体的误差来自哪一项</h2>
 <div class="duo"><div><h3>相对元素表的 MAE 变化</h3>
 ${table(["分支","受体内部","外场阻尼","相互耦合","最终 MAE"],methods.map(m=>[arms[m],...group[m].map((v,i)=>i===3?F(v,4):signed(v,4))]))}
 <p class="help">列出三处参数切换在全部六种顺序下的平均贡献。只用于解释先前 3B-69 结果。</p></div>
 <div><h3>三个水构型 · 最低阶诱导 MAE</h3>
 ${table(["O–O 距离比例","冻结密度场","点多极","原生阻尼"],d.series.map(v=>["× "+F(v.scale,2),...v.mae.gradient.map(x=>F(x,4))]))}
 <p class="help">固定含场梯度拟合的受体，沿距离放大构型，单独改变来源的场。两个表的能量单位为 kcal/mol。三例均未参与上方拟合。</p></div></div>`)
}
function waterTrial(){
 const d=D.triples,o=outcome,row=d.rows[+$("tripID").value],y=row.target[o];
 put("outcomeBars",`<h3>平均绝对误差 · kcal/mol</h3>${bars(waterKeys.map(m=>[waterNames[m],d.arms[m].mae[o]]),7,4)}
 <p class="help">每个三聚体等权。图中对照为水原图的静态原生参数。该组只评估构型外推。</p>`);
 put("gateReport",`<h3>两项预设验收</h3>
 ${table(["参数变化","本项 MAE 差","95% 区间","两项均通过"],Object.entries(d.tests).map(([k,t],j)=>{
 const b=d.pairs[k];return [["完整 − 原表","可共存 − 完整","可共存 − 原表"][j],signed(b.mean[o],4),interval(b.lower[o],b.upper[o],4),t.passed?"是":"否"]}))}
 <p class="help">两类误差分别至少降低 10%，三个种子的变化方向一致，按种子分层、按帧重采样后区间上端小于零。</p>
 <div class="note">${d.decision?"可共存交叉通过两组对照，仍需新批次复核。":"可共存交叉未同时通过两组对照，保持默认权重不变。"} 两次检验共用同一批构型。</div>`);
 put("tripEnergy",table(["静态表","参考","预测","有符号误差","全组 RMSE","绝对误差 P95"],waterKeys.map(m=>[waterNames[m],F(y,4),F(row.predictions[m][o],4),signed(row.predictions[m][o]-y,4),F(d.arms[m].rmse[o],4),F(d.arms[m].p95[o],4)]),7));
}
function startWater(){
 if(!D.near){document.querySelector("[data-section=near]").hidden=true;return}
 fill("waterModel",waterNames,"joint");
 fill("shell",Object.fromEntries(D.near.shells.map((r,i)=>[i,F(r.distance,2)+" Å"])));
 change("waterModel shell",()=>contactGrid());
 tabs("responseView",v=>{mode=v;contactGrid()});contactGrid();attribution();
 if(!D.triples)return;
 $("nearResults").hidden=false;
 fill("tripID",Object.fromEntries(D.triples.rows.map((r,i)=>[i,r.key.replaceAll("-"," · ")])));
 tabs("outcome",v=>{outcome=+v;waterTrial()});change("tripID",waterTrial);waterTrial()
}
startWater();
/* @DIAGNOSTICS@ */
/* @ISOLATION@ */
/* @INVERSION@ */
const views=[...document.querySelectorAll("[data-section]:not([hidden])")];
function show(id){
 if(!views.some(b=>b.dataset.section===id))id=D.inversion?"verdict":D.branches?"isolate":study?"sources":"torsion";
 views.forEach(b=>{const active=b.dataset.section===id;b.setAttribute("aria-pressed",String(active));$(b.dataset.section).hidden=!active});
 if(id==="torsion")plot();
 if(id==="inversion"&&D.inversion)drawInversion()
}
views.forEach(b=>{b.onclick=()=>{show(b.dataset.section);history.replaceState(null,"","#"+b.dataset.section)}});
window.onresize=()=>{if(!$("torsion").hidden)plot();if(D.inversion&&!$("inversion").hidden)drawInversion()};
window.onbeforeprint=()=>{if(D.inversion){$("inversion").hidden=false;drawInversion()}if($("torsion").hidden){$("torsion").hidden=false;plot()}};
window.onafterprint=()=>show(location.hash.slice(1));
put("seals",Object.entries(D.pins).map(([n,v])=>n+"   "+v).join("\n"));
show(location.hash.slice(1));heat();profileTable();total();responseDetails();samples();native();liquid();
