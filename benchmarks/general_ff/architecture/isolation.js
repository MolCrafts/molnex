"use strict";
function branchSketch(mode) {
 const primary=mode==="j", labels=["J   独立静电","S   静态总势","P   互极化总势"];
 const i=["j","s","p"].indexOf(mode);
 const txt=(x,y,s,c,bold=false)=>`<text x="${x}" y="${y}" text-anchor="middle" font-size="13.5" fill="${c}" font-weight="${bold?670:460}">${s}</text>`;
 const box=(x,y,w,h,color,edge)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="${color}" stroke="${edge}" />`;
 let content=box(3,48,96,60,"#edf4f2","#abcac6")+txt(51,72,"R1 图编码",green,true)+txt(51,93,"72A 永久场",navy);
 for(const [n,y] of [24,78,132].entries()){
  const on=n===i,ink=on?green:"#657982";
  content+=`<path d="M99 78 H117 V${y} H135 M288 ${y} H309" stroke="${on?green:"#cbd7d8"}" stroke-width="${on?2.7:1.3}" fill="none" />`;
  content+=box(135,y-19,153,38,on?"#e2f2ec":"#f7f8f7",on?green:"#d4dedc");
  content+=txt(211,y+5,["只接 J 接触头","78A 静态表","78A 配套表 + 互诱导"][n],ink,on);
  content+=box(309,y-19,116,38,on?green:"#fff",on?green:"#d4dedc")+txt(367,y+5,labels[n],on?"white":ink,true)
 }
 put("isoSketch",`<svg viewBox="0 0 429 156" role="img" aria-label="${labels[i]}。${primary?"只接入独立接触头":"只接入已配套的完整势"}">${content}</svg>`);
 put("isoPath",primary?'<div class="note"><b>保留研究入口 J</b>。只用冻结密度库仑标签监督接触项。不能将它再加进完整势，也不能作为单极电荷表使用。</div>':'<div class="note"><b>保留原有 '+mode.toUpperCase()+' 表</b>。编译时移除 J 接触头和公共总势修正。逐文件核对原生输入，避免依靠两张表在运行时互相抵消。</div>')
}
function branchView(){
 const data=D.branches,split=data.splits[$("isoSplit").value],key=$("isoLevel").value,m=$("isoMode").value,metric=+$("isoMetric").value;
 const group=split.exams[key],ref=group.modes[m],isJ=m==="j",flips=split.flips[key]||split.flips.near;
 const labels=[isJ?"72A 原表":"78A 原表","绝对距离",isJ?"独立接触头":"共享总势修正","直接叠加 J"];
 const got=ref.reports[isJ?2:0][metric],base=ref.reports[0][metric],obs=ref.reports[2][metric];
 const title=metric%2?"片段合力误差":"能量误差",unit=metric%2?"kcal/(mol·Å)":"kcal/mol";
 const audit=data.graph,chosen=m.toUpperCase(),codes=["J","S","P"],cell=audit.cases[chosen];
 const local=codes.map(k=>{const v=audit.cases[k];return [k,v.corrected+"/"+v.n,F(v.before),sci(v.after)]});
 put("isoFrame",`<div class="duo"><div><div class="row"><h3>局部轴修复了哪些原子力？</h3><span class="unit">原生对照 · ${audit.controls} 组</span></div>
 <p>${chosen} 的 ${cell.corrected} 组输入用刚体投影时，最坏原子力分量偏差为 <b>${F(cell.before)}</b>。用可选的 LAMMPS 局部轴扩展后降至 <b>${sci(cell.after)}</b>。这两项都与同一模型的能量导数比较。</p>
 <p class="help">其它输入的力文件逐字节相同。${audit.frames} 帧数值检查含构造样本，最大力差分偏差 ${sci(audit.worst.fd_atom)}。均为非周期单进程复算。</p></div><div>
 ${table(["模式","投影 / 总数","原投影","扩展轴"],local,codes.indexOf(chosen))}
 <p class="help">表中为需投影样本的最大分量误差，单位 kcal/(mol·Å)。此表汇总全部原生样本，绿色行随下方读出切换。</p></div></div>`);
 branchSketch(m);
 put("isoTitle",title+" · "+group.frames+" 帧");
 put("isoBars",checkBars(ref.reports.map((row,i)=>[labels[i],row[metric]]),v=>F(v),isJ?2:0));
 put("isoKey",inspected([["当前隔离路径",F(got)],["原表",F(base)],["试验值减原表",signed(obs-base)]]));
 const line=metric<2?"共享单体配对 95% 区间 ["+signed(ref.test.low[metric])+", "+signed(ref.test.high[metric])+"]。":"尾部和最大值为描述统计。";
 put("isoInterval",`单位为 ${unit}。${isJ?"独立接触头":"共享总势修正"}对原表的差值以零为界，负值表示误差减小。${line}绿色表示当前保留的路径。`);
 const rows=isJ?[["原表",null],["独立接触头","contact"]]:[["原表",null],["直接叠加 J","move"],["共享修正","contact"],["隔离后","isolated"]];
 const signs=rows.map(([label,k])=>[label,...["contact","scan","vector"].map(v=>{const r=flips[m+"_"+(k||"contact")][v];return k?r[1]+" / "+r[2]:r[0]+" / —"})]);
 const level=split.flips[key]?key:"near",name={near:"近层",middle:"中层",far:"远层"}[level];
 put("isoSigns",`<div class="row"><h3>力是否指错方向</h3><span class="unit">${name} · ${split.exams[level].pairs} 对</span></div>
 ${table(["读出","接触轴","拉开轴","整个矢量"],signs,signs.length-1)}
 <p class="help">每格为错误数 / 相对原表新增数。单轴比较投影正负，整力比较预测与参考力的点积。两组近层共 704 对，直接叠加给互极化总势新增 7 个整力反向，共享修正新增 2 个。隔离后没有新增，原表已有的错误仍保留。</p>`);
 const proof=data.modes[m.toUpperCase()];
 put("isoProof",`<div class="row"><h3>裁剪后交给 LAMMPS</h3><span class="unit">${m.toUpperCase()} · ${proof.count} 个原生输入</span></div>
 <div class="inspect">${inspected([["读出可切组合",data.subsets],["面板实际组合",data.coverage],["每步网络调用",data.perFrame]])}</div>
 <p>按 ${data.weights} 张图的 ${data.fit.toLocaleString("en-US")} 帧拟合。重建两个面板所有帧的 J，和封存预测最大差 ${sci(data.maximum)}。原生复核中，${m.toUpperCase()} 的能量差最大 ${sci(proof.peak.predictive_energy)}，合力分量差最大 ${sci(proof.peak.predictive_force)}。</p>
 <p class="help">原版 LAMMPS 有 ${proof.rigid} 组只允许比较刚体力和力矩。另对 J 模板拒绝了 ${audit.orders.toLocaleString('en-US')} 次同元素错位，允许 ${audit.legal.toLocaleString('en-US')} 个合法旋转构型。</p>`);
 const f=split.field;
 put("isoField",`<div class="row"><h3>为什么修好静电仍要单独验总势</h3><span class="unit">${split.count} 个单体 · ${split.exams.near.pairs} 对</span></div>
 <div class="duo"><div>${table(["源表","中层电场","近层库仑力","远层库仑能"],Object.entries({parent:"原始图矩",F:"局部场监督",JF:"场与总矩联合",T:"真实单体反解"}).map(([k,v])=>[v,F(f[k][0]),F(f[k][2]),F(f[k][3])]))}
 <p class="help">场单位为 kcal/(mol·e·Å)，片段力为 kcal/(mol·Å)，能量为 kcal/mol。反解使用已知单体量化标签，仅用于诊断。</p></div>
 <div><p>${split.ill} 张图的分子矩反解条件数超过百万。加入有界约束后，方向扰动对应的最大系数变化从 ${F(split.stability.spread[0],1)} 降到 ${F(split.stability.spread[1],5)}。增加局部势和场监督后，有效约束维数中位数从 ${F(split.effective[0],1)} 增至 ${F(split.effective[1],1)}。</p>
 <p class="help">近层 72A 库仑力误差平方中，模长差占 ${pct(split.direction.size)}，归一距离最近的接触轴投影覆盖 ${pct(split.direction.contact)}。两种划分有重叠。单体场更准仍无法保证近层两体力变准。</p></div></div>`)
}
function roleView(){
 const proof=D.branches.roles, key=$("roleKind").value,amide=key==="amide",v=proof.families[key],swap=$("roleOrder").value==="swap";
 const ids=swap?["H₂","H₁"]:["H₁","H₂"];
 const t=(x,y,label,col=navy,sz=16)=>`<text x="${x}" y="${y}" font-size="${sz}" font-weight="600" fill="${col}" text-anchor="middle">${label}</text>`;
 const bond=(x1,y1,x2,y2)=>`<path d="M${x1},${y1} L${x2},${y2}" stroke="#809593" stroke-width="2.4" stroke-linecap="round" />`;
 const shape=`<svg viewBox="0 0 430 160" role="img" aria-label="示意图，上侧 ${ids[0]} 使用均值加差量，下侧 ${ids[1]} 使用均值减差量">
 <rect x="10" y="6" rx="13" width="410" height="40" fill="#e4f3ef"/><rect x="10" y="114" rx="13" width="410" height="40" fill="#eff1f6"/>
 ${bond(127,35,181,72)+bond(127,125,181,88)+bond(260,88,315,125)}
 ${amide?bond(206,80,233,80)+bond(258,69,312,31)+bond(262,75,316,37):bond(206,76,233,76)+bond(206,84,233,84)+bond(260,72,315,35)}
 ${t(193,86,amide?"N":"C")+t(246,86,"C")+t(110,32,ids[0],green,19)+t(110,140,ids[1],navy,19)+t(55,32,"q̄ + δ",green)+t(55,140,"q̄ − δ")+t(335,32,amide?"O":"R",green,19)+t(335,140,amide?"R":"H",navy,19)}
 </svg>`;
 put("roleExample",`<div class="row"><h3>按取代基分配两个氢</h3><span class="unit">示意图 · δ 可正可负</span></div>
 ${shape}<p class="help">R1 给两侧同一个均值。Q 用对端两个取代基的图表示之差预测 δ。装配时按空间方位分配一次，交换氢编号后，电荷仍跟着原来的位置。两侧增量相抵。</p>`);
 const compare=(label,row,n=5)=>[label,...row.map(z=>F(z,n))];
 put("roleAtom",`<div class="row"><h3>物理电荷的两种误差</h3><span class="unit">MAE · e</span></div>
 <div class="inspect">${inspected([["训练骨架",v.train],["留出骨架",v.groups],["留出氢对",v.sites]])}</div>
 ${table(["比较对象","R1","Q","代入真差"],[compare("氢对差的一半",[...v.gap,0]),compare("两个氢各自",v.atom)],0)}
 <p class="help">按骨架等权。氢对半差的改变量 95% 区间为 [${signed(v.ci.low,5)}, ${signed(v.ci.high,5)}] e。电荷相差超过 0.01 e 的氢对中，${v.right}/${v.strong} 的方向正确。代入 MBIS 真差只用于诊断，两侧均值仍由 R1 给出。</p>`);
 put("roleEffective",`<div class="row"><h3>整分子的有效点电荷</h3><span class="unit">独立训练 E</span></div>
 ${table(["指标","R1","E"],["近壳电势","偶极向量","远壳电势"].map((s,i)=>compare(s,v.point.map(r=>r[i]),4)))}
 <p class="help">以完整 MBIS 分布为参考。两层电势取 1.6 和 2.0 倍范德华半径，单位 kcal/(mol·e)，偶极误差单位 D。上表明显不等价的氢对中，Q 与 E 的方向一致率只有 ${pct(v.same)}。保留原有效电荷表。</p>`);
 put("roleChecks",`<div class="row"><h3>固定构型的验证边界</h3><span class="unit">两类合计</span></div>
 <div class="inspect">${inspected([["留出分子",proof.graphs],["类型与元素组合",proof.sets],["原生单点",proof.cases]])}</div>
 <p>两侧投影不明确的 ${proof.declined} 个留出构型已拒绝。${amide?"酰胺键扭转可能改变侧别，未验证柔性轨迹上的固定身份。":"对端取代基相同的结构没有唯一侧别，保持原来的对称性。"}</p>
 <p class="help">每个组合取一个代表，在官方 LAMMPS 复算原始、启用 Q、交换编号三套双分子输入。逐原子力与直接库仑求和的最大分量差为 ${sci(proof.force)} kcal/(mol·Å)。仅验证物理单极导表。</p>`);
}
if(D.branches){
 fill("roleKind",{alkene:"末端烯烃",amide:"伯酰胺"},"alkene");
 fill("roleOrder",{base:"原始编号",swap:"交换氢编号"},"base");
 change("roleKind roleOrder",roleView);roleView();
 fill("isoSplit",{dev:"开发 · 320 对",confirm:"回顾 · 384 对"},"confirm");
 fill("isoLevel",{near:"近层",middle:"中层",far:"远层",all:"三个距离",heavy:"近层 · 重原子",hydrogen:"近层 · 含氢"},"near");
 fill("isoMetric",{0:"平均能量",1:"平均合力",2:"最差 5% 能量",3:"最差 5% 合力",4:"最大能量",5:"最大合力"},"1");
 fill("isoMode",{j:"J 独立静电",s:"S 静态总势",p:"P 互极化总势"},"p");
 change("isoMetric isoSplit isoLevel isoMode",branchView);branchView()
}else for(const key of ["isolate","planar"]) document.querySelector("[data-section="+key+"]").hidden=true;
