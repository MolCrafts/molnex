"use strict";
(() => {
  const $ = x => document.getElementById(x);
  const source = JSON.parse($("source").textContent);
  const names = {ff:"ByteFF-26",pol:"ByteFF-Pol-25",s25:"25 S",p25:"25 P",
    s26:"26A S",p26:"26A P",s27:"27A S",p27:"27A P"};
  const value = (x, n=3) => Number.isFinite(x) ? x.toFixed(n).replace(/^-/, "−") : "—";
  const signed = (x, n=3) => (x>0 ? "+" : "") + value(x,n);
  const sci = x => x===0 ? "0" : Number(x).toExponential(2).replace("e-","e−");
  const mean = a => a.reduce((s,x)=>s+x,0)/a.length;
  const mae = (a,k) => mean(a.map(r=>Math.abs(r[k]-r.total)));
  const span = a => "["+signed(a[1])+", "+signed(a[2])+"]";
  const text = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
  const sum = (a,b) => a.map((v,i)=>v+b[i]);
  const sub = (a,b) => a.map((v,i)=>v-b[i]);
  const dot = (a,b) => a.reduce((v,x,i)=>v+x*b[i],0);
  const unit = a => { const d = Math.hypot(...a); return a.map(x=>x/d); };
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const stat = (label,number,tone="") => '<div class="stat"><span>'+text(label)+'</span><strong class="'+tone+'">'+number+'</strong></div>';
  let our, ref, selected = 1325, rows=[], marks=[], pitch=0, yaw=0, drag=null;
  const comp = r => Math.abs(r[our]-r.total);
  const drawBars = (v,left="p27",right="s27",prec=3) => {
    const m=Math.max(...Object.values(v).filter(Number.isFinite),0.00001);
    const order=[...new Set([left,right,"p25","p26","s27","p27","ff","pol","s25","s26"])];
    return order.filter(k=>Object.hasOwn(v,k)).map(k=>{
      const ok=Number.isFinite(v[k]);
      const tone=!ok ? "absent" : k===left ? "our" : k===right ? "ref" : "";
      return '<div class="bar '+tone+'" data-key="'+k+'"><span>'+names[k]+'</span><div class="track"><i style="width:'+(ok?100*v[k]/m:0)+'%"></i></div><b>'+(ok?(v[k]>=1000?v[k].toExponential(3):value(v[k],prec)):"未覆盖")+'</b></div>';
    }).join("");
  };
  function reset() {
    $("scope").value="all"; $("label").value=""; $("overlap").value="";
    $("our").value="p27"; $("ref").value="p25"; selected=1325; update();
  }
  function update() {
    our=$("our").value;
    if($("ref").value===our) $("ref").value=our==="p27"?"s27":"p27";
    ref=$("ref").value;
    for(const opt of $("ref").options) opt.disabled=opt.value===our;
    const area=$("scope").value,group=$("label").value,n=$("overlap").value;
    const wanted=source.rows.filter(r=>
      (area==="all" || (r.pol!==null)===(area==="common")) &&
      (!group||group===r.label) && (n===""||Number(n)===r.seen));
    rows=wanted.filter(r=>r[ref]!==null).sort((a,b)=>comp(b)-comp(a)||a.number-b.number);
    const cut=wanted.length-rows.length;
    $("coverage").classList.toggle("alert",cut>0);
    $("coverage").textContent="当前比较 "+rows.length+" 对。"+(cut ? "ByteFF-Pol-25 未覆盖筛选中的 "+cut+" 对，两个模型均已排除这些样本。" :
      "单位为 kcal/mol。正偏差表示能量高于参考。");
    $("nohits").hidden=!!rows.length;
    $("analysis").hidden=!rows.length;
    $("tip").hidden=true;
    if(!rows.length)return;
    const x=mae(rows,our),y=mae(rows,ref),bad=rows.filter(r=>r[our]>=0).length;
    const wins=rows.filter(r=>comp(r)<Math.abs(r[ref]-r.total)).length;
    $("numbers").innerHTML=stat(names[our]+" · MAE",value(x),"sea")+
      stat(names[ref]+" · MAE",value(y))+
      stat("MAE 差", signed(x-y),x<y?"sea":"hot")+
      stat(names[our]+" 误差更小",wins+'<small> / '+rows.length+'</small>')+
      stat(names[our]+" 符号有误",bad+'<small> / '+rows.length+'</small>',bad?"hot":"");
    const scores={};
    for (let k of new Set([our,ref,"p25","p26","s27","p27","ff","pol"])) {
      scores[k]=rows.every(r=>r[k]!==null)?mae(rows,k):null;
    }
    $("bars").innerHTML=drawBars(scores,our,ref);
    const subset=rows.length===514?"all":rows.length===296&&rows.every(r=>r.pol!==null)?"common":"";
    const ci=source.contrasts[subset]?.[our+"-"+ref];
    if(ci) {
      $("confidence").innerHTML="<b>MAE 差的 95% 区间</b>按供体和受体重采样 "+span(ci.fragments)+"，按分子对重采样 "+span(ci.pairs)+"。"+(ci.fragments[2]<0?"两种分组的区间均低于零。":ci.fragments[1]>0?"两种分组均显示误差更高。":"按供受体分组后区间跨零。");
    } else {
      const bias=mean(rows.map(r=>r[our]-r.total));
      $("confidence").innerHTML="<b>当前筛选仅用于诊断</b>平均偏差 "+signed(bias)+"，最大绝对误差 "+value(comp(rows[0]))+"。没有为这组条件预先计算配对区间。";
    }
    $("legend").textContent=names[our]+"  /  "+rows.length+" 对";
    $("choose").replaceChildren(...rows.map(r=>new Option("#"+r.number+" · "+r.label+" · "+signed(r[our]-r.total),String(r.number))));
    if(!rows.some(r=>r.number===selected))selected=rows[0].number;
    show(selected);
  }
  function canvas(id) {
    const c=$(id),box=c.getBoundingClientRect();
    const w=box.width,h=box.height,dpr=Math.min(3,window.devicePixelRatio||1);
    if(!w || !h)return null;
    const q=c.getContext("2d");
    c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
    q.scale(dpr,dpr);
    return {q,w,h};
  }
  function scatter() {
    const setup=canvas("scatter");
    if(!setup||!rows.length)return;
    const {q,w,h}=setup;
    const left=36,right=w-15,top=11,bottom=h-45;
    const log=x=>Math.sign(x)*Math.log1p(Math.abs(x));
    const lo=Math.min(-1, ...rows.map(r=>r[our]-r.total));
    const hi=Math.max(5, ...rows.map(r=>r[our]-r.total));
    const yl=log(lo)-.1,yh=log(hi)+.12;
    const x=v=>left+(right-left)*(v-2.16)/(3.98-2.16);
    const y=v=>bottom-(bottom-top)*(log(v)-yl)/(yh-yl);
    q.font="11px system-ui, sans-serif";q.lineWidth=1;
    q.fillStyle="#526b74";q.textAlign="right";q.textBaseline="middle";
    for(const v of [-10,-5,-2,-1,0,1,3,6,10,20,40,80,100]){
      if(y(v)<top-1||y(v)>bottom)continue;
      q.strokeStyle=v===0?"#79969a":"#e1e9e7";
      q.beginPath();q.moveTo(left,y(v));q.lineTo(right,y(v));q.stroke();
      q.fillText(value(v,0),left-6,y(v));
    }
    q.textAlign="center";
    for(let i=0;i<=8;i+=w<395?2:1) {
      const d=2.2+i*.2;
      q.fillText(d.toFixed(1),x(d),bottom+13);
    }
    q.font="12px system-ui, sans-serif";
    q.fillText("最近原子间距  /  Å",(left+right)/2,h-8);
    marks=rows.map(r=>({r,x:x(r.nearest),y:y(r[our]-r.total)}));
    for(const p of marks){
      q.beginPath();q.arc(p.x,p.y,rows.length>250?3.25:4.05,0,2*Math.PI);
      q.fillStyle=p.r[our]>=0?"#cd5b24bc":"#0075689d";q.fill();
    }
    const cur=marks.find(p=>p.r.number===selected);
    if(cur){
      q.beginPath();q.arc(cur.x,cur.y,6.65,0,2*Math.PI);q.lineWidth=2.4;
      q.strokeStyle="#102e3b";q.stroke();
      q.beginPath();q.arc(cur.x,cur.y,4.85,0,2*Math.PI);q.strokeStyle="#fff";q.lineWidth=1.4;q.stroke();
      q.font="bold 11px system-ui, sans-serif";q.fillStyle="#122d39";
      q.textAlign=cur.x>w*.66?"right":"left";
      const tx=cur.x+(cur.x>w*.66?-10:10);
      q.strokeStyle="#fff";q.lineWidth=3;
      q.strokeText("#"+selected,tx,cur.y);q.fillText("#"+selected,tx,cur.y);
    }
  }
  function inspect(e) {
    const box=$("scatter").getBoundingClientRect();
    const px=e.clientX-box.left,py=e.clientY-box.top;
    let best=14,point;
    for(const p of marks){
      const d=Math.hypot(px-p.x,py-p.y);
      if(d<best){point=p;best=d;}
    }
    const tip=$("tip");tip.hidden=!point;
    if(!point)return;
    const r=point.r;
    tip.innerHTML="#"+r.number+"　"+r.label+" · "+value(r.nearest)+" Å<br>参考 "+value(r.total)+"　偏差 "+signed(r[our]-r.total);
    tip.style.left=Math.max(0,Math.min(box.width-tip.offsetWidth,point.x+10))+"px";
    tip.style.top=Math.max(1,point.y-tip.offsetHeight-11)+"px";
    return r;
  }
  function show(id) {
    selected=id;
    const r=rows.find(r=>r.number===id);
    $("choose").value=String(id);
    $("casetag").textContent="SHEF #"+r.number+"　 /　"+r.label+" 组　 /　拟合中见过 "+r.seen+" 个单体";
    $("casename").textContent=id===1325?"N-溴代丁二酰亚胺与三甲基膦":r.donor+"　·　"+r.acceptor;
    const [i,j]=r.closest;
    $("contact").innerHTML="<b>"+r.z[i]+"···"+r.z[j]+"　"+value(r.nearest,4)+" Å</b>　"+r.n+" + "+(r.z.length-r.n)+" 个原子";
    $("readings").innerHTML=stat("CC 参考",value(r.total))+stat(names[our],value(r[our]),"sea")+stat(names[ref],value(r[ref]));
    const pieces=[["永久静电",r.cp,"静电",r.coulomb],["互诱导",our==="p27"?r.induced:0,"诱导",r.reference_induction],
      ["排斥",r["rep_"+our],"交换",r.reference_exchange],["色散",r["disp_"+our],"色散",r.reference_dispersion],["总和",r[our],"总和",r.sapt]];
    $("decomp").innerHTML="<table><thead><tr><th>"+names[our]+"</th><th>kcal/mol</th><th>SAPT2</th><th>kcal/mol</th></tr></thead><tbody>"+
      pieces.map(v=>"<tr><td>"+v[0]+"</td><td>"+value(v[1])+"</td><td>"+v[2]+"</td><td>"+value(v[3])+"</td></tr>").join("")+"</tbody></table>";
    const nat=source.native?.cases[id]?.[our];
    $("nativeCase").innerHTML=nat ? "LAMMPS 气相单点 <b>"+value(nat.gas.engine,6)+"</b>，与未截尾模型差 "+sci(Math.abs(nat.gas.delta))+"。"+(nat.default?"默认范围 "+value(nat.default.engine,6)+"。":"超出默认 12 Å 范围。") : "";
    pitch=0;yaw=0;
    scatter();pose();
  }
  function offset(step) {
    if(!rows.length)return;
    const index=rows.findIndex(r=>r.number===selected);
    show(rows[(index+rows.length+step)%rows.length].number);
  }
  const pigment={H:"#f9fbfd",C:"#536774",N:"#497fbf",O:"#dc6558",F:"#60ae93",P:"#d78727",S:"#efbf36",Cl:"#3e9666",Br:"#a74527",I:"#765696"};
  const radius={H:.19,C:.31,N:.325,O:.32,F:.32,P:.385,S:.38,Cl:.39,Br:.425,I:.465};
  // Start with the contact nearly horizontal, maximizing the projected
  // separations so that a flat ring does not appear edge-on.
  function initialBasis(data) {
    let best=Infinity,chosen;
    for(let step=0;step<32;step++){
      const a=step*Math.PI/32;
      for(const b of [0,-.19,.19,-.35,.35]) {
        const coords=data.map(p=>[p[0]*Math.cos(b)+p[2]*Math.sin(b),
          p[1]*Math.cos(a)-(p[2]*Math.cos(b)-p[0]*Math.sin(b))*Math.sin(a)]);
        let cost=.05*b*b;
        for(let i=0;i<coords.length;i++){
          for(let j=0;j<i;j++){
            const dx=coords[i][0]-coords[j][0],dy=coords[i][1]-coords[j][1];
            const ratio=(dx*dx+dy*dy)/(data[i][3]+data[j][3])**2;
            cost+=Math.max(0,1.55-ratio)**2+.01/(.12+ratio)**2;
          }
        }
        if(cost<best){chosen=[a,b];best=cost;}
      }
    }
    return chosen;
  }
  const basis=new Map();
  function pose() {
    const setup=canvas("molecule");
    if(!setup||!rows.length)return;
    const {q,w,h}=setup,r=rows.find(o=>o.number===selected);
    const [i,j]=r.closest,a=r.xyz[i],b=r.xyz[j];
    const axis=unit(sub(b,a));
    const e2=unit(cross(Math.abs(axis[2])<.95?[0,0,1]:[0,1,0],axis));
    const e3=cross(axis,e2);
    const mid=r.xyz.reduce(sum,[0,0,0]).map(v=>v/r.xyz.length);
    const coords=r.xyz.map((v,k)=>{
      const d=sub(v,mid);
      return [dot(axis,d),dot(e2,d),dot(e3,d),radius[r.z[k]]];
    });
    if(!basis.has(selected))basis.set(selected,initialBasis(coords));
    const angles=basis.get(selected),p0=angles[0]+pitch,y0=angles[1]+yaw;
    const data=coords.map(([x,y,z,rr],k)=>{
      const u=x*Math.cos(y0)+z*Math.sin(y0),v2=z*Math.cos(y0)-x*Math.sin(y0);
      return {k,x:u,y:y*Math.cos(p0)-v2*Math.sin(p0),z:v2*Math.cos(p0)+y*Math.sin(p0),rr};
    });
    const range=k=>[Math.min(...data.map(v=>v[k]-v.rr)),Math.max(...data.map(v=>v[k]+v.rr))];
    const [xmin,xmax]=range("x"),[ymin,ymax]=range("y");
    const scale=Math.min((w-32)/(xmax-xmin),(h-53)/(ymax-ymin),62);
    for(const p of data){p.x=w/2+scale*(p.x-.5*(xmin+xmax));p.y=h/2+7-scale*(p.y-.5*(ymin+ymax));p.rr*=scale;}
    const items=[...data];
    for(const [u,v] of r.bonds){
      const a=data[u],b=data[v];items.push({bond:[a,b],z:(a.z+b.z)/2-.005});
    }
    q.save();q.setLineDash([4,4]);q.strokeStyle="#bd6123";q.lineWidth=2.3;
    q.beginPath();q.moveTo(data[i].x,data[i].y);q.lineTo(data[j].x,data[j].y);q.stroke();q.restore();
    q.lineCap="round";
    for(const p of items.sort((a,b)=>a.z-b.z)){
      if(p.bond){
        const [a,b]=p.bond;
        q.strokeStyle="#91a5ab";q.lineWidth=Math.max(2.5,.116*scale);
        const d=Math.hypot(b.x-a.x,b.y-a.y);
        if(d>a.rr+b.rr){
          const ux=(b.x-a.x)/d,uy=(b.y-a.y)/d;
          q.beginPath();q.moveTo(a.x+ux*a.rr,a.y+uy*a.rr);
          q.lineTo(b.x-ux*b.rr,b.y-uy*b.rr);q.stroke();
        }
        continue;
      }
      const {x,y,rr,k}=p,s=r.z[k];
      const g=q.createRadialGradient(x-rr*.3,y-rr*.38,.1,x,y,rr);
      g.addColorStop(0,"#ffffff");g.addColorStop(.36,pigment[s]);g.addColorStop(.97,pigment[s]);g.addColorStop(1,"#425962");
      q.beginPath();q.arc(x,y,rr,0,2*Math.PI);q.fillStyle=g;q.fill();q.lineWidth=.7;
      q.strokeStyle=s==="H"?"#9cafb6":"#00000033";q.stroke();
      if((s!=="H"&&s!=="C"&&rr>8)||k===i||k===j){
        q.font="bold "+Math.min(14,Math.max(10,rr*.88))+"px system-ui,sans-serif";
        q.fillStyle=["H","S"].includes(s)?"#163745":"#fff";q.textAlign="center";q.textBaseline="middle";
        q.fillText(s,x,y+.6);
      }
    }
  }

  function curve() {
    const bands=source.lr[$("band").value];
    $("curvepanel").innerHTML=["energy","slope"].map(k=>{
      const data=bands[k],delta=data.change,energy=k==="energy";
      return "<section><h3>"+(energy?"相对能量 MAE":"相邻能量斜率 MAE")+"</h3><p class='minor'>"+data.n+" 对 · "+data.samples.toLocaleString("en-US")+(energy?" 帧 · kcal/mol":" 个区间 · kcal/(mol·Å)")+"</p>"+
        drawBars(data.values,"p27","s27",4)+
        '<div class="interval">27A P 减 S 为 '+signed(delta[0],4)+(delta.length===3?"。按单体重采样的 95% 区间为 "+span(delta):"。本分层只作描述性比较")+"。</div></section>";
    }).join("");
  }
  function nativeView(){
    if(!source.native){
      document.querySelector("[data-view=engines]").hidden=true;
      return;
    }
    const info=source.native;
    const part=(k,label) => {
      const a=info.summary[k];
      return '<section><h3>'+label+'</h3><p class="minor">'+a.n+' 个输入 · 静态与互诱导均包含</p><table><thead><tr><th>最大绝对差</th><th>能量</th><th>力</th></tr></thead><tbody>'+
        '<tr><td>引擎与同一势</td><td>'+sci(a.energy)+'</td><td>'+sci(a.force)+'</td></tr>'+
        '<tr><td>与未截尾值</td><td>'+sci(a.delta)+'</td><td>'+sci(a.net)+'</td></tr></tbody></table></section>';
    };
    $("engine").innerHTML='<section class="card"><div class="casesplit">'+part("default","常规单点 · 488 对")+part("gas","扩展气相单点 · 514 对")+'</div><p class="minor">能量单位 kcal/mol，力单位 kcal/(mol·Å)。上排核对同一截断下的总能与逐原子力分量。下排核对扣除单体后的相互作用能与右侧分子合力的矢量差。各列独立取最大值。常规表的短程项在 9 至 12 Å 平滑归零。扩展气相表要求全体系直径小于 14 Å，平滑起点在 14 Å。</p></section>'+
      '<div class="split"><section class="card"><h3>初次失败与修复</h3><p>158 号的二氯乙炔近似线性，原来的零步输入触发了刚体主惯量检查。改为由 LAMMPS 初始化普通 NVE、执行零步并移除该设置。对实际积分仍检查转动惯量。</p><p>298 号有一张气相势表在拐点附近找不到合格的等距网格。增加可搜索的网格数量后，保留了解析能量、力和全部一致性检查。</p></section>'+
      '<section class="card"><h3>回到实际分子对</h3><p>在同一构型上核对能量符号、分项与原生计算。以下跳转将重置筛选。</p><div class="caseactions" style="flex-wrap:wrap">'+
      [1325,158,297,298].map(id=>'<button data-sample="'+id+'">#'+id+'</button>').join("")+'</div></section></div>';
    for(const el of document.querySelectorAll("[data-sample]"))el.onclick=()=>{
      activate("mainview");reset();show(Number(el.dataset.sample));$("case").scrollIntoView({block:"start"});
    };
  }
  function activate(id) {
    for(const node of document.querySelectorAll(".view"))node.hidden=node.id!==id;
    for(const button of document.querySelectorAll("[data-view]"))button.setAttribute("aria-pressed",String(button.dataset.view===id));
    if(id==="mainview"){scatter();pose();}
    if(id==="curves")curve();
  }
  function csv(){
    const fields=["number","label","donor","acceptor","nearest","farthest","seen","total",our,ref,"error_"+our,"error_"+ref];
    const encode=v=>{
      const s=typeof v==="string"&&/^[=+@-]/.test(v)?"'"+v:String(v);
      return '"'+s.replaceAll('"','""')+'"';
    };
    const lines=rows.map(r=>[...fields.slice(0,-2).map(k=>r[k]),r[our]-r.total,r[ref]-r.total].map(encode).join(","));
    const bytes="\ufeff"+[fields.join(","),...lines].join("\r\n")+"\r\n";
    const link=document.createElement("a");link.download="SHEF-"+our+"-"+ref+"-"+rows.length+".csv";
    const blob=URL.createObjectURL(new Blob([bytes],{type:"text/csv;charset=utf-8"}));
    link.href=blob;link.click();setTimeout(()=>URL.revokeObjectURL(blob),1500);
  }
  for(const key of ["our","ref","scope","label","overlap"])$(key).onchange=update;
  $("reset").onclick=reset;$("restore").onclick=reset;
  $("prev").onclick=()=>offset(-1);$("next").onclick=()=>offset(1);
  $("choose").onchange=e=>show(Number(e.target.value));
  $("band").onchange=curve;$("download").onclick=csv;
  $("scatter").onpointermove=inspect;
  $("scatter").onpointerleave=()=>{$("tip").hidden=true;};
  $("scatter").onclick=e=>{const v=inspect(e);if(v)show(v.number);};
  $("scatter").onkeydown=e=>{
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();offset(["ArrowRight","ArrowDown"].includes(e.key)?1:-1);
  };
  const mol=$("molecule");
  mol.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY};mol.setPointerCapture(e.pointerId);};
  mol.onpointermove=e=>{
    if(!drag)return;
    yaw+=(e.clientX-drag.x)*.012;pitch+=(e.clientY-drag.y)*.012;
    drag={x:e.clientX,y:e.clientY};pose();
  };
  mol.onlostpointercapture=mol.onpointercancel=()=>{drag=null;};
  mol.onkeydown=e=>{
    if(!e.key.startsWith("Arrow"))return;
    e.preventDefault();
    if(e.key==="ArrowLeft"||e.key==="ArrowRight")yaw+=e.key==="ArrowRight"?.12:-.12;
    else pitch+=e.key==="ArrowDown"?.12:-.12;
    pose();
  };
  $("restorePose").onclick=()=>{yaw=0;pitch=0;pose();};
  for(const button of document.querySelectorAll("[data-view]"))button.onclick=()=>activate(button.dataset.view);
  $("hashes").textContent=JSON.stringify({SHA256:source.sources,releases:source.versions,engine:source.native?.digests},null,2);
  window.addEventListener("resize",()=>{scatter();pose();});
  nativeView();update();
})();
