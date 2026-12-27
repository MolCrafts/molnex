"use strict";
const $=id=>document.getElementById(id),{cases,scales}=JSON.parse($("records").textContent);
const symbols={1:"H",6:"C",8:"O"}, colors={1:["#ffffff","#9db3c6"],6:["#89d2ce","#277e82"],8:["#ffb099","#e24b40"]};
const modes={P2:"四极 · 互诱导",S2:"四极 · 静态",P1:"偶极 · 互诱导",S1:"偶极 · 静态",P0:"单极 · 互诱导"};
const ink=["#00735e","#b54318"];
const fmt=(n,d=3)=>(Math.abs(n)<.5*10**-d?0:n).toFixed(d).replace("-","−");
const sci=n=>n.toExponential(3).replace("-","−");
const slot=()=>$("system").value+"-"+$("profile").value;
const active=()=>cases[slot()+"-"+$("step").value];
const frame=()=>Number($("slider").value), path=()=>Number($("path").value);
const current=()=>active().proper[path()].slice(0,4);
const put=(id,text)=>{$(id).textContent=text;};
function add(root,kind,tags,body){
 const obj=document.createElementNS("http://www.w3.org/2000/svg",kind);
 Object.entries(tags).forEach(([attr,value])=>obj.setAttribute(attr,value));
 if(body!==undefined)obj.textContent=body;
 root.appendChild(obj);return obj;
}
function label(root,x,y,v,color="#465e62",size=13){
 return add(root,"text",{x,y,"text-anchor":"middle",fill:color,"font-size":size},v);
}
let diff=false,yaw=.3,pitch=-.45,whole=false,focus=0,drag=null;
const id=(r,k)=>symbols[r.atoms[k][1]]+(k+1);
function measure(){
 const r=active(),data=r.x[frame()][focus],q=r.atoms[focus][2];
 $("probe").innerHTML="<b>"+id(r,focus)+"　"+fmt(q,5)+" e</b>　|F| "+fmt(Math.hypot(...data.slice(3)),4)+
  " kcal/(mol·Å)<br>坐标　"+data.slice(0,3).map(x=>fmt(x,4)).join("　")+" Å";
}
function draw(){
 const scene=$("model"),r=active(),group=current(),chain=r.atoms[group[0]][0];
 const visible=r.atoms.map((a,i)=>i).filter(i=>whole||r.atoms[i][0]===chain);
 const center=[0,1,2].map(i=>visible.reduce((sum,j)=>sum+r.x[0][j][i],0)/visible.length);
 let radius=0;
 for(const shot of r.x)for(const j of visible){
   radius=Math.max(radius,Math.hypot(...center.map((c,i)=>shot[j][i]-c)));
 }
 const factor=(whole?133:124)/radius;
 const pos=r.x[frame()].map(x=>{
  const [a,b,c]=center.map((v,i)=>(x[i]-v)*factor);
  const h=a*Math.cos(yaw)+c*Math.sin(yaw),v=c*Math.cos(yaw)-a*Math.sin(yaw);
  return [240+h,150+b*Math.cos(pitch)-v*Math.sin(pitch),b*Math.sin(pitch)+v*Math.cos(pitch)];
 });
 scene.replaceChildren();const defs=add(scene,"defs",{});
 for(const [z,[a,b]] of Object.entries(colors)){
   const radial=add(defs,"radialGradient",{id:"c"+z,cx:".32",cy:".28",r:".74"});
   add(radial,"stop",{offset:0,"stop-color":a});add(radial,"stop",{offset:1,"stop-color":b});
 }
 const edges=r.bonds.filter(b=>visible.includes(b[0]));
 for(const [i,j] of edges){
   const [x1,y1]=pos[i],[x2,y2]=pos[j];
   const hot=group.includes(i)&&group.includes(j);
   const width=(hot?7:4)*(whole?.63:1);
   add(scene,"line",{x1,y1,x2,y2,stroke:hot?"#ffd678":"#8cb4b9","stroke-width":width,"stroke-linecap":"round"});
 }
 visible.sort((i,j)=>pos[i][2]-pos[j][2]);
 for(const i of visible){
    const [cx,cy]=pos[i],z=r.atoms[i][1],hot=group.includes(i);
    const rad=(z===1?11:18)*(whole?.66:1);
    const g=add(scene,"g",{"data-atom":i,cursor:"pointer"});
    add(g,"circle",{cx,cy,r:rad,fill:"url(#c"+z+")",stroke:hot?"#ffda85":"#183841","stroke-width":hot?2.5:1.1});
    if(i===focus)add(g,"circle",{cx,cy,r:rad+4,fill:"none",stroke:"#a1f3de","stroke-width":1.7});
    if(hot&&!whole){const t=label(g,cx,cy+4,id(r,i),"#102e35",z===1?10:13);t.setAttribute("font-weight",700);}
    add(g,"title",{},id(r,i)+"　"+fmt(r.atoms[i][2],5)+" e");
 }
 put("caption",whole?"全部四个分子":"有机分子 "+chain);
 put("whole",whole?"聚焦路径":"查看全盒");
 measure();
}
function graph(){
 const r=active(),f=frame(),j=path(),q=$("trace"),s=$("profile").value;
 const alt=({P2:"S2",S2:"P2",P1:"S1",S1:"P1",P0:"P1"})[s];
 const other=cases[$("system").value+"-"+alt+"-"+$("step").value];
 const lines=[r,other].map(k=>k.relative.map(v=>v[j]));
 const rendered=diff?[lines[0].map((v,i)=>v-lines[1][i])]:lines;
 put("plotTitle",diff?"同一时刻的角度差（°）":"相对初态的二面角变化（°）");
 put("diff",diff?"显示两条轨迹":"放大两条轨迹的差值");
 $("diff").setAttribute("aria-pressed",String(diff));
 const low=Math.min(...rendered.flat()),high=Math.max(...rendered.flat());
 const span=Math.max(.000001,high-low),lo=low-.12*span,hi=high+.12*span;
 const X=i=>55+i*49.4,Y=v=>184-(v-lo)*164/(hi-lo);
 q.replaceChildren();$("legend").innerHTML=[s,alt].map((k,i)=>'<span><i style="background:'+ink[i]+'"></i>'+k+" "+modes[k]+"</span>").join("");
 if(diff)put("legend",s+" − "+alt+"，纵轴已按两组的角度差重新缩放");
 for(let k=0;k<5;k++){
   let v=low+(high-low)*k/4;
   add(q,"line",{x1:55,y1:Y(v),x2:X(8),y2:Y(v),stroke:"#d9e3e0","stroke-dasharray":"3 5"});
   label(q,26,Y(v)+4,span<.003?v.toExponential(1):fmt(v,span<.15?3:span<1.5?2:1),"#52686b",14);
 }
 add(q,"line",{x1:55,y1:Y(0),x2:X(8),y2:Y(0),stroke:"#9fb3b2"});
 add(q,"line",{x1:X(f),y1:12,x2:X(f),y2:186,stroke:"#859da0","stroke-dasharray":"4 3"});
 for(let i=0;i<=8;i+=2)label(q,X(i),204,fmt(i*1.6,1),"#52686b",14);
 label(q,250,230,"时间 / fs");
 for(const i of (diff?[0]:[1,0])){
   const points=rendered[i].map((v,j)=>[X(j),Y(v)].join(",")).join(" ");
   add(q,"polyline",{points,fill:"none",stroke:ink[i],"stroke-width":i?2.3:3,"stroke-linejoin":"round","stroke-dasharray":i?"5 4":"none"});
   rendered[i].forEach((v,k)=>{
      const b=add(q,"circle",{cx:X(k),cy:Y(v),r:k===f?5.8:3.2,stroke:ink[i],"stroke-width":1.9,fill:k===f?ink[i]:"#fff"});
      add(b,"title",{},(diff?s+" − "+alt:[s,alt][i])+"　"+fmt(k*1.6,1)+" fs　"+fmt(v,5)+"°");
   });
 }
 put("now",fmt(r.phi[f][j],2)+"°");put("delta",fmt(lines[0][f],3)+"°");
 put("peak",fmt(Math.max(...lines[0].map(Math.abs)),3)+"°");
 const d=lines[0].map((p,i)=>Math.abs(p-lines[1][i]));
 put("angleInfo","本帧与 "+alt+" 相差 "+fmt(d[f],5)+"°。同一位置的九个存帧中，最大差为 "+fmt(Math.max(...d),5)+"°。");
}
function fill(id,rows){
 const table=$(id);table.replaceChildren();
 for(const [title,v,h,mark] of rows){
  const tr=document.createElement("tr");if(mark)tr.className="total";
  const th=document.createElement("th");th.scope="row";th.textContent=title;tr.append(th);
  for(const value of [v,h]){const td=document.createElement("td");td.textContent=fmt(value,6);tr.append(td);}
  table.append(tr);
 }
}
function update(){
 const r=active(),i=frame(),t=r.thermo[i];
 put("time",fmt(t[0]*r.dt,1)+" fs"); put("counter","第 "+t[0]+" 步　·　帧 "+(i+1)+" / 9");
 $("slider").setAttribute("aria-valuetext",$("time").textContent);
 $("prev").disabled=i===0;$("next").disabled=i===8;
 draw();graph();
 const a=cases[slot()+"-256"].errors.drift,b=cases[slot()+"-512"]?.errors.drift;
 put("coarse",sci(a));put("fine",b?sci(b):"未测试");
 put("ratio",b?"同一时长内，步长减半后最大漂移降到原来的 "+fmt(100*b/a,2)+"%。":"此设置仅测试 0.05 fs，P2 和 S2 有半步长对照。");
 const terms=[["永久静电",7],["互诱导",8],["径向表",3],["谐振键",9],["谐振角",10],["二面角",11],["势能",1],["动能",5],["总能",6]];
 fill("terms",terms.map(([n,k])=>[n,t[k],t[k]-r.thermo[0][k],k===1||k===6]));
 const control=scales[$("system").value];
 fill("contrast",["永久静电","径向表","势能"].map((k,i)=>[k,control.native[i],control.projected[i],i===2]));
 put("effect","开关引起的最大原子力分量变化为 "+fmt(control.force_change,4)+" kcal/(mol·Å)，与独立求导相比最大差为 "+sci(control.site)+"。");
 put("size","保留 "+r.retained.toLocaleString("en-US")+" 个 R1 参数，占完整模型的 "+fmt(r.retained*100/r.total,2)+"%。每个模板计算一次，短程读出另计。原生轨迹九帧对独立参考的最大力分量差为 "+sci(r.errors.site)+" kcal/(mol·Å)。");
}
function options(reset){
 const sys=$("system").value,mode=$("profile").value;
 $("profile").replaceChildren();
 for(const [s,info] of Object.entries(modes))if(cases[sys+"-"+s+"-256"])$("profile").add(new Option(s+" "+info,s));
 $("profile").value=cases[sys+"-"+mode+"-256"]?mode:"P2";
 $("step").disabled=!cases[slot()+"-512"];if($("step").disabled)$("step").value="256";
 if(reset){
  const r=active();$("path").replaceChildren();
  r.proper.forEach((row,i)=>$("path").add(new Option("分子 "+r.atoms[row[0]][0]+"　"+row.slice(0,4).map(x=>id(r,x)).join(" – "),i)));
  const movement=r.proper.map((_,i)=>Math.max(...r.relative.map(v=>Math.abs(v[i]))));
  $("path").value=movement.indexOf(Math.max(...movement));
  focus=current()[1];whole=false;
 }
 update();
}
$("model").onpointerdown=e=>{
 drag={x:e.clientX,y:e.clientY,a:yaw,b:pitch,atom:e.target.closest("[data-atom]")?.dataset.atom};
 $("model").setPointerCapture(e.pointerId);
};
$("model").onpointermove=e=>{
 if(!drag)return;
 yaw=drag.a+(e.clientX-drag.x)*.012;pitch=drag.b+(e.clientY-drag.y)*.012;draw();
};
$("model").onpointerup=e=>{
 if(drag&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5&&drag.atom!==undefined){focus=+drag.atom;draw();}
 drag=null;
};
$("model").onpointercancel=()=>{drag=null;};
$("reset").onclick=()=>{yaw=.3;pitch=-.45;draw();};
$("whole").onclick=()=>{whole=!whole;if(!whole)focus=current()[1];draw();};
$("system").onchange=()=>options(true);
$("profile").onchange=()=>options(false);
$("diff").onclick=()=>{diff=!diff;graph();};
$("step").onchange=update;
$("path").onchange=()=>{focus=current()[1];update();};
$("slider").oninput=update;
const move=i=>{$("slider").value=String(Math.min(8,Math.max(0,i)));update();};
$("prev").onclick=()=>move(frame()-1);$("next").onclick=()=>move(frame()+1);
$("trace").onclick=e=>{
 const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform($("trace").getScreenCTM().inverse());
 move(Math.round((pt.x-55)/49.4));
};
options(true);
