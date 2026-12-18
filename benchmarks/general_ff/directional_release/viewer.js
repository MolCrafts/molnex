"use strict";
(()=>{
 const $=id=>document.getElementById(id);
 const rows=JSON.parse($("dataset").textContent);
 const channels={quantum:["量化参考","#19333a"],p2:["27A P2","#697eaa"],element_4:["55A","#008472"],ff26:["ByteFF-26","#b25427"]};
 function fill(id,list,select){
   const box=$(id);
   box.replaceChildren(...list.map(([value,name])=>new Option(name,value)));
   if(list.some(([value])=>value===select))box.value=select;
 }
 const signError=(r,k)=>Math.sign(r.quantum)!==Math.sign(r[k]);
 fill("pair",[...new Set(rows.map(r=>r.key))].map(k=>[k,k]),"Br4-p1");
 function update(){
   const mode=$("mode").value,angle=mode==="angle",fixed=$("fixed");
   fixed.style.display=(angle||mode==="distance")?"flex":"none";
   $("kind").textContent=angle?"固定 X–P 距离":"固定 C–X–P 角";
   const vals=angle?[2.7,3.1,3.6,4.4]:[100,115,130,145,160,170,180];
   fill("at",vals.map(x=>[String(x),angle?x.toFixed(1)+" Å":x+"°"]),angle?"3.1":"145");
   show();
 }
 function chosen(){
   const mode=$("mode").value,fix=+$("at").value;
   const data=rows.filter(r=>r.key===$("pair").value&&(
      mode==="angle"?r.grid==="new"&&r.distance===fix:
      mode==="distance"?r.grid!=="stencil"&&r.angle===fix:
      r.grid==="stencil"&&(mode==="angular"?r.distance===3.3:r.angle===150)));
   const coord=["angle","angular"].includes(mode)?"angle":"distance";
   data.sort((a,b)=>a[coord]-b[coord]);
   const series=$("compare").value==="full"?Object.keys(channels):
     $("compare").value==="local"?["quantum","p2","element_4"]:["quantum","element_4"];
   return [data,coord,series];
 }
 function svg(tag,props,str){
    const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v] of Object.entries(props))n.setAttribute(k,v);
    if(str!==undefined)n.textContent=str;
    return n;
 }
 function plot(){
   const [data,col,keys]=chosen(),el=$("plot");
   const w=Math.max(el.clientWidth,225),h=w<460?265:328;
   el.style.height=h+"px";
   el.setAttribute("viewBox",[0,0,w,h].join(" "));
   el.replaceChildren();
   const xs=data.map(d=>d[col]),dx=xs.at(-1)-xs[0];
   const value=(d,k)=>d[k]-($("scale").value==="error"?d.quantum:0);
   const ys=data.flatMap(d=>keys.map(k=>value(d,k)));
   let min=Math.min(...ys),max=Math.max(...ys);
   const span=Math.max(.01,max-min);
   min-=span*.13;
   max+=span*.13;
   const start=w<400?55:72,right=w-19,bottom=h-53;
   const x=v=>start+(v-xs[0])/dx*(right-start);
   const y=v=>bottom-(bottom-20)*(v-min)/(max-min);
   function text(xx,yy,v,a="middle"){
     el.append(svg("text",{x:xx,y:yy,fill:"#556b70","text-anchor":a,"font-size":w<430?10:12},v));
   }
   for(let i=0;i<=4;i++){
     const v=min+(max-min)*i/4;
     el.append(svg("line",{x1:start,x2:right,y1:y(v),y2:y(v),stroke:"#dfebe5"}));
     text(start-6,y(v)+4,v.toFixed(span<1?3:span<10?2:1),"end");
   }
   if(min<0&&max>0)el.append(svg("line",{x1:start,x2:right,y1:y(0),y2:y(0),stroke:"#8d9b97","stroke-dasharray":"4 3"}));
   for(const v of xs)text(x(v),bottom+18,String(v));
   text((start+right)/2,h-9,col==="angle"?"C–X–P 夹角 / °":"X–P 距离 / Å");
   for(const k of keys){
     const [name,color]=channels[k];
     const pts=data.map(d=>[x(d[col]),y(value(d,k))]);
     el.append(svg("polyline",{points:pts.map(p=>p.join(",")).join(" "),fill:"none",stroke:color,"stroke-width":k==="element_4"?3:1.9,"stroke-linejoin":"round","stroke-dasharray":k==="p2"?"5 3":"none"}));
     pts.forEach(([cx,cy],i)=>{
        const mark=svg("circle",{cx,cy,r:3.6,stroke:color,"stroke-width":1.6,fill:k==="quantum"?"white":color});
        mark.append(svg("title",{},name+"　"+value(data[i],k).toFixed(5)));
        el.append(mark);
     });
   }
 }
 function show(){
   const [points,col,keys]=chosen();
   $("legend").replaceChildren(...keys.map(k=>{
      const s=document.createElement("span");s.textContent=channels[k][0];s.style.color=channels[k][1];return s;
   }));
   const table=$("raw"); table.replaceChildren();
   const line=table.insertRow();
   for(const v of [col==="angle"?"角度 °":"距离 Å",...keys.map(k=>channels[k][0])]){
      const th=document.createElement("th");th.scope="col";th.textContent=v;line.append(th);
   }
   for(const d of points){
     const r=table.insertRow();r.insertCell().textContent=String(d[col]);
     for(const k of keys){
       const td=r.insertCell();td.textContent=d[k].toFixed(4);
       if(signError(d,k))td.className="bad";
     }
   }
   const mae=k=>(points.reduce((s,d)=>s+Math.abs(d[k]-d.quantum),0)/points.length).toFixed(4);
   $("notice").textContent="当前曲线 · "+points.length+" 帧　能量 MAE　27A P2　"+mae("p2")+"　→　55A　"+mae("element_4")+" kcal/mol　·　修正后异号 "+points.filter(d=>signError(d,"element_4")).length+" 帧";
   plot();
 }
 $("weak").onclick=()=>{
   const r=rows.find(v=>v.grid==="new"&&v.distance===4.4&&signError(v,"element_4"));
   $("pair").value=r.key;$("mode").value="angle";update();$("at").value="4.4";$("scale").value="energy";$("compare").value="focused";show();
 };
 $("mode").onchange=update;
 for(const id of ["pair","scale","compare","at"])$(id).onchange=show;
 window.addEventListener("resize",plot);
 update();
})();
