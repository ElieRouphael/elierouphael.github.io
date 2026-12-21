// Figures are written in the light colours of the tutorials, and saved figures stay
// light. On the page, figureTheme() swaps in the dark colours when that mode is on.
const figureScale=['#f4f8fd','#d6e6f8','#aecdf2','#82b2ea','#5594e0','#2a78d6','#1f5cab','#17427d','#0f2a50'];
const blendScale=(stops,t)=>{
 const u=Math.min(1,t)*(stops.length-1),k=Math.min(stops.length-2,Math.floor(u));
 return '#'+[1,3,5].map(i=>{
  const channel=j=>parseInt(stops[j].slice(i,i+2),16);
  return Math.round(channel(k)*(1-u+k)+channel(k+1)*(u-k)).toString(16).padStart(2,'0');
 }).join('');
};
const figureTheme=(()=>{
 const scale=['#1a2028','#1c2f45','#1f4066','#255588','#3370b5','#4a92ea','#7db0f1','#aecdf6','#dfebfc'];
 const dark={'#fbfbf8':'#161b20','#eef0ea':'#1d242a','#dcdfd8':'#28313a','#e6e8e2':'#222a31','#16202a':'#e8ecef','#47525e':'#b4bdc6','#6b7581':'#8d98a3',
  '#eb6834':'#ee7a48','#4a3aa7':'#ccaef7','#2e9a5f':'#5cc38f','#2159a8':'#6aa7f0','#b3541e':'#e79a62','#8a949e':'#8d98a3','#a9b0b6':'#5a6570','#98a1aa':'#6a757f','#c3c9ce':'#46515b',
  '#dce9f8':'#1b2d42','#b5d1f3':'#2c4f7a','#e5e2f3':'#332e45','#c5bfe4':'#544b73'};
 for(let i=0;i<=64;i++)dark[blendScale(figureScale,i/64)]=blendScale(scale,i/64);
 return s=>document.documentElement.classList.contains('dark')?s.replace(/#[0-9a-f]{6}/g,c=>dark[c]||c):s;
})();
// Figures are drawn in CSS-pixel coordinates, then scaled by the SVG viewBox.
// Include the presentation attributes so a saved figure works without the site.
const plots=(()=>{
 const ink='#16202a',grey='#6b7581',grid='#e6e8e2',first='#2a78d6',second='#4a3aa7',warm='#eb6834',paper='#fbfbf8';
 const round=x=>Math.round(x*100)/100;
 const label=(x,y,s,anchor='middle',color=grey,size=12,bold=400,attr='')=>
  `<text x="${round(x)}" y="${round(y)}" font-size="${size}" font-weight="${bold}" fill="${color}" text-anchor="${anchor}" ${attr}>${s}</text>`;
 const line=(x,y,u,v,c=grid,l=1,dash='')=>
  `<line x1="${round(x)}" y1="${round(y)}" x2="${round(u)}" y2="${round(v)}" stroke="${c}" stroke-width="${l}" stroke-dasharray="${dash||'none'}"/>`;
 const circle=(x,y,c,r=5,stroke=paper)=>`<circle cx="${round(x)}" cy="${round(y)}" r="${r}" fill="${c}" stroke="${stroke}" stroke-width="2"/>`;
 const rect=(x,y,w,h,c,attr='')=>`<rect x="${round(x)}" y="${round(y)}" width="${round(w)}" height="${round(h)}" fill="${c}" ${attr}/>`;
 const path=points=>'M'+points.map(([x,y])=>round(x)+','+round(y)).join(' ');
 const svg=(w,h,description,content)=>`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" font-family="Segoe UI, Arial, sans-serif" role="img" aria-label="${description}"><title>${description}</title>${rect(0,0,w,h,paper)}${content}</svg>`;
 const linspace=(lo,hi,n=120)=>Array.from({length:n+1},(_,i)=>lo+i*(hi-lo)/n);
 const colors=figureScale,color=t=>blendScale(figureScale,t);
 const co=Math.cos(Math.PI/18),si=Math.sin(Math.PI/18);
 const sensors=Array.from({length:8},(_,i)=>[i<4?1:1.6,.2+.2*(i%4)+(i<4?0:.05)]);
 function profile(xi,eta,q,K,U){
  const v=.0009+2*K*xi/U;
  return xi<=0?0:q*Math.exp(-eta*eta/(2*v))/(U*Math.sqrt(2*Math.PI*v));
 }
 function readings(x,y,q,K=.02,U=1){
  return sensors.map(([a,b])=>profile((a-x)*co+(b-y)*si,(b-y)*co-(a-x)*si,q,K,U));
 }
 function map(w,[x,y,q,K=.02,U=1]){
  const compact=w<460, left=compact?41:55,top=13,W=w-left-15,H=W/2,h=Math.ceil(H)+top+(compact?81:86);
  const X=a=>left+W*a/2,Y=b=>top+H*(1-b);
  const vals=readings(x,y,q,K,U);
  let field='',axes='',marks='';
  // Invert the Gaussian at each level to trace the two exact contour branches.
  // C = q/(U sqrt(2πv)) exp(-η²/2v) gives η² = v log(v_peak/v).
  const levels=64,steps=w>800?100:64;
  const samples=linspace(0,1,steps).map(s=>.5-.5*Math.cos(Math.PI*s));
  for(let i=1;i<=levels;i++){
   const level=6*(i/levels)**2,vMax=(q/(U*Math.sqrt(2*Math.PI)*level))**2;
   if(vMax<=.0009)break;
   const end=Math.min(2.3,(vMax-.0009)*U/(2*K));
   const a=[],b=[];
   for(const t of samples){
    const xi=t*end,v=.0009+2*K*xi/U,eta=Math.sqrt(Math.max(0,v*Math.log(vMax/v)));
    a.push([X(x+xi*co-eta*si),Y(y+xi*si+eta*co)]);
    b.push([X(x+xi*co+eta*si),Y(y+xi*si-eta*co)]);
   }
   field+='<path d="'+path(a.concat(b.reverse()))+'Z" fill="'+color(i/levels)+'"/>';
  }
  for(const a of linspace(0,2,20))axes+=line(X(a),Y(0),X(a),Y(1),'#16202a',.55);
  for(const b of linspace(0,1,10))axes+=line(X(0),Y(b),X(2),Y(b),'#16202a',.55);
  for(const a of linspace(0,2,4))marks+=label(X(a),Y(0)+18,a.toFixed(1),'middle',grey,compact?10:12);
  for(const b of linspace(0,1,compact?2:4))marks+=label(left-7,Y(b)+4,b.toFixed(2).replace(/0$/,''),'end',grey,compact?10:12);
  const wx=X(.13),wy=Y(.79),length=Math.min(W*.16,100);
  marks+=label(wx,wy-14,'Wind 10°','start',ink,compact?10:12,600)+
    `<g transform="translate(${wx} ${wy}) rotate(-10)">${line(0,0,length,0,ink,1.8)}<path d="M${length-7} -4 l8 4 -8 4" fill="none" stroke="${ink}" stroke-width="1.8"/></g>`;
  marks+=rect(X(.2),Y(.65),.3*W,.4*H,'none','stroke="'+paper+'" stroke-width="2.8" opacity=".8" stroke-dasharray="5 4"')+
   rect(X(.2),Y(.65),.3*W,.4*H,'none','stroke="#47525e" stroke-width="1.4" stroke-dasharray="5 4"');
  const halo='paint-order="stroke" stroke="'+paper+'" stroke-width="3" stroke-linejoin="round"';
  sensors.forEach(([a,b],i)=>{
   marks+='<g><title>Sensor '+(i+1)+' · '+vals[i].toFixed(3)+'</title>'+circle(X(a),Y(b),ink,compact?4.6:6.5)+label(X(a)+(compact?7:10),Y(b)+4,'S'+(i+1),'start',ink,compact?10:12,700,halo)+'</g>';
  });
  marks+=circle(X(x),Y(y),'#eb6834',compact?7:10)+circle(X(x),Y(y),paper,compact?2:3,'none');
  marks+=rect(X(.2),Y(.65),W*.3,H*.4,'transparent','class="drag-area"')+circle(X(x),Y(y),'transparent',14,'none').replace('<circle','<circle class="drag-area"');
  const tickY=Y(0)+18;
  marks+=label(X(1),tickY+17,'Horizontal position (x)','middle',grey,11,500);
  marks+=label(0,0,'Vertical position (y)','middle',grey,compact?10:11,500,`transform="translate(12 ${Y(.5)}) rotate(-90)"`);
  const barW=Math.min(340,w-135),x0=(w-barW+89)/2,y0=tickY+34;
  const gradient=colors.map((c,i)=>'<stop offset="'+i/(colors.length-1)+'" stop-color="'+c+'"/>').join('');
  marks+=label(x0-10,y0+10,'Concentration','end',ink,compact?10:12,600)+rect(x0,y0,barW,10,'url(#scale)','rx="2" stroke="#dcdfd8" stroke-width=".6"');
  for(const v of [0,.5,1.5,3,6])marks+=label(x0+barW*Math.sqrt(v/6),y0+25,v===6?'6+':v,'middle',grey,11);
  const defs=`<defs><clipPath id="frame">${rect(left,top,W,H,'white','rx="6"')}</clipPath><linearGradient id="scale">${gradient}</linearGradient></defs>`;
  const content=defs+`<g clip-path="url(#frame)">${rect(left,top,W,H,colors[0])}${field}<g opacity=".18">${axes}</g></g>`+marks;
  return {html:svg(w,h,'Gaussian plume and eight sensors. Wind blows ten degrees above the horizontal.',content),left,top,W,H};
 }
 function number(value){
  if(Math.abs(value)<1e-10)return '0';
  if(Math.abs(value)>=1e5||Math.abs(value)<.001)return value.toExponential(1).replace('e+','e');
  return (+value.toPrecision(3)).toString();
 }
 const lineSeries=(a,b,f,n=120)=>linspace(a,b,n).map(x=>[x,f(x)]);
 // Curves use quantitative axes. Highlighted circles show the selected inputs.
 function curve(w,{xlabel,ylabel,domain,range,series,points=[],ticks=4,xticks,yticks,ref}){
  const compact=w<460,l=compact?51:65,r=w-25,t=44,b=compact?211:246;
  const [x0,x1]=domain,[y0,y1]=range;
  const X=x=>l+(r-l)*(x-x0)/(x1-x0),Y=y=>b-(b-t)*(y-y0)/(y1-y0);
  let out=label(l,22,ylabel,'start',ink,13,600)+label((r+l)/2,b+44,xlabel,'middle',ink,13,600);
  for(const y of yticks||linspace(y0,y1,4)){
   out+=line(l,Y(y),r,Y(y),Math.abs(y)<1e-10?'#a9b0b6':grid)+label(l-9,Y(y)+4,number(y),'end',grey,11);
  }
  for(const x of xticks||linspace(x0,x1,ticks)){
   out+=line(X(x),t,X(x),b,grid)+label(X(x),b+19,number(x),'middle',grey,11);
  }
  if(ref!==undefined)out+=line(l,Y(ref),r,Y(ref),warm,2,'6 4');
  const single=series.length===1;
  series.forEach((s,i)=>{
   const coords=s.map(([x,y])=>[X(x),Y(y)]);
   const d=path(coords);
   if(single)out+=`<path d="${d} L${X(s.at(-1)[0])} ${Y(y0)} L${X(s[0][0])} ${Y(y0)}Z" fill="${first}" opacity=".085"/>`;
   out+=`<path d="${d}" stroke="${i===0?first:second}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" fill="none" ${i?'stroke-dasharray="7 4"':''}/>`;
  });
  points.forEach(([x,y,c=warm])=>{out+=line(X(x),Y(y),X(x),b,c,1.25,'4 4')+circle(X(x),Y(y),c,6)});
  return svg(w,b+58,ylabel+' by '+xlabel,out);
 }
 function bars(w,title,labels,values,format=number,limit,colors=[first,second],ticks=4){
  const compact=w<460,l=compact?80:113,r=w-(compact?61:92),t=42,b=240;
  const lo=Math.min(0,...values),hi=limit??Math.max(0,...values);
  const X=x=>l+(r-l)*(x-lo)/(hi-lo||1);
  let out=label(15,22,title,'start',ink,13,600);
  for(const tick of linspace(lo,hi||(!lo?1:0),compact?2:ticks)){
   out+=line(X(tick),t,X(tick),b,grid)+label(X(tick),b+20,number(tick),'middle',grey,11);
  }
  out+=line(X(0),t,X(0),b,'#a9b0b6',1.25);
  values.forEach((v,i)=>{
   const y=t+(i+.5)*(b-t)/values.length;
   out+=label(l-9,y+4,labels[i],'end',ink,compact?11:13,500)+rect(Math.min(X(v),X(0)),y-13,Math.abs(X(v)-X(0)),26,colors[i%colors.length],'rx="4"')+label(r+8,y+4,format(v),'start',ink,compact?11:13,600);
  });
  return svg(w,b+36,title,out);
 }
 function chart(w,n,[a,b,q]){
  switch(n){
   case 4:{
    const f=h=>h/b;
    return curve(w,{xlabel:'Grid spacing',ylabel:'Cell Péclet number',domain:[0,.1],range:[0,Math.max(2.5,f(.1))],ref:2,series:[lineSeries(0,.1,f)],points:[[a,f(a)]]});
   }
   case 5:{
    const f=x=>(x-a)**2+(2*x-b)**2,fit=Math.min(2,Math.max(.5,(a+2*b)/5));
    return curve(w,{xlabel:'Candidate emission rate',ylabel:'Squared error',domain:[.5,2],range:[0,Math.max(f(.5),f(2))],series:[lineSeries(.5,2,f)],points:[[fit,f(fit)]],ticks:3});
   }
   case 6:{
    const p=100/(1+Math.exp(a-b));
    return bars(w,'Posterior probability (%)',['Source A','Source B'],[p,100-p],v=>v.toFixed(1)+'%',100);
   }
   case 7:return bars(w,'Number of linear solves',['Forward','Adjoint'],[a,b],v=>v.toLocaleString('en-US'));
   case 8:{
    const f=x=>Math.tanh(2*x),y=f(a),z=a-2*b*(y-1)*(1-y*y);
    return curve(w,{xlabel:'Weight',ylabel:'Neuron prediction',domain:[-2,Math.max(2,Math.ceil(z))],range:[-1,1],series:[lineSeries(-2,Math.max(2,Math.ceil(z)),f)],points:[[a,y,second],[z,f(z)]]});
   }
   case 9:{
    const f=i=>(1-10*a)**i,values=Array.from({length:b+1},(_,i)=>[i,f(i)]);
    return curve(w,{xlabel:'Training step',ylabel:'Weight',domain:[0,b],range:[Math.min(0,...values.map(v=>v[1])),Math.max(1,...values.map(v=>v[1]))],series:[values],points:[[b,f(b)]],xticks:[...new Set(linspace(0,b,4).map(Math.round))]});
   }
   case 10:{
    const f=x=>Math.exp(-x*x/2);
    return curve(w,{xlabel:'Distance in source widths',ylabel:'Fraction of peak strength',domain:[0,6],range:[0,1],series:[lineSeries(0,6,f)],points:[[a,f(a)]],ticks:6});
   }
   case 11:return bars(w,'Contribution to the prediction',['Mode 1','Mode 2','Total'],[q*a*.6,q*b*.2,q*(a*.6+b*.2)],v=>v.toFixed(2),undefined,[second,second,first]);
   case 12:return bars(w,'Energy by mode (%)',['Mode 1','Mode 2','Mode 3','Mode 4'],[64,25,9,2],v=>v+'%',80,Array.from({length:4},(_,i)=>i<a?first:'#c3c9ce'));
   case 13:{
    const f=x=>Math.hypot(a,x);
    return curve(w,{xlabel:'Model error (standard deviation)',ylabel:'Combined standard deviation',domain:[0,.1],range:[0,.15],series:[lineSeries(0,.1,f)],points:[[b,f(b)]]});
   }
   case 14:return bars(w,'Estimated online time (seconds)',['Table','DeepONet','Plume'],[.177*a,.0699*a,.0152*a],v=>number(v),undefined,[second,first,'#8a949e']);
   case 15:return bars(w,'Distance relative to the true distance',['True','Fitted'],[1,a/b],v=>v.toFixed(2)+'×');
   case 16:{
    const f=x=>Math.sin(x*Math.PI/180)**2;
    return curve(w,{xlabel:'Angle between sensitivities (degrees)',ylabel:'Fisher determinant',domain:[0,180],range:[0,1],series:[lineSeries(0,180,f)],points:[[a,f(a)]]});
   }
   case 17:{
    const f=x=>Math.log(x/b);
    return curve(w,{xlabel:'Observed concentration',ylabel:'Log error',domain:[1,20],range:[-3,3],series:[lineSeries(1,20,f)],points:[[a,f(a)]],xticks:[1,5,10,15,20]});
   }
   case 18:{
    const f=x=>x*Math.log10(a);
    return curve(w,{xlabel:'Number of unknowns',ylabel:'Grid size (log₁₀)',domain:[1,8],range:[0,Math.ceil(f(8))],series:[lineSeries(1,8,f)],points:[[b,f(b)]],ticks:7});
   }
  }
 }
 function cross(w,[,,q,K,U]){
  const f=(xi,y)=>profile(xi,y,q,K,U);
  return curve(w,{xlabel:'Crosswind offset',ylabel:'Concentration',domain:[-1,1],range:[0,1.1*f(.5,0)],series:[.5,1].map(xi=>lineSeries(-1,1,y=>f(xi,y),200))});
 }
 function exportFigure(chapter,title,parameters,legend,figure){
  const w=780;
  const content=figure(w);
  const h=Number(content.match(/height="(\d+)"/)[1]);
  return svg(w,h+115,title,
    label(22,28,title,'start',ink,19,600)+label(22,53,parameters,'start',grey,14)+
    '<g transform="translate(0 65)">'+content+'</g>'+
    label(w/2,h+95,legend||'Finding the Source · Chapter '+chapter,'middle',grey,13));
 }
 return {map,chart,cross,readings,exportFigure};
})();
