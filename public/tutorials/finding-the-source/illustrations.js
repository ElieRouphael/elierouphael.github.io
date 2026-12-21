// Standalone SVG illustrations for the derivations. Coordinates are computed
// at the current reading width, including when a figure is enlarged or saved.
const inlineFigures=(()=>{
 const T='#2a78d6',B='#4a3aa7',O='#eb6834',P='#2e9a5f',N='#16202a',G='#6b7581',rule='#dcdfd8';
 const palette=[T,B,O,P],white='#fbfbf8',PI=Math.PI,rad=PI/180;
 const {abs,sqrt,sin,cos,exp,log,tanh,hypot,max,min}=Math;
 const f=(x,n=2)=>Number(x.toFixed(n)).toFixed(n);
 const num=x=>abs(x)<1e-10?'0':String(+x.toPrecision(3));
 const rnd=x=>Math.round(x*100)/100;
 const sum=a=>a.reduce((s,v)=>s+v,0);
 const range=(a,b,n=120)=>Array.from({length:n+1},(_,i)=>a+(b-a)*i/n);
 const normal=(x,m,s)=>exp(-.5*((x-m)/s)**2)/(sqrt(2*PI)*s);
 const clamp=(a,b,v)=>max(a,min(b,v));
 const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
 const defs={};
 let W,H,tiny,uid,pick;
 function add(n,step,title,prompt,key,controls,render){
  const list=defs[n]??=[];
  list.push({n,step,title,prompt,key,controls,render,id:'fig-'+n+'-'+(list.length+1),number:n+'.'+(list.length+1)});
 }
 // Coloured words take the darker blue and orange, which are easier to read.
 const inks={[T]:'#2159a8',[O]:'#b3541e'};
 function text(x,y,s,c=N,size=12,weight=500,anchor='middle',extra=''){
  return '<text x="'+rnd(x)+'" y="'+rnd(y)+'" text-anchor="'+anchor+'" font-size="'+size+'" font-weight="'+weight+'" fill="'+(inks[c]||c)+'" '+extra+'>'+esc(s)+'</text>';
 }
 const halo='paint-order="stroke" stroke="'+white+'" stroke-width="4" stroke-linejoin="round"';
 const line=(x,y,u,v,c=rule,w=1,dash='')=>'<line x1="'+rnd(x)+'" y1="'+rnd(y)+'" x2="'+rnd(u)+'" y2="'+rnd(v)+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+(dash||'none')+'"/>';
 const box=(x,y,w,h,fill='#eef0ea',r=6,stroke='none',attr='')=>'<rect x="'+rnd(x)+'" y="'+rnd(y)+'" width="'+rnd(w)+'" height="'+rnd(h)+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" '+attr+'/>';
 const dot=(x,y,c=T,r=5,stroke=white)=>'<circle cx="'+rnd(x)+'" cy="'+rnd(y)+'" r="'+r+'" fill="'+c+'" stroke="'+stroke+'" stroke-width="1.8"/>';
 const path=(points,c=T,w=2.6,fill='none',dash='')=>'<path d="M'+points.map(([x,y])=>rnd(x)+','+rnd(y)).join(' ')+(fill==='none'?'':'Z')+'" stroke="'+c+'" stroke-width="'+w+'" fill="'+fill+'" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="'+(dash||'none')+'"/>';
 function arrow(x,y,u,v,c=T,w=2){
  const a=Math.atan2(v-y,u-x),len=hypot(u-x,v-y);
  if(len<.2||w<=0)return '';
  const d=min(len,6+w);
  return line(x,y,u-d*.6*cos(a),v-d*.6*sin(a),c,w)+path([[u,v],[u-d*cos(a-.45),v-d*sin(a-.45)],[u-d*cos(a+.45),v-d*sin(a+.45)]],c,1,c);
 }
 function node(x,y,w,label,value,c=T){
  return box(x-w/2,y-24,w,48,c+'0d',8,c)+text(x,y-7,label,G,tiny?10:12,600)+text(x,y+14,value,c,tiny?13:15,700);
 }
 function grab(x,y,fn,c=O){
  pick=fn;
  return dot(x,y,c,8)+dot(x,y,white,2,'none')+'<circle class="handle" cx="'+x+'" cy="'+y+'" r="17" fill="transparent"/>';
 }
 function seed(n){
  let x=n;
  const rand=()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return (x+.5)/4294967296};
  return {rand,z:()=>sqrt(-2*log(rand()))*cos(2*PI*rand())};
 }
 const series=(fn,c=T,dash='',steps=120)=>({fn,c,dash,steps});
 function graph(xlabel,ylabel,[x0,x1],[y0,y1],curves=[],overlay=()=>'',xticks,yticks,under=()=>''){
  const l=tiny?46:62,r=W-24,t=37,b=H-47,X=x=>l+(r-l)*(x-x0)/(x1-x0),Y=y=>b-(b-t)*(y-y0)/(y1-y0);
  const a={X,Y,l,r,t,b,x:px=>x0+(px-l)*(x1-x0)/(r-l),y:py=>y0+(b-py)*(y1-y0)/(b-t)};
  let axes=text(l,19,ylabel,N,12,650,'start')+text((r+l)/2,H-6,xlabel,N,12,600);
  for(const x of xticks||range(x0,x1,4))axes+=line(X(x),t,X(x),b,x===0?'#a9b0b6':rule)+text(X(x),b+20,num(x),G,11);
  for(const y of yticks||range(y0,y1,4))axes+=line(l,Y(y),r,Y(y),abs(y)<1e-10?'#a9b0b6':rule)+text(l-8,Y(y)+4,num(y),G,11,500,'end');
  const clip='view-'+uid;
  let art=under(a);
  for(const s of curves)art+=path(range(x0,x1,s.steps).map(x=>[X(x),Y(s.fn(x))]),s.c,2.7,'none',s.dash);
  return axes+'<defs><clipPath id="'+clip+'">'+box(l-1,t-2,r-l+2,b-t+4,white,0)+'</clipPath></defs><g clip-path="url(#'+clip+')">'+art+'</g>'+overlay(a);
 }
 function ribbon({X,Y},lo,hi,low,high,c=T){
  const xs=range(lo,hi);
  return path(xs.map(x=>[X(x),Y(low(x))]).concat(xs.reverse().map(x=>[X(x),Y(high(x))])),'none',0,c+'24');
 }
 // A diagram with equal horizontal and vertical units preserves angles.
 function plane(x0,x1,y0,y1,xLabel,yLabel,draw){
  const unit=min((W-78)/(x1-x0),(H-70)/(y1-y0)),l=(W-unit*(x1-x0))/2,b=H-43;
  const X=x=>l+(x-x0)*unit,Y=y=>b-(y-y0)*unit;
  const base=10**Math.floor(Math.log10(34/unit));
  const step=[1,2,2.5,5,10].find(v=>v*base*unit>=34)*base;
  let s=box(X(x0),Y(y1),unit*(x1-x0),unit*(y1-y0),'#eef0ea');
  for(let i=Math.ceil(x0/step-1e-8);i<=x1/step+1e-8;i++){
   const x=X(i*step);
   s+=line(x,Y(y0),x,Y(y1))+text(x,b+15,num(i*step),G,11);
  }
  for(let i=Math.ceil(y0/step-1e-8);i<=y1/step+1e-8;i++){
   const y=Y(i*step);
   s+=line(X(x0),y,X(x1),y)+text(l-7,y+3,num(i*step),G,11,500,'end');
  }
  s+=line(X(x0),Y(0),X(x1),Y(0),'#98a1aa',1.2)+line(X(0),Y(y0),X(0),Y(y1),'#98a1aa',1.2);
  return s+text(W/2,H-6,xLabel,N,12,600)+text(W/2,15,yLabel,N,12,600)+draw({X,Y,unit,x:v=>x0+(v-l)/unit,y:v=>y0+(b-v)/unit});
 }
 // Mark the orthogonal projection without covering the endpoints.
 function corner(x,y,cx,cy,ex,ey){
  const d=hypot(cx-x,cy-y),r=hypot(ex-cx,ey-cy);
  if(min(d,r)<14)return '';
  const side=min(10,.38*d,.38*r);
  const u=(x-cx)*side/d,v=(y-cy)*side/d,p=(ex-cx)*side/r,q=(ey-cy)*side/r;
  return path([[cx+u,cy+v],[cx+u+p,cy+v+q],[cx+p,cy+q]],G,1.4);
 }
 function ellipse(x,y,rx,ry,angle,c){
  return '<ellipse cx="'+x+'" cy="'+y+'" rx="'+rx+'" ry="'+ry+'" transform="rotate('+angle+' '+x+' '+y+')" fill="'+c+'1a" stroke="'+c+'" stroke-width="2"/>';
 }
 function heat(xv,yv,xlab,ylab,fn,marks){
  const cols=64,rows=36,l=42,t=15,r=W-20,b=H-48,dx=(r-l)/cols,dy=(b-t)/rows;
  const X=x=>l+(r-l)*(x-xv[0])/(xv[1]-xv[0]),Y=y=>b-(b-t)*(y-yv[0])/(yv[1]-yv[0]);
  const fill=figureScale;
  let s='';
  for(let i=0;i<cols;i++)for(let j=0;j<rows;j++){
   const x=xv[0]+(xv[1]-xv[0])*(i+.5)/cols,y=yv[0]+(yv[1]-yv[0])*(j+.5)/rows;
   s+=box(l+i*dx,b-(j+1)*dy,dx+.35,dy+.35,fill[clamp(0,8,Math.round(8*fn(x,y)))],0);
  }
  for(const x of range(...xv,4))s+=text(X(x),b+20,num(x),G,11);
  for(const y of range(...yv,4))s+=text(l-6,Y(y)+4,num(y),G,10,500,'end');
  return s+text((l+r)/2,H-8,xlab+'   /   '+ylab,N,12,600)+marks(X,Y);
 }


 // Part I · Transport and discretisation
 add(1,2,'Follow a parcel of air','Change the wind angle. The horizontal and vertical arrows add up to the same displacement as the sloping path.',['Travel path','Horizontal travel','Vertical travel'],[['Wind angle (°)',0,50,1,10],['Travel time',.2,1.4,.05,1]],(a,t)=>{
  const x=t*cos(a*rad),y=t*sin(a*rad);
  return [plane(0,1.5,0,1.2,'Horizontal distance','Vertical distance',({X,Y})=>arrow(X(0),Y(0),X(x),Y(0),B,3)+arrow(X(x),Y(0),X(x),Y(y),O,3)+arrow(X(0),Y(0),X(x),Y(y),T,3)+dot(X(x),Y(y))+text(X(x/2),Y(y/2)-11,'U = 1',T,12,650,'middle',halo)), 'Δx = '+f(x)+'   ·   Δy = '+f(y)+'   ·   Distance = '+f(t)];
 });
 add(1,3,'The eight-sensor fingerprint','Move the source up and down. The tallest bars switch stations. Changing the rate alone stretches the whole fingerprint.',['Current reading','Original reading'],[['Source height',.25,.65,.01,.43],['Rate',.5,2,.05,1.25]],(y,q)=>{
  const v=plots.readings(.42,y,q),ref=plots.readings(.42,.43,1.25);
  return [graph('Sensor number','Concentration',[.5,8.5],[0,6],[],({X,Y})=>v.map((d,i)=>box(X(i+1)-(W-80)/32,Y(d),(W-80)/16,Y(0)-Y(d),T,3)+dot(X(i+1),Y(ref[i]),B,5)).join(''),range(1,8,7)), 'Strongest station S'+(v.indexOf(max(...v))+1)+'   ·   Peak = '+f(max(...v),3)];
 });
 add(1,5,'How far is the candidate from the data?','Move the candidate horizontally. Orange segments show the residuals against a fixed, noiseless release at x₀ = 0.42.',['Prediction','Target','Residual'],[['Candidate x₀',.2,.8,.01,.65],['Candidate rate',.5,2,.05,1.25]],(x,q)=>{
  const v=plots.readings(x,.43,q),d=plots.readings(.42,.43,1.25);
  return [graph('Sensor number','Concentration',[.5,8.5],[0,9],[],({X,Y})=>v.map((a,i)=>line(X(i+1),Y(a),X(i+1),Y(d[i]),O,3)+dot(X(i+1),Y(d[i]),B,7)+dot(X(i+1),Y(a),T,4)).join(''),range(1,8,7)), 'Sum of squared residuals = '+f(sum(v.map((a,i)=>(d[i]-a)**2)),3)];
 });
 add(2,1,'Balance a control volume','The patch starts with 10 units. Balance inflow and production against outflow so the amount stays constant.',['Inflow','Production','Outflow'],[['Inflow per second',0,8,1,4],['Outflow per second',0,10,1,5]],(a,b)=>{
  const m=10+a+2-b,L=.27*W,R=.73*W,y=.52*H,h=H*.49;
  return [box(L,y-h/2,R-L,h,'#eef0ea',6,N)+box(L+1,y+h/2-h*m/20,R-L-2,h*m/20,T+'33',3)+
   arrow(12,y,L-3,y,T,a)+arrow(R+3,y,W-12,y,O,b)+arrow(W/2,36,W/2,y-h/2-3,B,3)+
   text(W/2,23,'Source +2',B,13,650)+text(L/2,y-14,'In '+a,T,13,650)+text((W+R)/2,y-14,'Out '+b,O,13,650)+
   text(W/2,y-4,m+' units',N,18,700)+text(W/2,y+17,'after 1 s')+text(W/2,H-19,'Initial amount = 10',G), 'Change per second = '+a+' + 2 − '+b+' = '+(a+2-b)];
 });
 add(2,2,'Which way does the flux point?','The wind carries tracer to the right. Increase the uphill concentration gradient until diffusion cancels advection.',['Advection','Diffusion','Net flux'],[['Gradient',-30,70,1,25],['Speed',.2,1.4,.1,1]],(g,u)=>{
  const values=[u,-.02*g,u-.02*g],x=W*.47,k=.23*W;
  return [line(x,20,x,H-20,G,1,'4 4')+values.map((v,i)=>{
   const y=H*(.24+.29*i);
   return text(W/2,y-19,['uc','−K ∂c/∂x','Total'][i]+' = '+f(v),palette[i],13,650)+arrow(x,y,x+k*v,y,palette[i],5)+dot(x,y,palette[i],4);
  }).join(''),'At c = 1 and K = 0.02 the net flux is '+f(values[2])];
 });
 add(2,4,'Narrow the injection, keep the mass','Halve the source width. The centre gets four times higher. The dashed curve shows how much mass lies inside each ring of radius r per unit radial distance, scaled to its own peak.',['Density / fixed scale','Ring profile / its peak'],[['Width σ',.015,.075,.005,.03]],s=>{
  const peak=1/(2*PI*s*s),ref=1/(2*PI*.015**2);
  return [graph('Radius r','Scaled value',[0,.2],[0,1],[series(x=>peak/ref*exp(-.5*(x/s)**2)),series(x=>x/s*exp(.5-.5*(x/s)**2),B,'6 4')],({X,Y})=>dot(X(s),Y(1),B)), 'Unit mass   ·   Peak density = '+f(peak,1)+'   ·   Fixed scale = '+f(ref,1)];
 });
 add(3,1,'Resolve the sensor displacement','Rotate the wind while keeping the sensor fixed at S3. The crosswind offset changes sign when the plume centre passes the sensor.',['Along wind','Across wind','Sensor S3'],[['Wind angle (°)',0,55,1,10]],a=>{
  const c=cos(a*rad),s=sin(a*rad),xi=.58*c+.17*s,eta=.17*c-.58*s;
  return [plane(-.05,.8,-.08,.46,'Horizontal displacement','Vertical displacement',({X,Y})=>line(X(0),Y(0),X(.58),Y(.17),G,1.5,'5 4')+arrow(X(0),Y(0),X(c*xi),Y(s*xi),T,3)+arrow(X(c*xi),Y(s*xi),X(.58),Y(.17),B,3)+dot(X(0),Y(0),N)+corner(X(0),Y(0),X(c*xi),Y(s*xi),X(.58),Y(.17))+dot(X(.58),Y(.17),O,6)+text(X(.58)+16,Y(.17)+4,'S3',O,12,650)), 'ξ = '+f(xi,4)+'   ·   η = '+f(eta,4)];
 });
 add(3,3,'Watch variance grow with travel time','Slide forward in time. The shaded band covers one standard deviation on each side, enclosing about 68% of the mass.',['Current density','Initial profile'],[['Travel time',0,1,.01,.25],['Diffusivity',.005,.04,.005,.02]],(t,k)=>{
  const s=sqrt(.0009+2*k*t),fn=x=>normal(x,0,s);
  return [graph('Crosswind offset','Unit-area density',[-.6,.6],[0,14],[series(x=>normal(x,0,.03),B,'6 4',240),series(fn,T,'',240)],undefined,undefined,undefined,a=>ribbon(a,-s,s,()=>0,fn)), 'Variance = '+f(s*s,4)+'   ·   Width = '+f(s,3)+'   ·   Peak = '+f(fn(0))];
 });
 add(3,6,'Reflect the plume at the ground','Raise the release. At height zero the slopes of the real and image profiles cancel, leaving a horizontal tangent to the sum.',['Real source','Image source','Sum above ground'],[['Release height',0,2,.05,.6],['Vertical width',.4,1.2,.05,.8]],(h,s)=>{
  const a=z=>normal(z,h,s),b=z=>normal(z,-h,s),total=z=>a(z)+b(z);
  return [graph('Height z','Vertical density',[-3,3],[0,2.1],[series(a),series(b,B,'6 4')],({X,Y,t,b:bottom})=>line(X(0),t,X(0),bottom,N,1.5,'3 4')+path(range(0,3).map(z=>[X(z),Y(total(z))]),O,3)+line(X(-.48),Y(total(0)),X(.48),Y(total(0)),O,2)+dot(X(0),Y(total(0)),O)), 'Ground value = '+f(total(0),3)+'   ·   Vertical slope at ground = 0'];
 });


 add(4,2,'A slope from two neighbours','Bring the two samples together. The dashed secant approaches the tangent at the centre of the interval.',['sin x','Tangent','Secant'],[['Centre x',-.7,.7,.05,.4],['Spacing h',.05,1.2,.05,.9]],(x,h)=>{
  const slope=(sin(x+h)-sin(x-h))/(2*h),sec=z=>sin(x-h)+(z-x+h)*slope;
  return [graph('Coordinate x','Function value',[-2,2],[-1.5,1.5],[series(sin),series(z=>sin(x)+(z-x)*cos(x),B),series(sec,O,'6 4')],({X,Y})=>[-h,h].map(d=>dot(X(x+d),Y(sin(x+d)),O,6)).join('')+dot(X(x),Y(sin(x)),T)), 'Central difference '+f(slope,4)+'   ·   Exact '+f(cos(x),4)+'   ·   Error '+f(abs(slope-cos(x)),4)];
 });
 add(4,3,'Read the five-point stencil','The numbers are neighbour weights after division by the central coefficient. Look for the first negative weight as the grid becomes coarser.',['Positive weight','Centre','Negative weight'],[['Grid spacing',.005,.08,.005,.01],['Wind angle (°)',0,90,5,0]],(h,a)=>{
  const x=W/2,y=H/2,s=h/(8*.02),dx=cos(a*rad)*s,dy=sin(a*rad)*s,wx=[.25+dx,.25-dx,.25+dy,.25-dy];
  let out='';
  [[-.34,0],[.34,0],[0,.34],[0,-.34]].forEach(([u,v],i)=>{
   const c=wx[i]<-1e-8?O:T;
   out+=arrow(x+u*W*.7,y+v*H*.7,x+Math.sign(u)*42,y+Math.sign(v)*27,c,1+abs(wx[i])*5)+node(x+u*W,y+v*H,77,['West','East','South','North'][i],f(wx[i],3),c);
  });
  return [out+node(x,y,78,'Centre','C',B),'Sum of weights = 1   ·   Smallest weight = '+f(min(...wx),3)];
 });
 add(4,6,'Sample between the grid nodes','Drag the orange point. First blend the values along the top and bottom, then interpolate vertically between those two results.',['Edge samples','Vertical blend','Sensor'],[['Horizontal fraction',0,1,.01,.25],['Vertical fraction',0,1,.01,.5]],(a,b)=>{
  const l=W*.16,r=W*.84,t=39,d=H-39,x=l+a*(r-l),y=d-b*(d-t);
  let s='';
  for(let i=0;i<24;i++)for(let j=0;j<16;j++)s+=box(l+i*(r-l)/24,t+j*(d-t)/16,(r-l)/24+.4,(d-t)/16+.4,'hsl(180 55% '+(94-42*(2*i/23+4*(15-j)/15)/6)+'%)',0);
  return [s+line(l,t,r,t,T,3)+line(l,d,r,d,T,3)+line(x,t,x,d,B,3)+dot(x,t,T)+dot(x,d,T)+text(x,22,f(5+2*a),T,13,700)+text(x,H-11,f(1+2*a),T,13,700)+[1,3,5,7].map((v,i)=>text(i%2?r+17:l-17,i<2?d+4:t+4,v,N,15,700)).join('')+grab(x,y,(u,v)=>[(u-l)/(r-l),(d-v)/(d-t)]),'Interpolated value = 1 + 2a + 4b = '+f(1+2*a+4*b)];
 });
 // Part II · Inverse problems
 add(5,1,'From residual to likelihood','A residual of two noise standard deviations is much less likely than a residual of one. Vary the noise while holding the error fixed.',['Relative likelihood','Selected residual'],[['Residual',-1,1,.01,.4],['Noise σ',.05,.5,.01,.2]],(e,s)=>{
  const fn=x=>exp(-.5*(x/s)**2);
  return [graph('Measurement minus prediction','Relative likelihood',[-1,1],[0,1],[series(fn)],({X,Y,b})=>line(X(e),b,X(e),Y(fn(e)),B,2,'4 4')+dot(X(e),Y(fn(e)),B,6)), 'Misfit = '+f(.5*(e/s)**2)+'   ·   Relative likelihood = '+num(fn(e))];
 });
 add(5,3,'Drop a perpendicular to the model','Drag the orange point. The nearest prediction on the blue line gives the rate that minimises the squared distance to the data.',['Model q(1, 2)','Best fit','Data'],[['Reading 1',0,3,.05,1],['Reading 2',0,4,.05,3]],(a,b)=>{
  const q=(a+2*b)/5;
  const loss=z=>(a-z)**2+(b-2*z)**2;
  const width=W,height=H,stacked=W<525;
  if(stacked)H=232;
  else W=Math.round(width*.46);
  const geometry=plane(-.3,3.8,-.25,4.6,'Reading 1','Reading 2',({X,Y,x,y})=>
   line(X(0),Y(0),X(2.24),Y(4.48),T,3)+line(X(q),Y(2*q),X(a),Y(b),O,2.4,'5 4')+
   corner(X(0),Y(0),X(q),Y(2*q),X(a),Y(b))+dot(X(q),Y(2*q),B,6)+grab(X(a),Y(b),(u,v)=>[x(u),y(v)]));
  const dx=stacked?0:W,dy=stacked?H+12:0;
  W=width-dx;
  if(stacked)H=202;
  const curve=graph('Rate q','Squared distance',[0,2.4],[0,30],[series(loss,N)],({X,Y,b})=>
   line(X(q),b,X(q),Y(loss(q)),B,2,'4 3')+dot(X(q),Y(loss(q)),B,6),[0,.6,1.2,1.8,2.4],[0,10,20,30]);
  W=width;
  H=stacked?dy+H:height;
  return [geometry+'<g transform="translate('+dx+' '+dy+')">'+curve+'</g>','q̂ = '+f(q,3)+'   ·   Residual length = '+f(sqrt(loss(q)),3)+'   ·   Minimum squared error = '+f(loss(q),3)];
 });
 add(5,5,'Locate the valley of plausible sources','The cells that stand out most fit the eight clean readings best, after fitting rate at every position. Increase the noise scale and follow the long axis of the valley.',['High fit','Low fit','True release'],[['Noise scale (%)',3,20,1,7],['True x₀',.25,.75,.01,.42]],(p,x)=>{
  const d=plots.readings(x,.43,1.25),s=max(...d)*p/100;
  let count=0;
  const fn=(a,b)=>{
   const g=plots.readings(a,b,1),q=clamp(.5,2,sum(g.map((v,i)=>d[i]*v))/sum(g.map(v=>v*v)));
   const misfit=sum(g.map((v,i)=>((d[i]-q*v)/s)**2))/2;
   if(misfit<=2)count++;
   return exp(-misfit/3);
  };
  return [heat([.2,.8],[.25,.65],'Horizontal x₀','Vertical y₀',fn,(X,Y)=>dot(X(x),Y(.43),O,6)),count+' of 2,304 cells have Φ ≤ 2   ·   Colour intensity follows exp(−Φ/3)'];
 });
 add(6,3,'Truncate the Gaussian at the prior bounds','Move the unconstrained rate towards 2. The shaded part survives the box prior. The posterior mean shifts away from the boundary.',['Retained density','Unrestricted shape','Posterior mean'],[['Unrestricted rate',.4,2.15,.01,1.8],['Rate spread',.06,.4,.01,.23]],(m,s)=>{
  const fn=x=>exp(-.5*((x-m)/s)**2),q=range(.5,2,1000),weights=q.map((v,i)=>fn(v)*(i===0||i===1000 ? .5 : 1)),mean=sum(q.map((v,i)=>v*weights[i]))/sum(weights);
  return [graph('Emission rate','Density relative to original peak',[0,2.5],[0,1.05],[series(fn,B,'5 4')],a=>line(a.X(mean),a.t,a.X(mean),a.b,O,2)+[.5,2].map(v=>line(a.X(v),a.t,a.X(v),a.b,T,2)).join(''),[0,.5,1,1.5,2,2.5],[0,.25,.5,.75,1],a=>ribbon(a,.5,2,()=>0,fn)), 'Box MAP = '+f(clamp(.5,2,m))+'   ·   Posterior mean ≈ '+f(mean,3)];
 });
 add(6,5,'Take a Metropolis walk','Advance one step at a time through fixed random draws. Rejected proposals leave a horizontal segment. The target is a standard normal distribution.',['Retained state','Accepted proposal','Rejected proposal'],[['Step',1,40,1,16],['Proposal scale',.2,2,.1,1.3]],(k,s)=>{
  const rng=seed(6),states=[-2],props=[],ok=[];
  for(let i=0;i<k;i++){
   const x=states[i],y=x+s*rng.z(),pass=log(rng.rand())<min(0,.5*(x*x-y*y));
   props.push(y);ok.push(pass);states.push(pass?y:x);
  }
  const h=max(3,Math.ceil(max(...props.map(abs))));
  return [graph('Step','State or proposal',[0,40],[-h,h],[],({X,Y})=>path(states.map((x,i)=>[X(i),Y(x)]),T)+props.map((p,i)=>line(X(i+1),Y(states[i+1]),X(i+1),Y(p),O,1,'3 3')+dot(X(i+1),Y(p),ok[i]?B:O,3.8)).join('')), (ok[k-1]?'Accepted':'Rejected')+'   ·   Current state '+f(states[k])+'   ·   '+ok.filter(Boolean).length+' of '+k+' moves accepted'];
 });
 add(6,6,'Count the intervals that cover truth','Each line is one interval from a fixed simulated sample of 30 standard normal estimates. A wider interval covers more cases but gives a less precise answer.',['Contains zero','True value','Misses zero'],[['Half-width in standard errors',.25,3,.01,1.96]],z=>{
  const rng=seed(195),v=range(1,30,29).map(()=>rng.z()),hit=v.filter(x=>abs(x)<=z).length;
  return [graph('Simulated case','Estimate and interval',[0,31],[-6,6],[],({X,Y,l,r})=>line(l,Y(0),r,Y(0),B,2,'5 3')+v.map((x,i)=>line(X(i+1),Y(x-z),X(i+1),Y(x+z),abs(x)<=z?T:O,2)+dot(X(i+1),Y(x),abs(x)<=z?T:O,3)).join(''),[1,10,20,30]),'Observed coverage = '+hit+'/30   ·   Interval width = '+f(2*z)];
 });


 add(7,2,'One Gauss–Newton step','In this scalar example the model is x² and the observation is 1. Follow the tangent to the target line, then compare the new prediction with the target.',['Model','Local tangent','Target'],[['Starting x',.25,2,.05,.6]],x=>{
  const z=x+(1-x*x)/(2*x);
  return [graph('Parameter x','Predicted reading',[0,2.4],[0,6],[series(t=>t*t),series(t=>x*x+2*x*(t-x),B,'6 4'),series(()=>1,O)],({X,Y})=>dot(X(x),Y(x*x),T,6)+line(X(z),Y(1),X(z),Y(z*z),B,2)+dot(X(z),Y(1),O)+dot(X(z),Y(z*z),B)), 'Updated x = '+f(z,3)+'   ·   New prediction = '+f(z*z,3)];
 });
 add(7,4,'Read a response table by column','Each column is a unit release at a different x₀ with y₀ fixed at 0.43. Select a release and read all eight station responses down that column. The cells that stand out most have the largest readings.',['Unit readings','Selected column'],[['Column',1,10,1,5]],j=>{
  const l=41,t=30,dx=(W-105)/10,dy=(H-43)/8;
  let s=text(7,16,'x₀',N,12,600,'start')+text(W-28,16,'Value',B,11,600);
  for(let i=0;i<10;i++){
   const x=.23+i*.06,v=plots.readings(x,.43,1);
   s+=text(l+dx*(i+.5),16,tiny?f(x).slice(1):f(x),i===j-1?B:G,tiny?10:12,600);
   v.forEach((g,k)=>{
    s+=box(l+i*dx,t+k*dy,dx-2,dy-2,'hsl(177 64% '+(97-74*min(1,g/4))+'%)',2);
    if(i===j-1)s+=text(W-28,t+(k+.5)*dy+3,f(g),B,12,650);
    if(!i)s+=text(21,t+(k+.5)*dy+3,'S'+(k+1),G,11,600);
   });
  }
  return [s+box(l+(j-1)*dx-1,t-1,dx,8*dy,'none',3,B,'stroke-width="2.5"'),'Column '+j+'   ·   x₀ = '+f(.23+(j-1)*.06)+'   ·   8 predictions from one source'];
 });
 add(7,6,'Compare profiling with marginalisation','Each row contains likelihood weights at three rates. Change the width of the second row by raising both outer weights. Compare the best cell with the total row mass.',['Best cell','Row sum'],[['Outer weight',0,4,.1,3]],a=>{
  const dx=W/5,y=H*.21;
  let s='';
  ['Rate 1','Rate 2','Rate 3','Best','Sum'].forEach((v,i)=>s+=text((i+.5)*dx,y-15,v,i===4?B:i===3?T:G,12,650));
  [[0,9,0,9,9],[a,4,a,4,4+2*a]].forEach((row,k)=>row.forEach((v,i)=>{
   const c=i===4?B:T;
   s+=box(dx*i+4,y+k*H*.3,dx-8,H*.24,c+Math.round(15+v*12).toString(16).padStart(2,'0'),5)+text((i+.5)*dx,y+k*H*.3+H*.12+5,num(v),N,15,700);
  }));
  return [s+text(W/2,H-19,'Top row = position A     ·     Bottom row = position B',G,tiny?10:12),'MAP at A   ·   Probability of B = '+f(100*(4+2*a)/(13+2*a),1)+'%'];
 });
 // Part III · Neural networks
 add(8,1,'Build a bump with two neurons','Move the second transition towards the first. The two tanh outputs cancel where they agree. The orange curve is half of their difference.',['First neuron','Second neuron','Combined output'],[['Steepness',1,12,.5,5],['Second centre',-.4,.8,.05,.4]],(s,b)=>{
  const left=x=>tanh(s*(x+.4)),right=x=>tanh(s*(x-b));
  return [graph('Input x','Activation',[-1.2,1.2],[-1.1,1.1],[series(left),series(right,B,'6 4'),series(x=>(left(x)-right(x))/2,O)],undefined,undefined,[-1,-.5,0,.5,1]), 'Peak height = '+f(tanh(s*(b+.4)/2),3)+'   ·   Separation = '+f(b+.4)];
 });
 add(8,2,'Trace a signal through a hidden layer','Each connection is labelled with its weight. The hidden neurons use tanh and no bias. The output adds their weighted contributions.',['Input','Hidden activation','Output'],[['Input x',-2,2,.05,.7],['Upper output weight',-2,2,.1,1.5]],(x,v)=>{
  const a=tanh(2*x),b=tanh(-x),y=H/2,d=W*.34;
  let s='';
  [-1,1].forEach((sign,i)=>{
   const h=y+sign*H*.29;
   s+=arrow(W/2-d+34,y,W/2-39,h,B,2.3)+arrow(W/2+39,h,W/2+d-34,y,O,2.3)+
    text(W/2-d/2,(h+y)/2-8,i?'−1':'2',N,12,600,'middle',halo)+text(W/2+d/2,(h+y)/2-8,i?'0.5':f(v,1),N,12,600,'middle',halo);
  });
  return [s+node(W/2-d,y,66,'Input',f(x))+node(W/2,y-H*.29,76,'h₁',f(a,3),B)+node(W/2,y+H*.29,76,'h₂',f(b,3),B)+node(W/2+d,y,66,'Output',f(v*a+.5*b),O),'ŷ = '+f(v*a,3)+' + ('+f(.5*b,3)+') = '+f(v*a+.5*b,3)];
 });
 add(8,4,'Follow the backward pass','Start at the loss and move backwards. Each orange number is the derivative of the loss with respect to the value above it. Here x = 1, b = c = 0, v = 2 and the target is 1.',['Forward values','Forward path','Gradients'],[['Weight w',-1,2,.05,.5],['Backward steps',0,3,1,3]],(w,k)=>{
  const h=tanh(w),e=2*h-1,vals=[w,h,2*h,e*e/2],grad=[2*e*(1-h*h),2*e,e,1],d=W/4,y=H*.33,b=H*.73,sw=min(108,d-16);
  let s='';
  vals.forEach((v,i)=>{
   const x=d*(i+.5);
   s+=node(x,y,sw,['w','tanh(w)','ŷ','Loss'][i],f(v,3));
   if(i<3)s+=arrow(x+sw/2+1,y,x+d-sw/2-1,y,B);
   if(3-i<=k){
    s+=line(x,y+24,x,b-17,G,1,'3 4')+text(x,b+3,f(grad[i],3),O,tiny?12:15,700)+text(x,b+21,['∂L/∂w','∂L/∂h','∂L/∂ŷ','∂L/∂L'][i],G,11);
    if(i<3)s+=arrow(x+d-26,b,x+26,b,O);
   }
  });
  return [s+text(W/2,23,'Forward evaluation →',B,12,650),['Begin with ∂L/∂L = 1','Multiply by the prediction error','Multiply by the output weight 2','Multiply by 1 − tanh²(w)'][k]];
 });
 add(9,2,'Descend a narrow quadratic valley','Follow gradient descent on (x² + λy²)/2 from (1, 1). The ellipses are equal-loss contours. At αλ = 2 the steep component stops shrinking.',['Loss contours','Iteration path','Last point'],[['Curvature λ',1,20,1,12],['Learning rate α',.01,.12,.005,.105]],(k,a)=>{
  const m=max(1.2,abs(1-a*k)**10*1.1);
  return [plane(-1.35*m,1.35*m,-m,m,'Shallow coordinate x','Steep coordinate y',({X,Y,unit})=>{
   const pts=range(0,10,10).map(i=>[X((1-a)**i),Y((1-a*k)**i)]);
   return [.26,.54,.85,1.15].map(t=>ellipse(X(0),Y(0),t*m*unit,t*m*unit/sqrt(k),0,T)).join('')+path(pts,B,2)+pts.map((p,i)=>dot(...p,i===10?O:B,i===10?6:3)).join('');
  }),'After 10 steps   ·   x = '+f((1-a)**10,3)+'   ·   y = '+num((1-a*k)**10)];
 });
 add(9,3,'See what momentum remembers','The gradient alternates between two values. Larger momentum smooths the oscillation but takes longer to build up. The velocity uses the unnormalised recurrence in this section.',['Gradient','Velocity'],[['Momentum β',0,.95,.05,.8],['Alternating amplitude',0,2,.1,1.5]],(b,a)=>{
  const g=range(1,16,15).map(i=>.5+a*(-1)**i),v=[];g.forEach((u,i)=>v.push(u+b*(v[i-1]||0)));
  const h=max(2,Math.ceil(max(...v,...g)));
  return [graph('Update number','Gradient and velocity',[1,16],[-2,h],[],({X,Y})=>[g,v].map((s,i)=>path(s.map((u,j)=>[X(j+1),Y(u)]),palette[i],2.2)+s.map((u,j)=>dot(X(j+1),Y(u),palette[i],3.8)).join('')).join(''),[1,4,8,12,16]),'Final velocity = '+f(v[15],3)+'   ·   Mean input gradient = 0.50'];
 });
 add(9,6,'A wave that hides between samples','The violet curve adds a high-frequency sine to the true signal. At eight equally spaced intervals the extra sine vanishes at every training point. Add samples to expose the difference.',['True signal','Candidate','Training samples'],[['Sample intervals',8,20,1,8],['Extra amplitude',0,.9,.05,.55]],(n,a)=>{
  const fn=x=>sin(2*PI*x),other=x=>fn(x)+a*sin(8*PI*x),xs=range(0,1,n);
  return [graph('Input x','Signal',[0,1],[-2,2],[series(fn),series(other,B,'6 3',240)],({X,Y})=>xs.map(x=>dot(X(x),Y(fn(x)),O,5)).join('')), 'Sample RMS error = '+f(sqrt(sum(xs.map(x=>(fn(x)-other(x))**2))/xs.length),3)+'   ·   Continuous RMS error = '+f(a/sqrt(2),3)];
 });


 // Part IV · Learning fields
 add(10,2,'Differentiate a neuron in space','For c = tanh(bx), steepening the neuron increases its first derivative linearly and its second derivative quadratically. Compare the curves on a shared vertical scale.',['Concentration','First derivative','Second derivative'],[['Input weight b',.5,4,.1,1.3]],b=>{
  const h=x=>tanh(b*x),d=x=>b*(1-h(x)**2),dd=x=>-2*b*h(x)*d(x),top=max(1.1,b*1.1,.85*b*b);
  return [graph('Position x','Value and derivatives',[-2,2],[-top,top],[series(h),series(d,B,'6 4'),series(dd,O)]),'At x = 0   ·   c = 0   ·   Slope = '+f(b)+'   ·   Curvature = 0'];
 });
 add(10,4,'Can the collocation points see the source?','A fixed sequence of uniform samples covers the 2 × 1 domain. The ring marks one source width. Widen it or add points and compare the actual count with its expectation.',['Within one width','Outside','Source centre'],[['Points',100,2000,100,1000],['Source width',.01,.12,.005,.03]],(n,s)=>{
  const rng=seed(10),w=min(W-28,(H-36)*2),u=w/2,l=(W-w)/2,t=(H-u)/2;
  let art=box(l,t,w,u,'#eef0ea',3,rule),hits=0,inside='';
  for(let i=0;i<n;i++){
   const x=rng.rand()*2,y=rng.rand(),hit=hypot(x-.42,y-.43)<=s;
   if(hit){hits++;inside+=dot(l+u*x,t+u*(1-y),T,2.4,'none')}
   else art+=dot(l+u*x,t+u*(1-y),B+'80',1.25,'none');
  }
  return [art+ellipse(l+u*.42,t+u*.57,u*s,u*s,0,T)+inside+dot(l+u*.42,t+u*.57,O,3)+text(W/2,H-4,'Domain width 2   ·   height 1',G,11),'Inside the disk = '+hits+'   ·   Expected count = '+f(n*PI*s*s/2,2)];
 });
 add(10,6,'Connect the source to the data','Hold the network correction fixed and move the source. In the plain calculation the sensor node has no direct source input. The hybrid row uses a one-dimensional Gaussian response to illustrate the extra path.',['Source parameter','Fixed network','Sensor prediction'],[['Source coordinate',.2,.8,.01,.42],['Fixed correction',-.2,.2,.01,.05]],(x,b)=>{
  const g=exp(-.5*((x-.6)/.15)**2),d=W/3,w=min(140,d-22);
  return [[.31,.77].map((p,i)=>{
   const y=p*H;
   return text(W/2,y-39,i?'Hybrid · analytic response + correction':'Plain · field held fixed',G,12,600)+
    (i?path([[d*.5,y+24],[d*.5,y+36],[2.5*d,y+36],[2.5*d,y+28]],T,2)+arrow(d*2.5,y+36,d*2.5,y+24,T):'')+
    arrow(d*1.5+w/2,y,d*2.5-w/2,y,B)+node(d*.5,y,w,'Location',f(x))+node(d*1.5,y,w,i?'Correction':'Field',f(i?b:.5),B)+node(d*2.5,y,w,'Reading',f(i?g+b:.5,3),O);
  }).join(''),'Direct derivative   ·   Plain 0   ·   Hybrid '+f((.6-x)*g/.15**2,3)];
 });
 add(11,2,'Mix two spatial basis functions','The branch supplies two coefficients. The trunk supplies sine and cosine at each query. The same two weights generate the entire orange field.',['Weighted sine','Weighted cosine','Sum'],[['Coefficient b₁',-1,1,.05,.8],['Coefficient b₂',-1,1,.05,-.4]],(a,b)=>{
  const y=x=>a*sin(2*PI*x),z=x=>b*cos(2*PI*x);
  return [graph('Query position','Basis contributions',[0,1],[-1.5,1.5],[series(y,T,'6 4'),series(z,B,'3 4'),series(x=>y(x)+z(x),O)]), 'Amplitude = '+f(hypot(a,b),3)+'   ·   Value at x = 0.25 is '+f(a)];
 });
 add(11,3,'Multiply a branch row by a trunk column','Select a release and a query. Follow their highlighted entries to the orange output cell. Each pair of numbers contributes one product.',['Branch B','Trunk Tᵀ','Output BTᵀ'],[['Release row',1,3,1,1],['Query column',1,4,1,2]],(i,j)=>{
  const A=[[2,-1],[1,2],[0,3]],D=[[.6,.3,.2,.7],[.2,.4,.5,.1]],C=A.map(row=>D[0].map((v,k)=>row[0]*v+row[1]*D[1][k]));
  const cw=min((W-60)/10,48),ch=min(42,H/6),start=(W-10*cw-48)/2;
  let s='';
  [A,D,C].forEach((M,k)=>{
   const l=start+[0,2*cw+24,6*cw+48][k],t=H*.49-ch*M.length/2;
   s+=text(l+cw*M[0].length/2,30,['B','Tᵀ','BTᵀ'][k],palette[k],15,700);
   if(k)s+=text(l-12,H*.49+5,k===1?'×':'=',N,15,650);
   M.forEach((row,r)=>row.forEach((v,c)=>{
    const on=[r===i-1,c===j-1,r===i-1&&c===j-1][k];
    s+=box(l+c*cw,t+r*ch,cw-2,ch-2,on?palette[k]:'#eef0ea',3)+text(l+(c+.5)*cw-1,t+(r+.5)*ch+3,num(v),on?(k===2?'#16202b':white):N,tiny?10:13,on?700:500);
   }));
  });
  const a=A[i-1],b=D.map(row=>row[j-1]);
  return [s+text(W/2,H-20,'3 × 2     times     2 × 4     gives     3 × 4',G,12),a[0]+' × '+b[0]+' + ('+a[1]+') × '+b[1]+' = '+f(C[i-1][j-1])];
 });
 add(11,4,'How many modes resolve a moving peak?','Shift a Gaussian peak across a periodic domain. The dashed curve keeps only the first few Fourier harmonics. This is a toy basis, separate from the measured POD results.',['Target peak','Truncated series'],[['Peak position',.05,.95,.01,.34],['Harmonics',1,18,1,4]],(m,n)=>{
  const modes=Array.from({length:n},(_,i)=>i+1),s=.04;
  const g=x=>sum([-1,0,1].map(k=>exp(-.5*((x-m+k)/s)**2)));
  const approx=x=>sqrt(2*PI)*s*(1+2*sum(modes.map(k=>exp(-2*(PI*s*k)**2)*cos(2*PI*k*(x-m)))));
  return [graph('Periodic coordinate','Peak height',[0,1],[-.25,1.1],[series(g,T,'',200),series(approx,B,'6 3',200)],undefined,undefined,[-.25,0,.5,1]),'Height at the true peak = '+f(approx(m),4)+'   ·   Target ≈ 1'];
 });
 add(12,2,'Separate two reconstruction errors','The horizontal axis is the retained basis. Slide the coefficient until the horizontal error vanishes. The perpendicular component remains.',['Omitted direction','Coefficient error','Total error'],[['Predicted coefficient',.25,3.75,.05,.9],['Omitted component',0,2,.05,1.2]],(a,b)=>{
  const d=abs(a-2);
  return [plane(0,4,-.3,2.4,'Retained basis direction','Omitted basis direction',({X,Y})=>line(X(2),Y(0),X(2),Y(b),T,4)+line(X(a),Y(0),X(2),Y(0),B,4)+line(X(a),Y(0),X(2),Y(b),O,2.5,'5 4')+corner(X(a),Y(0),X(2),Y(0),X(2),Y(b))+dot(X(a),Y(0),B)+dot(X(2),Y(b),O)+text(X(2),Y(b)-11,'Target field',N,12,600,'middle',halo)), 'Squared error = '+f(b*b,3)+' + '+f(d*d,3)+' = '+f(b*b+d*d,3)];
 });
 add(12,4,'Condition a Gaussian process','One exact observation is held at x = 0.4. The shaded band spans two posterior standard deviations. Increase the Matérn length scale to extend the influence of that observation.',['Conditional mean','±2 standard deviations','Observation'],[['Length scale',.05,.7,.01,.18],['Observed value',-1.5,1.5,.1,1.2]],(l,y)=>{
  const k=x=>{const r=sqrt(5)*abs(x-.4)/l;return (1+r+r*r/3)*exp(-r)},m=x=>k(x)*y,s=x=>sqrt(max(0,1-k(x)**2));
  return [graph('Source coordinate','Response at one sensor',[0,1],[-2.6,2.6],[series(m)],({X,Y})=>dot(X(.4),Y(y),O,6),undefined,[-2,-1,0,1,2],a=>ribbon(a,0,1,x=>m(x)-2*s(x),x=>m(x)+2*s(x),B)),'At x = 0.8   ·   Mean '+f(m(.8),3)+'   ·   Standard deviation '+f(s(.8),3)];
 });
 add(12,6,'Filter the spatial frequencies','A signal contains one, three and seven cycles. Set the largest retained frequency and see what a truncated spectral layer can pass before nonlinear mixing.',['Input','Filtered output'],[['Highest mode',0,8,1,3],['High-mode amplitude',0,1,.05,.6]],(n,a)=>{
  const v=x=>[sin(2*PI*x),.5*cos(6*PI*x),a*sin(14*PI*x)],fn=(x,n)=>sum(v(x).filter((_,i)=>[1,3,7][i]<=n));
  return [graph('Grid coordinate','Signal',[0,1],[-2.6,2.6],[series(x=>fn(x,7),T,'',240),series(x=>fn(x,n),B,'6 4',240)],undefined,undefined,[-2,-1,0,1,2]), 'Retained energy = '+f(100*((n>=1?1:0)+(n>=3 ? .25 : 0)+(n>=7?a*a:0))/(1.25+a*a),1)+'%'];
 });


 // Part V · Inversion, uncertainty and experimental design
 add(13,2,'Scale errors by the strongest sensor','The same absolute prediction error affects each station in this example. Raise the release rate to see how a larger peak changes the normalised error.',['Clean response','Approximation'],[['Emission rate',.5,2,.05,1.25],['Absolute error',0,.1,.005,.04]],(q,e)=>{
  const v=plots.readings(.42,.43,q);
  return [graph('Sensor number','Response',[.5,8.5],[0,5],[],({X,Y})=>v.map((a,i)=>box(X(i+1)-W*.04,Y(a),W*.038,Y(0)-Y(a),T,2)+box(X(i+1),Y(a+e),W*.038,Y(0)-Y(a+e),B,2)).join(''),range(1,8,7)), 'Peak = '+f(max(...v),3)+'   ·   Relative RMS error = '+f(100*e/max(...v),2)+'%'];
 });
 add(13,3,'Broaden a likelihood without moving its peak','Compare two Gaussian likelihoods for a single normally distributed reading centred at 1. Both are divided by their own peak so you can compare widths.',['Sensor noise only','Noise and model error'],[['Sensor noise',.02,.2,.01,.08],['Model error',0,.3,.01,.15]],(s,m)=>{
  const v=hypot(s,m),fn=(x,k)=>exp(-.5*((x-1)/k)**2);
  return [graph('Predicted reading','Relative likelihood',[0,2],[0,1.05],[series(x=>fn(x,s),T,'',240),series(x=>fn(x,v),B,'6 4',240)],undefined,undefined,[0,.25,.5,.75,1]), 'Width multiplier = '+f(v/s)+'   ·   Both peaks stay at 1'];
 });
 add(13,4,'Map an unconstrained step into the box','Move the search variable towards an edge. A fixed horizontal step produces a much smaller physical movement near either bound.',['Position','Local derivative','Selected input'],[['Unconstrained u',-6,6,.1,1.1]],u=>{
  const p=x=>1/(1+exp(-x)),fn=x=>.2+.6*p(x),d=x=>.6*p(x)*(1-p(x));
  return [graph('Search variable u','Position and derivative',[-6,6],[0,.8],[series(fn),series(d,B,'6 3')],({X,Y,l,r,b})=>line(l,Y(.2),r,Y(.2),G,1,'4 4')+line(X(u),b,X(u),Y(fn(u)),O,1.5)+dot(X(u),Y(fn(u)),O)+dot(X(u),Y(d(u)),O)), 'x₀ = '+f(fn(u),4)+'   ·   dx₀/du = '+f(d(u),4)];
 });
 add(14,2,'Resolve a location error along the wind','Drag the estimate. The two legs of the triangle change, but their squared lengths always add to the squared position error. Wind angle is 10°.',['Along wind','Crosswind','Estimate'],[['Δx',-.06,.06,.001,.04],['Δy',-.06,.06,.001,.045]],(x,y)=>{
  const c=cos(10*rad),s=sin(10*rad),a=x*c+y*s,b=y*c-x*s;
  return [plane(-.08,.08,-.08,.08,'Horizontal error','Vertical error',({X,Y,x:px,y:py})=>line(X(-.08),Y(-.08*s/c),X(.08),Y(.08*s/c),G,1,'4 4')+line(X(0),Y(0),X(x),Y(y),O,2,'5 4')+line(X(0),Y(0),X(a*c),Y(a*s),T,4)+line(X(a*c),Y(a*s),X(x),Y(y),B,4)+dot(X(0),Y(0),N)+corner(X(0),Y(0),X(a*c),Y(a*s),X(x),Y(y))+grab(X(x),Y(y),(u,v)=>[px(u),py(v)])), 'Along '+f(a,4)+'   ·   Across '+f(b,4)+'   ·   Distance '+f(hypot(a,b),4)];
 });
 add(14,5,'When does approximation error show?','Select one of the four noise levels in the 50-case study. The curves connect reported medians only. Compare the plume with the response table at each marker.',['Response table','Plume','DeepONet'],[['Noise setting',1,4,1,1]],j=>{
  const x=[1,2,5,10],data=[[.008,.017,.04,.077],[.016,.024,.048,.085],[.01,.017,.042,.078]];
  return [graph('Noise (%)','Median location error',[0,11],[0,.09],[],({X,Y,t,b})=>line(X(x[j-1]),t,X(x[j-1]),b,N,1.2,'3 4')+data.map((v,k)=>path(x.map((a,i)=>[X(a),Y(v[i])]),palette[k],2.3,'none',['','5 3','2 3'][k])+v.map((a,i)=>dot(X(x[i]),Y(a),palette[k],(i===j-1?8:5)-k*1.3)).join('')).join(''),x,[0,.02,.04,.06,.08]), 'Noise '+x[j-1]+'%   ·   Plume / table error = '+f(data[1][j-1]/data[0][j-1])+'×'];
 });
 add(14,6,'Find the break-even point','Include setup cost and increase the workload. These timing models use the forward-built table with local refinement and the surrogate with MAP and Laplace.',['Table','DeepONet','Workload'],[['Cases',0,1200,1,611]],n=>{
  const a=x=>15.6+.177*x,b=x=>81+.0699*x;
  return [graph('Number of cases','Estimated total seconds',[0,1200],[0,240],[series(a),series(b,B,'6 4')],({X,Y,t,b:bottom})=>line(X(n),t,X(n),bottom,O,1.5)+dot(X(n),Y(a(n)),T,6)+dot(X(n),Y(b(n)),B,4)), 'Table '+f(a(n),1)+' s   ·   DeepONet '+f(b(n),1)+' s   ·   Difference '+f(abs(a(n)-b(n)),2)+' s'];
 });
 add(15,3,'Split a discrepancy into bias and residual','Rotate a fixed error vector relative to the sensitivity direction. A parallel discrepancy is absorbed by the fit, even when the reported residual is tiny.',['Absorbed','Residual','Discrepancy'],[['Angle from sensitivity (°)',0,180,1,30]],a=>{
  const u=1/sqrt(5),v=2*u,t=cos(a*rad),x=u*t-v*sin(a*rad),y=v*t+u*sin(a*rad);
  return [plane(-1.25,1.25,-1.15,1.15,'Reading 1 error','Reading 2 error',({X,Y})=>line(X(-.55),Y(-1.1),X(.55),Y(1.1),G,1.5,'4 4')+line(X(0),Y(0),X(t*u),Y(t*v),T,5)+line(X(t*u),Y(t*v),X(x),Y(y),B,4)+arrow(X(0),Y(0),X(x),Y(y),O,2.4)+dot(X(x),Y(y),O)), 'Bias for J = (1, 2) is '+f(t*u,3)+'   ·   Residual length = '+f(sin(a*rad),3)];
 });
 add(15,4,'A small wind error, a growing shift','Two ideal centrelines start at the same release. The gap is measured at a fixed horizontal distance. Compare the small-angle estimate with the tangent.',['Assumed direction','True direction','Sideways gap'],[['Angle error (°)',-15,15,1,5],['Distance',.2,2,.1,1]],(a,d)=>{
  const slope=Math.tan(a*rad);
  return [graph('Horizontal distance','Crosswind offset',[0,2],[-.6,.6],[series(()=>0),series(x=>slope*x,B,'6 4')],({X,Y})=>line(X(d),Y(0),X(d),Y(d*slope),O,4)+dot(X(d),Y(d*slope),O)), 'Exact shift = '+f(d*slope,4)+'   ·   Small-angle estimate = '+f(d*a*rad,4)];
 });
 add(15,6,'Average over weather uncertainty','Two possible winds give different location densities. Change their posterior weights. A single fitted location can conceal two distinct peaks.',['Wind A contribution','Wind B contribution','Marginal density'],[['Weight of A (%)',0,100,1,60],['Separation',0,.3,.01,.2]],(p,d)=>{
  const a=x=>p/100*normal(x,.5-d/2,.055),b=x=>(1-p/100)*normal(x,.5+d/2,.055);
  return [graph('Source coordinate','Probability density',[.2,.8],[0,8],[series(a,T,'5 4'),series(b,B,'5 4'),series(x=>a(x)+b(x),O)]), 'Marginal mean = '+f(.5+d*(.5-p/100),3)+'   ·   Standard deviation = '+f(sqrt(.055**2+d*d*p*(100-p)/10000),3)];
 });


 add(16,3,'Information is the squared area','Rotate the second sensitivity vector. The filled parallelogram collapses for parallel rows. Its area squared is the determinant of JᵀJ for unit noise.',['First row','Second row','Spanned area'],[['Angle (°)',0,180,1,55],['Second length',.2,1.3,.05,1]],(a,b)=>{
  const x=b*cos(a*rad),y=b*sin(a*rad);
  return [plane(-1.5,2.5,-.35,1.65,'First parameter','Second parameter',({X,Y})=>path([[0,0],[1,0],[1+x,y],[x,y]].map(([u,v])=>[X(u),Y(v)]),O,1.5,O+'22','5 3')+arrow(X(0),Y(0),X(1),Y(0),T,3)+arrow(X(0),Y(0),X(x),Y(y),B,3)+dot(X(0),Y(0),N)), 'Area = '+f(y,3)+'   ·   det(JᵀJ) = '+f(y*y,3)];
 });
 add(16,5,'Condition or integrate out the weather?','The tilted ellipse is a unit contour of joint precision with A = 9 and C = 4. Compare the slice at weather zero with the entire horizontal projection.',['Known weather','Joint contour','Integrated weather'],[['Coupling B',-5.5,5.5,.1,4]],b=>{
  const s=1/sqrt(9-b*b/4);
  return [plane(-1.12,1.12,-1.5,1.5,'Source displacement','Weather displacement',({X,Y})=>{
   const pts=range(0,2*PI,160).map(a=>{const x=s*cos(a);return [X(x),Y(.5*sin(a)-b*x/4)]});
   return path(pts,B,2.3,B+'15')+line(X(-1/3),Y(0),X(1/3),Y(0),T,5)+line(X(-s),Y(-1.37),X(s),Y(-1.37),O,4)+[-s,s].map(x=>line(X(x),Y(-1.37),X(x),Y(-b*x/4),O,1.3,'4 4')).join('');
  }), 'Known σ = 0.333   ·   Marginal σ = '+f(s,3)+'   ·   Precision = '+f(9-b*b/4)];
 });
 add(16,6,'Use two lines to infer a direction','Keep the centre measurement error fixed and move the second sensor line. Short baselines amplify the same offset into a larger direction error.',['True centreline','Fitted line','Measured centres'],[['Line separation',.1,1,.05,.6],['Second centre error',-.06,.06,.005,.03]],(d,e)=>{
  const s=Math.tan(10*rad),m=s+e/d;
  return [graph('Distance from first line','Centre displacement',[0,1.1],[-.5,.8],[series(x=>s*x),series(x=>m*x,B,'6 4')],({X,Y,t,b})=>[0,d].map(x=>line(X(x),t,X(x),b,O,1.5)+dot(X(x),Y(m*x),O,6)).join(''),[0,.25,.5,.75,1],[-.4,0,.4,.8]), 'True angle = 10°   ·   Recovered angle = '+f(Math.atan(m)/rad,2)+'°'];
 });
 add(17,1,'Sample a plume on five arcs','Plan view of the Prairie Grass layout. Colour shows an illustrative angular profile, normalised within each arc. Rotate the wind to see which samplers intercept the centreline.',['Strong signal','Wind','Release'],[['Wind direction (°)',-60,60,1,15],['Angular spread (°)',2,25,1,10]],(a,s)=>{
  const r=min((W-45)/2,H-50),x=W/2,y=H-22;
  let art='';
  [50,100,200,400,800].forEach((radius,k)=>{
   const d=radius*r/800;
   for(let j=-90;j<=90;j+=k===4?1:2){
    const v=exp(-.5*((j-a)/s)**2);
    art+=dot(x+d*sin(j*rad),y-d*cos(j*rad),v>.5?T:'#c3c9ce',(.9+v*.85)*(.55+.55*d/r),'none');
   }
  });
  return [art+arrow(x,y,x+r*sin(a*rad),y-r*cos(a*rad),B,2)+dot(x,y,O,6)+text(W/2,16,'Radii 50, 100, 200, 400 and 800 m',G,12,600),'545 sites   ·   Wind angle measured from the upward axis'];
 });
 add(17,3,'Compare horizontal and vertical spreading','Follow the neutral-stability curves downwind. Enter the angular standard deviation in degrees. The equation uses radians.',['Horizontal width','Vertical width'],[['Distance (m)',50,800,10,100],['Wind spread (°)',8,12,.1,10]],(d,s)=>{
  const h=x=>x*s*rad/sqrt(1+.0001*x),v=x=>.06*x/sqrt(1+.0015*x);
  return [graph('Distance downwind (m)','Width (m)',[0,800],[0,170],[series(h),series(v,B,'5 4')],({X,Y,t,b})=>line(X(d),t,X(d),b,G,1,'4 4')+dot(X(d),Y(h(d)),T)+dot(X(d),Y(v(d)),B),undefined,[0,40,80,120,160]),'σᵧ = '+f(h(d))+' m   ·   σ_z = '+f(v(d))+' m'];
 });
 add(17,5,'How much influence does an outlier have?','Compare the derivative of each loss with respect to the standardised residual. The Student derivative eventually shrinks, giving distant outliers less leverage.',['Gaussian','Student'],[['Standardised residual',-6,6,.1,5],['Degrees of freedom',1,20,1,2]],(z,n)=>{
  const g=x=>(n+1)*x/(n+x*x);
  return [graph('Standardised residual','Loss derivative',[-6,6],[-6,6],[series(x=>x),series(g,B,'6 3')],({X,Y})=>line(X(z),Y(z),X(z),Y(g(z)),G,1.5,'4 4')+dot(X(z),Y(z),T,6)+dot(X(z),Y(g(z)),B)),'Gaussian = '+f(z,3)+'   ·   Student = '+f(g(z),3)];
 });
 add(18,2,'Choose a point under squared loss','Two possible source coordinates are 0.2 and 0.8. The minimum of the risk curve sits at the mean. The most probable cell can lie elsewhere.',['Expected squared loss','Mean','Most probable cell'],[['Probability at 0.2 (%)',0,100,1,60]],v=>{
  const p=v/100,mean=.8-.6*p,risk=x=>p*(x-.2)**2+(1-p)*(x-.8)**2;
  return [graph('Announced coordinate','Expected squared loss',[0,1],[0,.66],[series(risk)],({X,Y})=>(p===.5?[.2,.8]:[p>.5 ? .2 : .8]).map(x=>dot(X(x),Y(risk(x)),O,8)).join('')+dot(X(mean),Y(risk(mean)),B,5),undefined,[0,.2,.4,.6]),'Mean = '+f(mean,3)+'   ·   MAP = '+(p===.5?'tie':p>.5?'0.2':'0.8')+'   ·   Minimum risk = '+f(risk(mean),4)];
 });
 add(18,3,'Stack a grid one dimension at a time','Each tile represents a complete two-dimensional position grid. Adding a third parameter with n values requires n such tiles. Higher dimensions repeat this multiplication.',['One position grid','Additional slices'],[['Values per axis',2,14,1,7],['Dimensions',2,6,1,3]],(n,d)=>{
  const count=d===2?1:n,w=min(W*.59,H*.68),dx=min(W*.27,140)/n,dy=H*.21/n;
  let art='';
  for(let i=count-1;i>=0;i--){
   const l=(W-w-(count-1)*dx)/2+i*dx,t=(H-w+(count-1)*dy)/2-i*dy;
   art+=box(l,t,w,w,i?'#e5e2f3':'#dce9f8',1,i?B:T);
   for(let j=1;j<n;j++)art+=line(l+j*w/n,t,l+j*w/n,t+w,i?'#c5bfe4':'#b5d1f3')+line(l,t+j*w/n,l+w,t+j*w/n,i?'#c5bfe4':'#b5d1f3');
  }
  return [art+text(W/2,H-5,d<=3?'All slices shown':(n**(d-3)).toLocaleString('en-US')+' copies of this stack',G,12,600),(n**d).toLocaleString('en-US')+' cells   ·   '+(8*n**d).toLocaleString('en-US')+' bytes at 8 bytes per cell'];
 });
 add(18,6,'Recover the release from two profiles','Keep the first width fixed and perturb the second variance. The same small change in the violet curve moves both the inferred source and diffusivity.',['Line at x = 1','Line at x = 1.6'],[['Second variance',.0429,.0549,.0001,.0489]],v=>{
  const k=(v-.0249)/1.2,x=1-.024/(2*k);
  return [graph('Crosswind coordinate','Concentration',[0,1],[0,4],[series(y=>1.5*normal(y,.4,sqrt(.0249))),series(y=>1.5*normal(y,.4,sqrt(v)),B,'6 4')]),'Recovered K = '+f(k,4)+'   ·   x₀ = '+f(x,4)+'   ·   q = 1.50'];
 });


 // One worked substitution for each figure. @0 and @1 share the sliders'
 // displayed precision. Only the first two delimiters separate fields.
 const calculations=String.raw`
1.1|(\Delta x,\Delta y)=@1\big(\cos @0^\circ,\sin @0^\circ\big)|With $U=1$, the length of the path equals the travel time. The two projections form the legs of a right triangle, so their squares add to $(@1)^2$.
1.2|c_i=@1\,g_i(0.42,@0)|Here $g_i$ is the reading for a unit release. Changing the rate multiplies every bar by the same factor. Changing $y_0$ changes the ratios between the bars.
1.3|r_i=d_i-@1\,g_i(@0,0.43)|The orange lengths are $|r_i|$. Squaring and summing prevents opposite signs from cancelling. Set $x_0=0.42$ and $q=1.25$ to make every segment vanish.
2.1|M(1)=10+(@0+2-@1)\times1|The time interval is one second. Each incoming unit and each unit created inside must either leave or raise the amount stored.
2.2|J_x=@1\,(1)-0.02\,(@0)|Diffusion points towards lower concentration. The two terms cancel when $\partial_x c=u\,c/K$. A negative total means transport to the left.
2.3|S(r)=\frac{e^{-r^2/(2\cdot @0^2)}}{2\pi\cdot @0^2}|A thin annulus has area $2\pi r\,dr$, so its mass is approximately $2\pi rS(r)\,dr$. The ring profile peaks at $r=\sigma$ even though the density peaks at zero.
3.1|\eta=0.17\cos @0^\circ-0.58\sin @0^\circ|Project the displacement onto the crosswind unit vector $(-\sin\alpha,\cos\alpha)$. At about $16.3^\circ$ the sensor lies on the centreline.
3.2|s^2=0.03^2+2\cdot @1\cdot @0|Variance grows linearly with time. The peak is $1/(s\sqrt{2\pi})$, so doubling the width halves the peak and preserves the total area.
3.3|c(z)=\phi_{@1}(z-@0)+\phi_{@1}(z+@0)|Here $\phi_s$ is a centred normal density of width $s$. Exchanging $z$ with $-z$ swaps the terms. This symmetry forces $c'(0)=0$ and eliminates diffusive flux through the ground.
4.1|D_h=\frac{\sin(@0+@1)-\sin(@0-@1)}{2\cdot @1}|The sine addition rule gives $D_h=\cos(x)\sin(h)/h$. Since $\sin(h)/h=1-h^2/6+\cdots$, halving a small spacing reduces the leading error by a factor of four.
4.2|w_{W,E}=\tfrac14\pm\frac{@0\cos @1^\circ}{8\cdot0.02}|Use sine for the south and north weights. The plus signs weight the upwind neighbours more. A negative weight means a weighted average can overshoot the range of its inputs.
4.3|\begin{aligned}c={}&(1-@1)(1+2\cdot @0)\\&+@1(5+2\cdot @0)\end{aligned}|The bottom edge value is $1+2a$ and the top edge value is $5+2a$. Blend them with weights $1-b$ and $b$. At the centre the four corner contributions have equal weights.
5.1|\frac{L(r)}{L(0)}=\exp\!\left[-\frac12\left(\frac{@0}{@1}\right)^2\right]|Only the error measured in noise units matters here. An error of either sign with magnitude $2\sigma$ has relative likelihood $e^{-2}\approx0.135$.
5.2|\hat q=\frac{1\cdot @0+2\cdot @1}{1^2+2^2}|At the nearest point, the residual is perpendicular to $(1,2)$. Check that $(@0-\hat q)+2(@1-2\hat q)=0$.
5.3|\Phi=\frac{\lVert\mathbf d-\hat q\mathbf g\rVert^2}{2\,(@0\,d_{\max}/100)^2}|For every cell, project the data onto its unit response, then clip the rate to $[0.5,2]$. Here the data come from $x_0=@1$. The colour scale stretches low weights to make the valley visible.
6.1|w(q)=\exp\!\left[-\frac{(q-@0)^2}{2\cdot @1^2}\right]|Outside the box the posterior weight is zero. Inside it, divide $\int_{0.5}^2 q\,w(q)\,dq$ by $\int_{0.5}^2 w(q)\,dq$ to find the mean. The graph estimates both integrals with trapezoids.
6.2|\begin{aligned}y&=x+@1\,Z\\\log a&=\min\{0,(x^2-y^2)/2\}\end{aligned}|Draw $Z$ from a standard normal. Accept if $\log U$ is below $\log a$ for a uniform $U$ on $(0,1)$. The same random draws are reused so you can retrace step $@0$.
6.3|I_i=[z_i-@0,\ z_i+@0]|An interval covers zero precisely when $|z_i|\le @0$. The observed fraction comes from 30 simulations, so it need not equal the long-run Gaussian coverage.
7.1|x_{\rm new}=@0+\frac{1-@0^2}{2\cdot @0}|The tangent has slope $2x$. Dividing the prediction error by this slope gives the horizontal step. At a small starting value the tangent is shallow and the step can overshoot.
7.2|x_0=0.23+0.06(@0-1)|Read the selected column as $\mathbf g_{@0}$. For a release of rate $q$, multiply each of its eight entries by $q$. This example uses the plume approximation.
7.3|P(B)=\frac{4+2\cdot @0}{9+4+2\cdot @0}|Assume equal cell areas and a uniform prior. The largest single weight stays at A. Once both outer cells in row B exceed 2.5, their row takes more than half of the total mass.
8.1|\begin{aligned}y={}&\tfrac12\tanh(@0(x+0.4))\\&-\tfrac12\tanh(@0(x-(@1)))\end{aligned}|The two transitions sit at $-0.4$ and $@1$. Between them the neurons can have opposite signs. Outside, both approach the same value and cancel.
8.2|\begin{aligned}\hat y={}&(@1)\tanh(2\cdot(@0))\\&+0.5\tanh(-(@0))\end{aligned}|Evaluate each hidden neuron separately. Multiply by its outgoing weight, then sum the two contributions. Setting the upper weight to zero isolates the lower path.
8.3|\begin{aligned}h&=\tanh(@0)\\\frac{\partial L}{\partial w}&=(2h-1)\,2(1-h^2)\end{aligned}|Start with $1$ at the loss. Moving left multiplies by the residual, then the output weight, then the slope of the hidden activation. Near saturation that last slope becomes small.
9.1|\begin{aligned}x_k&=(1-@1)^k\\y_k&=(1-@1\cdot @0)^k\end{aligned}|A negative multiplier flips the sign at each step. A magnitude greater than one makes the oscillation grow. Both axes rescale together to keep the full trajectory visible.
9.2|v_t=@0\,v_{t-1}+0.5+@1(-1)^t|Start from $v_0=0$. Repeated substitution gives a weighted sum of earlier gradients. The constant component accumulates while alternating contributions partly cancel.
9.3|\delta_i=@1\sin\!\left(8\pi i/@0\right)|The discrepancy is sampled at $x_i=i/@0$. With eight intervals each sine is zero. Integrating the squared discrepancy over the whole domain gives $@1^2/2$.
10.1|c''=-2\cdot @0^2\,c(1-c^2)|For this single neuron $c=\tanh(@0x)$. The first derivative is $@0(1-c^2)$. Differentiating a second time introduces another factor of the input weight.
10.2|\mathbb E[N_{\rm hit}]=@0\,\frac{\pi\cdot @1^2}{2}|Each sample lands in the disk with probability equal to its area divided by the domain area. Halving the width requires four times as many samples to preserve the expected count.
10.3|G=\exp\!\left[-\frac{(@0-0.6)^2}{2\cdot0.15^2}\right]|The hybrid output is $G+(@1)$. Differentiating with respect to the source location gives $(0.6-@0)G/0.15^2$. The fixed correction disappears from this derivative.
11.1|c(x)=(@0)\sin(2\pi x)+(@1)\cos(2\pi x)|At $x=0$ the sine vanishes. At $x=1/4$ the cosine vanishes. These two positions reveal the individual branch coefficients in the combined field.
11.2|C_{@0,@1}=B_{@0,1}T_{@1,1}+B_{@0,2}T_{@1,2}|The highlighted column belongs to the transpose, so its entries come from row $@1$ of $T$. Pair the entries by basis index and add their products.
11.3|c_{@1}(x)=a_0+2\sum_{k=1}^{@1}a_k\cos(2\pi k(x-@0))|For width $s=0.04$ the Fourier weights are $a_k=s\sqrt{2\pi}\exp(-2\pi^2s^2k^2)$. Moving the centre changes the phase but leaves the weights unchanged.
12.1|\lVert e\rVert^2=@1^2+(2-@0)^2|The target has retained coefficient 2. Because the omitted direction is perpendicular to the retained one, there is no cross term. Even an exact coefficient leaves the omitted component.
12.2|\begin{aligned}m(x)&=(@1)k(x,0.4)\\s^2(x)&=1-k(x,0.4)^2\end{aligned}|This example uses a zero prior mean, unit variance and a Matérn kernel of length $@0$. At the observation the correlation is one, forcing the band to close. Changing only the observed value leaves the width unchanged.
12.3|E_{\rm all}=\tfrac12\left(1+0.5^2+@1^2\right)|Orthogonality makes the frequency energies add. Keep terms for frequencies no higher than $@0$, divide their sum by the total, then multiply by 100 for the percentage.
13.1|e_{\rm rel}=\frac{@1}{@0\max_i g_i}|All eight errors have equal magnitude, so the RMS equals one error. The peak scales with the release rate, making a fixed absolute error relatively smaller for a stronger release.
13.2|\sigma_{\rm eff}=\sqrt{@0^2+@1^2}|Independent, zero-mean Gaussian errors contribute additive variances. The extra variance softens the penalty away from the peak. It cannot remove a systematic bias.
13.3|p=\frac{1}{1+e^{-(@0)}},\quad x_0=0.2+0.6p|The derivative is $0.6p(1-p)$. It is largest at $p=1/2$ and shrinks towards either bound. Try moving $u$ by one near zero and again near five.
14.1|e_\parallel=(@0)\cos10^\circ+(@1)\sin10^\circ|Rotate the error vector by $-10^\circ$. The perpendicular component is $(@1)\cos10^\circ-(@0)\sin10^\circ$. Squaring and adding cancels the mixed terms.
14.2|R_j=\frac{\mathrm{median}(e_{\rm plume})_j}{\mathrm{median}(e_{\rm table})_j},\quad j=@0|The settings correspond to 1, 2, 5 and 10 percent noise. A ratio near one means the two typical errors are similar. The paired cases can still differ individually.
14.3|T_{\rm table}-T_{\rm net}=-65.4+0.1071\cdot @0|In seconds, the table saves 65.4 up front and spends 0.1071 more per case. The first integer workload at which the network wins is $\lceil65.4/0.1071\rceil=611$.
15.1|\Delta q=\frac{\cos @0^\circ}{\sqrt5}|Project the unit discrepancy onto the sensitivity direction, then divide by the sensitivity length $\sqrt5$. At zero degrees the residual vanishes even though the recovered parameter is biased.
15.2|\Delta y=@1\tan(@0^\circ)|The small-angle approximation uses $@1\cdot(@0)\pi/180$. The degree-to-radian conversion is essential. Both estimates grow linearly with distance.
15.3|\bar x=0.5+@1\left(0.5-\frac{@0}{100}\right)|The mean weights the two centres by their probabilities. For weight $p=@0/100$, the variance is $0.055^2+p(1-p)\cdot @1^2$. The second term measures uncertainty between winds.
16.1|\det(J^\top J)=\left(@1\sin @0^\circ\right)^2|The base has length one and the height is the perpendicular component of the second row. Parallel measurements add no independent direction, however long the second vector becomes.
16.2|A_{\rm eff}=9-\frac{(@0)^2}{4}|Completing the square in the weather variable removes $B^2/C$ from the source precision. In this Gaussian example the marginal standard deviation is $1/\sqrt{A_{\rm eff}}$.
16.3|\hat m=\tan10^\circ+\frac{@1}{@0}|Compute the direction as $\arctan\hat m$. Doubling the line separation halves the slope error because the same displacement is divided by a longer baseline.
17.1|w(\theta)=\exp\!\left[-\tfrac12\left(\frac{\theta-(@0)}{@1}\right)^2\right]|Angles here are in degrees. This illustrative signal exceeds half its peak within $\sqrt{2\ln2}\cdot @1^\circ$ of the wind. Four arcs have 91 positions each and the outer arc has 181.
17.2|\sigma_y=\frac{(@1\pi/180)\cdot @0}{\sqrt{1+10^{-4}\cdot @0}}|Compare this with $\sigma_z=0.06\cdot @0/\sqrt{1+0.0015\cdot @0}$. For the chosen stability class, only the horizontal formula uses the wind spread.
17.3|\ell'_t(z)=\frac{(@1+1)(@0)}{@1+(@0)^2}|For a Gaussian loss the derivative is $z$. In the Student model the denominator grows quadratically with $|z|$, so the slope eventually falls towards zero.
18.1|\begin{aligned}p&=@0/100\\R(a)&=p(a-0.2)^2\\&\quad+(1-p)(a-0.8)^2\end{aligned}|Differentiate with respect to the announced coordinate $a$. The result $2(a-\mathbb E[X])$ vanishes at the mean, even when neither possible location lies there.
18.2|N=@0^{@1},\qquad \mathrm{bytes}=8\cdot @0^{@1}|Each independent axis has $@0$ choices for every existing combination. The memory estimate holds one double-precision value per cell and excludes indexing and other working storage.
18.3|K=\frac{@0-0.0249}{2(1.6-1.0)}|Subtracting the two variances eliminates the initial width and source coordinate. Then $x_0=1-(0.0249-0.03^2)/(2K)$. The area stays at 1.50 for unit wind speed.
 `.trim().split(/\r?\n/);
 for(const line of calculations){
  const [number,tex,...note]=line.split('|');
  const [chapter,k]=number.split('.');
  defs[chapter][k-1].calculation={tex,note:note.join('|')};
 }
 function substitution(d,values){
  const replace=s=>s.replace(/@(\d)/g,(_,i)=>format(values[i],d.controls[i][3]));
  const {tex,note}=d.calculation;
  return '<div class="calc-line">'+math(replace(tex),true)+'</div><div>'+inline(replace(note))+'</div>';
 }

 // Each chart can be resized, dragged and exported independently.
 function graphic(d,values,width,heightLimit=360){
  W=clamp(320,960,Math.round(width));
  tiny=W<480;
  H=tiny?235:Math.round(clamp(235,heightLimit,W*.415));
  uid=d.id;
  pick=null;
  const [art,metric]=d.render(...values);
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" viewBox="0 0 '+W+' '+H+'" font-family="Segoe UI, Arial, sans-serif" role="img" aria-label="'+esc(d.title+' · '+metric)+'"><title>'+esc(d.title)+'</title>'+box(0,0,W,H,white,0)+art+'</svg>';
  return {svg,metric,pick,height:H};
 }
 const colors=d=>d.number==='5.3'?[figureScale[7],figureScale[1],O]:palette;
 const format=(value,step)=>f(value,(String(step).split('.')[1]||'').length);
 function savedFigure(d,values){
  const {svg,metric,height}=graphic(d,values,880);
  const parameters=d.controls.map(([name,,,step],i)=>name+' = '+format(values[i],step)).join('     ·     ');
  const key=d.key.map((label,i)=>{
   const x=26+i*875/d.key.length;
   return dot(x,height+98,colors(d)[i],6,'none')+text(x+13,height+103,label,G,14,600,'start');
  }).join('');
  return '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="'+(height+169)+'" viewBox="0 0 920 '+(height+169)+'" font-family="Segoe UI, Arial, sans-serif">'+
   box(0,0,920,height+169,white,0)+text(22,32,'Figure '+d.number+'   ·   '+d.title,N,21,700,'start')+
   text(22,57,parameters,G,15,500,'start')+'<g transform="translate(20 70)">'+svg+'</g>'+key+
   box(18,height+119,884,38,'#dce9f8')+text(460,height+144,metric,N,16,650)+'</svg>';
 }
 function download(d,values){
  const link=document.createElement('a');
  const url=URL.createObjectURL(new Blob([savedFigure(d,values)],{type:'image/svg+xml;charset=utf-8'}));
  link.href=url;
  link.download='figure-'+d.number+'.svg';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
 }
 function slot(n,step){
  return defs[n].filter(d=>d.step===step).map(d=>'<div class="viz-slot" id="'+d.id+'" tabindex="-1"></div>').join('');
 }
 const expand='M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6';
 const collapse='M4 10h6V4m4 0v6h6M4 14h6v6m4 0v-6h6';
 function button(action,label,path){
  return '<button type="button" class="viz-'+action+'" aria-label="'+label+'" title="'+label+'">'+icon(path)+'</button>';
 }
 function create(d){
  const host=document.getElementById(d.id);
  const knobs=d.controls.map(([name,lo,hi,step,v],i)=>{
   const id=d.id+'-control-'+i;
   return '<div><div class="row"><label for="'+id+'">'+esc(name)+'</label><output for="'+id+'"></output></div>'+
    '<input type="range" id="'+id+'" min="'+lo+'" max="'+hi+'" step="'+step+'" value="'+v+'"></div>';
  }).join('');
  host.innerHTML='<figure class="viz" aria-labelledby="'+d.id+'-title"><figcaption>'+
   '<div class="row"><span class="viz-num">Figure '+d.number+'</span><div class="viz-tools">'+
   button('reset','Reset figure','M3 4v6h6M4 10a8.5 8.5 0 1 1 1 8')+
   button('save','Save figure as SVG','M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6')+
   button('zoom','Expand figure',expand)+'</div></div>'+
   '<strong id="'+d.id+'-title">'+esc(d.title)+'</strong><div class="viz-prompt">'+esc(d.prompt)+'</div></figcaption>'+
   '<div class="viz-canvas"><div class="viz-screen"></div><div class="viz-key">'+
   d.key.map(s=>'<span><i></i>'+esc(s)+'</span>').join('')+
   '</div></div><div class="viz-metric" role="status" aria-atomic="true"></div>'+
   '<div class="viz-knobs">'+knobs+'</div>'+
   '<details class="viz-math"><summary>Show the calculation</summary><div></div></details>'+
   '</figure><dialog class="viz-dialog" aria-label="'+esc(d.title)+'"></dialog>';
  const get=sel=>host.querySelector(sel);
  const keys=host.querySelectorAll('.viz-key i');
  const fig=get('figure'),plot=get('.viz-screen'),metric=get('.viz-metric');
  const inputs=[...fig.querySelectorAll('input')],outputs=fig.querySelectorAll('output');
  const values=()=>inputs.map(input=>input.valueAsNumber);
  const working=get('.viz-math');
  function showMath(){
   if(working.open)working.lastElementChild.innerHTML=substitution(d,values());
  }
  working.ontoggle=()=>{
   working.firstElementChild.textContent=working.open?'Hide the calculation':'Show the calculation';
   showMath();
  };
  let width,drag,heightLimit;
  const limit=()=>dialog.open?360:clamp(235,360,window.innerHeight-490);
  function draw(){
   width=plot.clientWidth;
   heightLimit=limit();
   const next=graphic(d,values(),width,heightLimit);
   plot.innerHTML=figureTheme(next.svg);
   keys.forEach((el,i)=>el.style.background=figureTheme(colors(d)[i]));
   metric.textContent=next.metric;
   drag=next.pick;
   inputs.forEach((el,i)=>{
    el.style.setProperty('--pos',(el.value-el.min)*100/(el.max-el.min)+'%');
    outputs[i].value=format(el.valueAsNumber,el.step);
   });
   showMath();
  }
  inputs.forEach(el=>el.oninput=draw);
  plot.onpointerdown=e=>{
   if(e.target.classList.contains('handle')&&e.isPrimary&&e.button===0){
    plot.setPointerCapture(e.pointerId);
    e.preventDefault();
   }
  };
  plot.onpointermove=e=>{
   if(!drag||!plot.hasPointerCapture(e.pointerId))return;
   const svg=plot.firstElementChild,rect=svg.getBoundingClientRect(),vb=svg.viewBox.baseVal;
   const coords=drag((e.clientX-rect.left)*vb.width/rect.width,(e.clientY-rect.top)*vb.height/rect.height);
   coords.forEach((v,i)=>inputs[i].value=v);
   draw();
  };
  get('.viz-reset').onclick=()=>{
   inputs.forEach(el=>el.value=el.defaultValue);
   draw();
  };
  get('.viz-save').onclick=()=>download(d,values());
  const dialog=get('dialog'),zoom=get('.viz-zoom');
  function labelZoom(open){
   zoom.title=open?'Close expanded figure':'Expand figure';
   zoom.setAttribute('aria-label',zoom.title);
   zoom.innerHTML=icon(open?collapse:expand);
  }
  zoom.onclick=()=>{
   if(dialog.open)return dialog.close();
   host.style.height=host.offsetHeight+'px';
   dialog.append(fig);
   labelZoom(true);
   dialog.showModal();
   zoom.focus({preventScroll:true});
   draw();
  };
  dialog.onclose=()=>{
   host.prepend(fig);
   host.style.height='';
   labelZoom(false);
   draw();
   zoom.focus({preventScroll:true});
  };
  dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
  draw();
  return {plot,draw,resize:()=>{if(width!==plot.clientWidth||heightLimit!==limit())draw()}};
 }
 let watcher,onResize,views=[];
 window.addEventListener('themechange',()=>views.forEach(v=>v.draw()));
 function mount(n){
  watcher?.disconnect();
  if(onResize)window.removeEventListener('resize',onResize);
  views=(defs[n]||[]).map(create);
  onResize=()=>views.forEach(v=>v.resize());
  window.addEventListener('resize',onResize);
  watcher=new ResizeObserver(onResize);
  views.forEach(v=>watcher.observe(v.plot));
 }
 return {defs,mount,slot};
})();

