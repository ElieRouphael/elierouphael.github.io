const demos={
 4:['Cell Péclet number',[['Grid spacing h',.005,.1,.005,.01],['Diffusivity K',.005,.05,.005,.02]],(h,k)=>'Pe = '+(h/k).toFixed(2)+(h/k>2?' · Negative weights possible':' · Nonnegative interior weights'),'Use a horizontal speed of 1. The dashed line marks the threshold of 2. Increase the grid spacing until the centred stencil loses its nonnegative weights.'],
 5:['Fit two sensors',[['Reading 1',0,4,.1,1],['Reading 2',0,5,.1,3]],(a,b)=>{const q=Math.min(2,Math.max(.5,(a+2*b)/5));return 'q̂ = '+q.toFixed(2)+' · Squared error = '+((a-q)**2+(b-2*q)**2).toFixed(3)},'Hold the unit response at (1, 2). Try to make both residuals vanish while keeping $q$ inside the prior box.'],
 6:['Posterior odds',[['Misfit A',0,8,.1,1],['Misfit B',0,8,.1,3]],(a,b)=>'Probability of A = '+(100/(1+Math.exp(a-b))).toFixed(2)+'%','Assume exactly two possible releases with equal prior weight. Match the misfits, then move them apart.'],
 7:['Cost of a response table',[['Positions',1,10000,1,9801],['Sensors',1,100,1,8]],(p,m)=>p+' forward solves or '+m+' adjoint solves','Count linear solves only. The table still requires evaluating every source–sensor pair.'],
 8:['One gradient step',[['Weight w',-2,2,.05,0],['Step size α',.01,1,.01,.1]],(w,a)=>{const y=Math.tanh(2*w),z=w-a*(y-1)*(1-y*y)*2;return 'New weight '+z.toFixed(3)+' · Prediction '+y.toFixed(3)+' → '+Math.tanh(2*z).toFixed(3)},'Keep $x=2$, $b=0$ and target = 1. Violet marks the start and orange the next step. Move $w$ far below zero and watch the effect of saturation.'],
 9:['Learning rate stability',[['Step size α',.01,.3,.01,.08],['Steps',1,20,1,5]],(a,n)=>'Weight after '+n+' steps = '+((1-10*a)**n).toFixed(4),'For $L=5w^2$ and an initial weight of 1, each step multiplies the weight by $1-10\\alpha$. Try α just above 0.2.'],
 10:['Local source influence',[['Distance in source widths',0,6,.1,3]],r=>'Source relative to peak = '+Math.exp(-r*r/2).toFixed(8),'This shows the Gaussian forcing term alone. Watch how little of the peak is visible several widths away.'],
 11:['Branch and trunk',[['Branch b₁',-3,3,.1,2],['Branch b₂',-3,3,.1,-1],['Rate q',.5,2,.05,1.5]],(a,b,q)=>'Output = '+(q*(.6*a+.2*b)).toFixed(3),'Toy trunk values are (0.6, 0.2). Unconstrained network outputs can even go negative.'],
 12:['POD projection',[['Modes kept',1,4,1,2]],n=>'Energy retained = '+[0,64,89,98,100][n]+'%','Toy squared singular values are 64, 25, 9 and 2. Blue bars show retained modes. Add modes in order of decreasing energy.'],
 13:['Combined uncertainty',[['Noise σₙ',0,.1,.005,.04],['Model error σₘ',0,.1,.005,.03]],(a,b)=>'Effective standard deviation = '+Math.hypot(a,b).toFixed(4),'Assume independent errors at one sensor. Doubling both scales doubles the combined standard deviation.'],
 14:['Online time estimate',[['Cases',1,1000,1,50]],n=>'Table '+(.177*n).toFixed(2)+' s · DeepONet '+(.0699*n).toFixed(2)+' s · Plume '+(.0152*n).toFixed(2)+' s','Illustrative serial totals using Table 14.3 median times. Excludes training and table construction.'],
 15:['Matching a plume width',[['True K',.01,.04,.001,.015],['Assumed K',.01,.04,.001,.02]],(a,b)=>'Fitted distance = '+(a/b).toFixed(2)+' × true distance','Match the variance at a single cross-section, with equal wind speeds and initial widths.'],
 16:['Two sensitivity directions',[['Angle between rows (°)',0,180,1,45]],a=>'det(I) = '+(Math.sin(a*Math.PI/180)**2).toFixed(3),'Two unit sensitivity rows, two parameters and unit noise. Parallel rows give zero determinant.'],
 17:['Multiplicative error',[['Observed',1,20,1,10],['Predicted',1,20,1,5]],(a,b)=>'Log error = '+Math.log(a/b).toFixed(3),'Swap the measured and predicted values. Compare the sign and magnitude.'],
 18:['Cost of a grid',[['Values per unknown',2,50,1,50],['Unknowns',1,8,1,3]],(n,d)=>(n**d).toLocaleString('en-US')+' combinations','One vertical unit means ten times as many combinations. Increase the number of unknowns and compare the growth with adding a single grid point per axis.']
};
const labels={
 'Source x₀':'Horizontal $x_0$', 'Source y₀':'Vertical $y_0$', 'Emission rate q':'Emission rate $q$',
 'Wind speed U':'Wind speed $U$','Diffusivity K':'Diffusivity $K$','Grid spacing h':'Grid spacing $h$',
 'Weight w':'Weight $w$','Step size α':'Step size $\\alpha$','Branch b₁':'Branch $b_1$','Branch b₂':'Branch $b_2$',
 'Rate q':'Rate $q$','Noise σₙ':'Noise $\\sigma_n$','Model error σₘ':'Model error $\\sigma_m$','True K':'True $K$','Assumed K':'Assumed $K$'
};
const expandIcon=icon('M4 10V4h6M14 4h6v6M20 14v6h-6M10 20H4v-6');
const closeIcon=icon('M6 6l12 12M6 18 18 6');
let redrawLab;
addEventListener('themechange',()=>redrawLab?.());
function lab(title,controls,note,plume=false){
 const chapter=current;
 $('#interactive').innerHTML=`<section class="lab" aria-label="${title}">
  <div class="labhead"><h2>${plume?icon('M3 8h11a3 3 0 1 0-3-3M2 12h17a2.5 2.5 0 1 1-2.5 2.5M4 16h6a2.5 2.5 0 1 1-2.5 2.5'):icon('M3 3v18h18M6 15l4-6 4 3 7-8')}${title}</h2>
   <div><button id="reset" title="Reset controls" aria-label="Reset controls">${icon('M3 4v6h6M3 10a9 9 0 1 1 1 7')}<span>Reset</span></button>
   <button id="download" title="Save figure as SVG" aria-label="Save figure as SVG">${icon('M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5')}</button>
   <button id="expand" title="Enlarge figure" aria-label="Enlarge figure">${expandIcon}</button></div>
  </div>
  <div class="labgrid">
   <div class="visual">
   ${plume&&chapter!==1?'<div class="switch"><button id="mapmode" aria-pressed="true">Plume map</button><button id="profilemode" aria-pressed="false">Cross-section</button></div>':''}
   <div id="plot"></div>
   <div class="legend"></div>
   </div>
   <div class="settings"><div class="controls">${controls.map(([name,min,max,step,v],i)=>`<label><span class="row"><span>${inline(labels[name]||name)}</span><output for="ctrl${i}"></output></span><input id="ctrl${i}" aria-label="${name}" type="range" min="${min}" max="${max}" step="${step}" value="${v}"></label>`).join('')}</div>
   <p class="hint">${inline(note)}</p></div>
  </div>
  <div id="result"></div></section><dialog id="large" aria-label="Expanded experiment"></dialog>`;
 const inputs=[...document.querySelectorAll('.controls input')];
 const plot=$('#plot'),box=$('.lab'),large=$('#large'),expand=$('#expand');
 function toggle(on){
  if(on){large.append(box);large.showModal()}
  else if(large.contains(box))large.before(box);
  expand.innerHTML=on?closeIcon:expandIcon;
  expand.title=on?'Close expanded figure':'Enlarge figure';
  expand.setAttribute('aria-label',expand.title);
  expand.focus({preventScroll:true});
 }
 expand.onclick=()=>large.open?large.close():toggle(true);
 large.onclose=()=>toggle(false);
 $('#download').onclick=()=>{
  const values=inputs.map(el=>+el.value);
  const profile=$('#profilemode')?.getAttribute('aria-pressed')==='true';
  const parameters=inputs.map((el,i)=>el.parentElement.hidden?'':controls[i][0]+' = '+el.value).filter(Boolean);
  if(chapter===1)parameters.push('Diffusivity K = 0.02','Wind speed U = 1');
  const legends={4:'Dashed line · Péclet threshold of 2',8:'Violet · Initial prediction      Orange · After one gradient step',12:'Blue · Retained modes      Grey · Discarded modes',14:'Online estimates from Table 14.3 · Setup time excluded'};
  const legend=plume?(profile?'Solid · Downwind distance 0.5      Dashed · Downwind distance 1.0':'Orange · Source      Dots S1 to S8 · Sensors      Dashed box · Search area      Colour scale · Square root'):legends[chapter];
  const image=plots.exportFigure(chapter,profile?'Crosswind concentration profiles':title,parameters.join('     ·     '),legend,
   w=>plume?(profile?plots.cross(w,values):plots.map(w,values).html):plots.chart(w,chapter,values));
  const file=new Blob([image],{type:'image/svg+xml;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(file);a.download='chapter-'+pad(chapter)+'-figure.svg';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
 };
 function bind(update){
  function draw(){
   if(!plot.isConnected)return;
   inputs.forEach(el=>{
    el.parentElement.querySelector('output').value=(+el.value).toFixed((el.step.split('.')[1]||'').length);
    el.style.setProperty('--pos',(el.value-el.min)*100/(el.max-el.min)+'%');
   });
   update(Math.max(290,plot.clientWidth),inputs.map(el=>+el.value));
  }
  inputs.forEach(el=>el.oninput=draw);
  $('#reset').onclick=()=>{inputs.forEach(el=>el.value=el.defaultValue);draw()};
  let width=plot.clientWidth;
  observer=new ResizeObserver(()=>{if(width!==plot.clientWidth){width=plot.clientWidth;draw()}});
  observer.observe(plot);redrawLab=draw;draw();return draw;
 }
 return {inputs,bind,plot};
}
function calculator(n){
 const [title,controls,compute,note]=demos[n];
 const {bind,plot}=lab(title,controls,note);
 const result=$('#result');
 result.className='metric';result.setAttribute('role','status');
 bind((width,values)=>{
  plot.innerHTML=figureTheme(plots.chart(width,n,values));
  const text=compute(...values);
  result.innerHTML=text.split(' · ').map(s=>'<span>'+inline(s.replace(/^Pe = ([\d.]+)/,'$\\mathrm{Pe}=$1$').replace(/^q̂ = ([\d.]+)/,'$\\hat q=$1$').replace(/^det\(I\) = ([\d.]+)/,'$\\det(\\mathcal I)=$1$'))+'</span>').join('');
 });
}
function plumeLab(){
 const controls=[['Source x₀',.2,.8,.01,.42],['Source y₀',.25,.65,.01,.43],['Emission rate q',.5,2,.05,1.25]];
 if(current>1)controls.push(['Diffusivity K',.005,.06,.001,.02],['Wind speed U',.5,2,.1,1]);
 const hint='Drag the orange source inside the dashed box, or adjust the sliders.';
 const {inputs,bind,plot}=lab('Plume explorer',controls,hint,true);
 const result=$('#result');
 result.innerHTML=`<details class="readings"><summary>Sensor readings <span id="strongest"></span></summary><div id="measurements"></div><p class="note" id="noise"></p></details>
 ${current===1?`<details class="challenge"><summary>Challenge · Find the hidden source</summary>
   <p>Match the eight target readings by moving the source and changing its rate. Aim for less than 5% relative error. The targets contain no noise.</p>
   <div id="targets"></div><p id="score" role="status"></p>
   <button class="textlink" id="reveal">Reveal solution</button>
   <button class="textlink" id="another">New release ↻</button>
   <p id="answer"></p></details>`:''}`;
 $('#interactive').insertAdjacentHTML('beforeend','<p class="note">The Gaussian model in Chapter 3 assumes a 10° wind and omits walls, upwind diffusion and noise. The colour scale uses square-root spacing and saturates at 6.</p>');
 let hidden=[.67,.32,1.65],cross=false,geometry;
 const cells=values=>values.map((v,i)=>'<div><span>S'+(i+1)+'</span><b>'+v.toFixed(3)+'</b></div>').join('');
 function switchMode(on){
  cross=on;
  if($('#mapmode')){
   $('#mapmode').setAttribute('aria-pressed',!on);
   $('#profilemode').setAttribute('aria-pressed',on);
  }
  inputs.slice(0,2).forEach(el=>el.parentElement.hidden=on);
  result.hidden=on;
  $('.hint').textContent=on?'Compare two distances downwind of the source. Increase diffusivity to spread the plume and lower its peak.':hint;
  $('.legend').innerHTML=on?'<span><i class="solid"></i>Distance 0.5</span><span><i class="dashed"></i>Distance 1.0</span>':'<span><i class="source"></i>Source</span><span><i class="sensor"></i>Sensor</span><span><i class="box"></i>Search area</span>';
 }
 switchMode(false);
 const draw=bind((w,values)=>{
  if(cross){plot.innerHTML=figureTheme(plots.cross(w,values));return}
  geometry=plots.map(w,values);
  plot.innerHTML=figureTheme(geometry.html);
  const predicted=plots.readings(...values);
  const peak=Math.max(...predicted);
  $('#strongest').textContent='Peak S'+(predicted.indexOf(peak)+1)+' · '+peak.toFixed(3);
  $('#measurements').innerHTML=cells(predicted);
  $('#noise').textContent='At 5% noise, the standard deviation at each sensor would be '+(.05*Math.max(...predicted)).toFixed(3)+'.';
  if(current===1){
   const targets=plots.readings(...hidden);
   const error=100*Math.hypot(...predicted.map((v,i)=>v-targets[i]))/Math.hypot(...targets);
   $('#targets').innerHTML=targets.map((v,i)=>'<div><span>S'+(i+1)+'</span><b>'+v.toFixed(3)+'</b>'+predicted[i].toFixed(3)+'</div>').join('')+'<small>Target above · Your prediction below</small>';
   $('#score').textContent=(error<5?'Matched! ':'')+'Relative error in the readings ≈ '+error.toFixed(2)+'%';
  }
 });
 if(current===1){
  $('#reveal').onclick=()=>$('#answer').innerHTML=math('x_0='+hidden[0]+',\\quad y_0='+hidden[1]+',\\quad q='+hidden[2]);
  $('#another').onclick=()=>{
   hidden=[(20+Math.floor(Math.random()*61))/100,(25+Math.floor(Math.random()*41))/100,(10+Math.floor(Math.random()*31))/20];
   $('#answer').textContent='';draw();
  };
 }else{
  $('#mapmode').onclick=()=>{switchMode(false);draw()};
  $('#profilemode').onclick=()=>{switchMode(true);draw()};
 }
 function drag(e){
  const svg=plot.querySelector('svg'),r=svg.getBoundingClientRect();
  const {left,top,W,H}=geometry;
  inputs[0].value=2*((e.clientX-r.left)*svg.viewBox.baseVal.width/r.width-left)/W;
  inputs[1].value=1-((e.clientY-r.top)*svg.viewBox.baseVal.height/r.height-top)/H;
  draw();
 }
 plot.onpointerdown=e=>{
  if(!e.target.closest('.drag-area'))return;
  plot.setPointerCapture(e.pointerId);drag(e);
 };
 plot.onpointermove=e=>{if(plot.hasPointerCapture(e.pointerId))drag(e)};
}
render();

