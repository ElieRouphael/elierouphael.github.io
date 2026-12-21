// Each chapter is local text. # starts a section, > a display equation, % a table,
// ~ a caution, ! the experiment prompt and ? a problem followed by its solution.
const chapters=[];
const foundations=`
# Vectors, dot products and norms
A vector is an ordered list. Here a source is described by three numbers and the data by eight. We treat vectors as columns. Transposing a column with $\\top$ turns it into a row. A dot product multiplies matching entries and adds the products.
> \\mathbf a^\\top\\mathbf b=\\sum_{i=1}^{m}a_ib_i
For $\\mathbf a=(1,2)^\\top$ and $\\mathbf b=(3,4)^\\top$ this gives 11. The squared length $\\|\\mathbf a\\|_2^2=\\mathbf a^\\top\\mathbf a$ is 5, so the length is $\\sqrt5$. A zero dot product means perpendicular directions for nonzero vectors. Projecting onto a unit direction $\\mathbf v$ gives a signed component $\\mathbf v^\\top\\mathbf a$.
For errors $e_i$, the root mean square (RMS) is $\\sqrt{\\sum_i e_i^2/m}$. It has the units of the original errors. A relative vector error divides the length of the error by the length of the reference. If that length vanishes, use an absolute error.
# Matrices and linear systems
An $m\\times n$ matrix maps an $n$-component input to $m$ outputs. The $i$th output is the dot product between row $i$ and the input. Matrix multiplication applies two maps in sequence. For $BA\\mathbf x$, first compute $A\\mathbf x$, then apply $B$. The transpose reverses the order, $(BA)^\\top=A^\\top B^\\top$.
The equation $A\\mathbf x=\\mathbf b$ asks which input produces a specified output. If square $A$ has independent columns, the solution is unique. The symbol $A^{-1}\\mathbf b$ represents this solution. Numerically, solve the system directly. For many right-hand sides, reuse a factorisation.
The rank counts independent column directions. An eigenvector satisfies $A\\mathbf v=\\lambda\\mathbf v$, so the map simply scales it. For a symmetric positive definite matrix all eigenvalues are positive, and the eigenvectors can be chosen orthonormal. The inverse has reciprocal eigenvalues. The determinant is their product for the original matrix. In two dimensions the determinant of rows $(a,b)$ and $(c,d)$ is $ad-bc$.
A rectangular matrix has a singular value decomposition $X=U\\Sigma V^\\top$. The columns of $V$ select input directions, the diagonal entries of $\\Sigma$ stretch them, and the columns of $U$ give the corresponding output directions. The squares of singular values are the eigenvalues of $X^\\top X$.
# Derivatives, gradients and curvature
A derivative is a local rate of change. For $f(x)=x^2$ the difference quotient is $[(x+h)^2-x^2]/h=2x+h$. As $h$ tends to zero this tends to $2x$. A partial derivative varies one input while holding the others fixed.
The gradient stacks first derivatives of one scalar. The Jacobian stacks one gradient per output as a row. The Hessian contains all second derivatives of a scalar. A Taylor expansion uses local slope and curvature to predict nearby values.
> f(x+h)\\approx f(x)+hf'(x)+\\tfrac12 h^2 f''(x)
Differentiate products by $(fg)'=f'g+fg'$ and compositions by the chain rule $(f(g(x)))'=f'(g(x))g'(x)$. For instance, differentiating $e^{-x^2/2}$ gives $-xe^{-x^2/2}$. Near a smooth minimum the slope vanishes and positive curvature makes the loss rise as you move away.
# Fields, integrals and flux
A scalar field $c(x,y)$ assigns a number to each location. Its gradient points toward steepest increase. The divergence $\\nabla\\cdot\\mathbf j=\\partial_xj_x+\\partial_yj_y$ measures net outward flow per area. Applying divergence to a gradient gives the Laplacian $\\Delta c=c_{xx}+c_{yy}$.
An integral adds contributions from tiny pieces. In one dimension $\\int_a^b f'(x)dx=f(b)-f(a)$. In two dimensions sum the flux out of tiny rectangles. Shared edges cancel, leaving only the outer boundary. This is the divergence theorem. For circular symmetry a thin ring has area $2\\pi r\\,dr$, useful for normalising a Gaussian.
# Probability and Gaussian noise
A density integrates to one. The probability of an interval is its area under the density. A mean is a probability-weighted average. Variance is the average squared deviation from that mean and its square root is standard deviation. For independent quantities, joint probabilities multiply and variances of sums add.
A normal variable has density
> p(x)=\\frac1{\\sigma\\sqrt{2\\pi}}e^{-(x-\\mu)^2/(2\\sigma^2)}.
Its mean is $\\mu$, its standard deviation is $\\sigma$, and about 95% of its mass lies within $1.96\\sigma$ of its mean. A conditional density $p(a\\mid b)$ describes $a$ once $b$ is known. A marginal averages over the variables we do not report.
For random vector $X$ with mean $m$, covariance is $E[(X-m)(X-m)^\\top]$. The diagonal entries are variances. Off-diagonal entries describe how coordinates move together. For a fixed matrix $B$, the covariance of $BX$ is $B\\operatorname{Cov}(X)B^\\top$ because $B$ factors out of the expectation on both sides.
# Logarithms and exponential weights
The natural logarithm reverses exponentiation. Thus $\\log(e^x)=x$, $\\log(ab)=\\log a+\\log b$ and $\\log(a/b)=\\log a-\\log b$ for positive arguments. Because the logarithm is increasing, the largest likelihood also has the largest log likelihood.
A ratio of 2 gives log error $+0.693$, while a ratio of one half gives $-0.693$. For very small $x$, $\\log(1+x)\\approx x$. A relative increase of 1% therefore corresponds to a log change very close to 0.01.
`;
const prerequisites=[[],[],[1],[2],[2,3],[1,3],[5],[4,5,6],[1],[8],[2,4,8,9],[4,8,9],[4,6,11],[5,6,9,11],[7,10,13],[3,5,6],[5,6,15],[3,6,16],[7,12,14,17]];
function parseUnit(source){
 const sections=[],practice=[];
 let activity='',target;
 for(const raw of source.trim().split(/\r?\n/)){
  const line=raw.trim();
  if(!line)continue;
  if(line.startsWith('!')){activity=line.slice(1);continue}
  if(line.startsWith('# ')||line.startsWith('?')){
   const question=line.startsWith('?');
   target={title:line.slice(question?1:2),blocks:[]};
   (question?practice:sections).push(target);continue;
  }
  const kind='>%~'.includes(line[0])?line[0]:'p';
  const value=kind==='p'?line:line.slice(1).trim();
  if('>%'.includes(kind)&&target.blocks.at(-1)?.kind===kind)target.blocks.at(-1).lines.push(value);
  else target.blocks.push({kind,lines:[value]});
 }
 return {sections,practice,activity};
}
function lessonBlocks({blocks}){
 return blocks.map(({kind,lines})=>{
  if(kind==='>')return '<div class="derivation">'+lines.map(tex=>'<div class="calc-line">'+math(tex,true)+'</div>').join('')+'</div>';
  if(kind==='%')return '<div class="table-scroll"><table>'+lines.map((line,i)=>{
   const tag=i?'td':'th';
   return '<tr>'+line.split('|').map(v=>'<'+tag+'>'+inline(v)+'</'+tag+'>').join('')+'</tr>';
  }).join('')+'</table></div>';
  if(kind==='~')return '<div class="caution"><strong>Keep in mind</strong>'+inline(lines[0])+'</div>';
  return '<p>'+inline(lines[0])+'</p>';
 }).join('');
}
function readingMarkup(n){
 const {sections,practice,activity}=parseUnit(chapters[n]);
 const before=prerequisites[n].map(i=>'<a href="#'+i+'">'+pad(i)+' · '+lessons[i-1][0]+'</a>').join('');
 const figures=inlineFigures.defs[n];
 const index=sections.flatMap(({title},i)=>[['step-'+i,(i+1)+'. '+title],
  ...figures.filter(d=>d.step===i+1).map(d=>[d.id,'↳ Figure '+d.number+' · '+d.title])]);
 index.push(['concept','Key equation'],['example','Worked example'],['experiment','Interactive exercise'],['practice','Practice problems'],['check','Knowledge check']);
 const reader=`<div class="readbar">
 <label><span>Chapter ${pad(n)}</span><select id="where" aria-label="Jump to a chapter section"><option value="top">Chapter overview</option>${index.map(([id,text])=>'<option value="'+id+'">'+text+'</option>').join('')}</select></label>
 <button id="review" aria-haspopup="dialog">${icon('M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14')}Math refresher</button>
 <button id="terms" aria-haspopup="dialog" aria-label="Glossary" title="Glossary">${icon('M4 4h16v16H4zM8 9h8M8 13h8M8 17h4')}<span>Glossary</span></button>
 <button data-section="top" aria-label="Back to chapter start" title="Back to chapter start">${icon('M12 20V4m-7 7 7-7 7 7')}</button>
 <i></i></div>`;
 const guide=`<div class="guide"><small>In this chapter</small><div class="section-list">${sections.map((s,i)=>'<button data-section="step-'+i+'"><span>'+pad(i+1)+'</span>'+s.title+'</button>').join('')}</div>
 <div class="viz-index"><small>Interactive figures</small>${figures.map(d=>'<button data-section="'+d.id+'"><span>'+d.number+'</span>'+d.title+'</button>').join('')}</div>
 ${before?'<div class="prior"><strong>Useful background</strong>'+before+'</div>':'<div class="prior">New to the maths? Open the math refresher above for a short introduction.</div>'}</div>`;
 const reading=sections.map((section,i)=>`<section class="copy lesson-step" id="step-${i}" tabindex="-1"><small>${n}.${i+1}</small><h2>${section.title}</h2>${lessonBlocks(section)}${inlineFigures.slot(n,i+1)}</section>`).join('');
 const labPrompt='<div class="lab-intro"><small>Try it yourself</small><p>'+inline(activity)+'</p></div>';
 const problems=`<section class="copy" id="practice" tabindex="-1"><h2>Practice problems</h2>${practice.map((s,i)=>'<div class="problem"><small>Problem '+(i+1)+'</small><p>'+inline(s.title)+'</p><details class="python"><summary>Worked solution</summary>'+lessonBlocks(s)+'</details></div>').join('')}</section>`;
 return {reader,guide,reading,labPrompt,problems};
}
let trackReading=()=>{};
window.addEventListener('scroll',()=>trackReading(),{passive:true});
window.addEventListener('resize',()=>trackReading());
function openPrimer(){
 const dialog=$('#primer');
 if(!dialog.querySelector('details')){
  $('#primer>div').innerHTML=parseUnit(foundations).sections.map((s,i)=>'<details class="python" '+(i===0?'open':'')+'><summary>'+s.title+'</summary>'+lessonBlocks(s)+'</details>').join('');
 }
 dialog.showModal();
}
function setupReader(){
 const where=$('#where'),bar=$('.readbar'),meter=$('.readbar i');
 const targets=Array.from(where.options).slice(1).map(o=>document.getElementById(o.value));
 function go(id){
  const destination=id==='top'?$('main'):document.getElementById(id);
  destination.focus({preventScroll:true});
  if(id==='top')window.scrollTo(0,0);
  else destination.scrollIntoView({block:'start',behavior:'instant'});
  where.value=id;
 }
 where.onchange=()=>go(where.value);
 document.querySelectorAll('article [data-section]').forEach(button=>button.onclick=()=>go(button.dataset.section));
 $('#review').onclick=openPrimer;
 $('#terms').onclick=openGlossary;
 let pending=false;
 trackReading=()=>{
  if(pending)return;
  pending=true;
  requestAnimationFrame(()=>{
   pending=false;
   if(!bar.isConnected)return;
   const limit=bar.getBoundingClientRect().bottom+36;
   const end=document.documentElement.scrollHeight-window.innerHeight;
   const active=targets.filter(t=>t.getBoundingClientRect().top<=limit).at(-1);
   if(document.activeElement!==where)where.value=window.scrollY>=end-2?'check':active?.id||'top';
   meter.style.transform='scaleX('+Math.min(1,window.scrollY/Math.max(1,end))+')';
  });
 };
 trackReading();
 where.onblur=trackReading;
}
