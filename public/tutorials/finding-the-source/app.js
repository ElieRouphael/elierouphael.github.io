const $ = s => document.querySelector(s);
const icon = path => '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true"><path d="'+path+'"/></svg>';
$('#menu').innerHTML=icon('M3 5h18M3 12h18M3 19h18');
$('#terms').insertAdjacentHTML('afterbegin',icon('M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14'));
$('#book').insertAdjacentHTML('afterbegin',icon('M5 3h9l5 5v13H5z M14 3v6h5 M9 13h6 M9 17h4'));
const body=document.body, small=matchMedia('(max-width:850px)');
function read(key){try{return localStorage.getItem('fts.'+key)}catch{return null}}
function save(key,value){try{localStorage.setItem('fts.'+key,value)}catch{}}
function theme(dark){
 document.documentElement.classList.toggle('dark',dark);
 dispatchEvent(new Event('themechange'));
 $('#theme').innerHTML=icon(dark?'M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M5 19l2-2M17 7l2-2':'M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11Z');
}
// Follow the system, like the other tutorials, until the reader picks a mode.
const systemDark=matchMedia('(prefers-color-scheme: dark)');
theme(read('theme')?read('theme')==='dark':systemDark.matches);
systemDark.onchange=()=>{if(!read('theme'))theme(systemDark.matches)};
$('#theme').onclick=()=>{const dark=!document.documentElement.classList.contains('dark');theme(dark);save('theme',dark?'dark':'light')};
function menu(){ $('#menu').setAttribute('aria-expanded',getComputedStyle($('aside')).display!=='none') }
$('#menu').onclick=()=>{body.classList.toggle(small.matches?'open':'collapsed');menu()};
function closeNav(){body.classList.remove('open');menu()}
small.onchange=()=>{body.classList.remove('collapsed');closeNav()};
$('#shade').onclick=closeNav;
$('nav').onclick=e=>{if(e.target.closest('a'))closeNav()};
onkeydown=e=>{if(e.key==='Escape')closeNav()};
const terms=[
 ['Advection · u','Transport by the moving air. U denotes the speed of the wind.'],
 ['Adjoint','A transposed solve that maps one sensor back to the sources it can detect.'],
 ['Branch and trunk','The two networks producing source coefficients and spatial basis values in DeepONet.'],
 ['Concentration · c','Amount of tracer per unit area in the 2D model or per unit volume in 3D.'],
 ['Diffusivity · K','Controls how rapidly turbulence spreads the plume.'],
 ['Forward map · F','Function mapping release parameters to predicted sensor readings.'],
 ['Gaussian process','A probability model over functions, used here to interpolate simulator results.'],
 ['Identifiability','Whether different parameter values can be distinguished from the available observations.'],
 ['Likelihood','Probability density of the observed data as a function of candidate parameters.'],
 ['MAP','Maximum a posteriori estimate, the point of highest posterior density.'],
 ['MCMC','Markov chain Monte Carlo, a way to sample a distribution through dependent random steps.'],
 ['PINN','Physics-informed neural network trained using differential equation residuals.'],
 ['POD','Proper orthogonal decomposition. A basis ranked by the energy captured from sample fields.'],
 ['Posterior','Distribution of parameters after conditioning on observations.'],
 ['Prior','Distribution assigned to parameters before seeing the readings.'],
 ['Rate · q','Total amount of tracer emitted per unit time.'],
 ['Source · θ','The release is specified by coordinates x₀, y₀ and rate q.'],
 ['Surrogate','A cheaper approximation of an expensive model.'],
 ['Width · σ','Standard deviation of the initial Gaussian release. σₙ denotes measurement noise.'],
 ['Wind coordinates · ξ, η','Distances from the source along and across the wind.']
];
const search=$('#glossary input');
search.oninput=()=>{$('dl').innerHTML=terms.filter(t=>t.join(' ').toLowerCase().includes(search.value.trim().toLowerCase())).map(([a,b])=>'<dt>'+a+'</dt><dd>'+b+'</dd>').join('')||'No matching terms.'};
$('#terms').onclick=()=>{search.value='';search.oninput();$('#glossary').showModal();search.focus()};
const done=new Set();
try{for(const n of JSON.parse(read('done')||'[]'))if(lessons[n-1])done.add(n)}catch{}
const pad=n=>String(n).padStart(2,'0');
let current,observer;
const code={
 3:'from math import exp, sqrt, pi\n\ndef plume(xi, eta, q, K=0.02, U=1):\n    if xi <= 0:\n        return 0.0\n    v = 0.03**2 + 2*K*xi/U\n    return q * exp(-eta**2/(2*v)) / (U*sqrt(2*pi*v))\n\nprint(plume(0.5, 0, 1))',
 5:'g, d = [1, 2], [1, 3]\nq = sum(a*b for a,b in zip(g,d)) / sum(a*a for a in g)\nprint(max(0.5, min(2, q)))',
 6:'from math import exp\nphi = [1, 3]\nw = [exp(min(phi)-v) for v in phi]\nprint([v/sum(w) for v in w])',
 8:'from math import tanh\nw = 0\nfor step in range(10):\n    y = tanh(2*w)\n    w -= 0.1 * (y-1) * (1-y*y) * 2\n    print(step, w, tanh(2*w))',
 11:'b, t = [2, -1], [0.6, 0.2]\nprint(1.5 * sum(a*v for a,v in zip(b,t)))',
 13:'from math import hypot\nprint(hypot(0.04, 0.03))'
};
const math=(tex,displayMode=false)=>katex.renderToString(tex,{displayMode,throwOnError:true,trust:false});
const inline=text=>text.replace(/\$([^$]+)\$/g,(_,tex)=>math(tex));
const symbols=[
 '$(x_0,y_0)$ release location|$q$ emission rate|$F$ forward model|$\\mathbf d$ data|$\\boldsymbol\\varepsilon$ sensor noise',
 '$\\mathbf u$ wind velocity|$K$ diffusivity|$c$ concentration|$S$ source|$\\Delta$ Laplacian',
 '$s$ plume width|$\\sigma$ source width|$U$ wind speed|$\\xi$ downwind distance|$\\eta$ crosswind offset',
 '$i$ grid index|$h$ horizontal grid spacing|$c_i$ concentration at node $i$',
 '$\\hat q$ unconstrained best rate|$\\mathbf g$ unit response|$\\mathbf d$ observations',
 '$\\theta$ source parameters|$p(\\theta)$ prior density|$\\Phi$ misfit|$\\mathbf d$ observations',
 '$A$ system matrix|$\\mathbf h$ sensor weights|$\\mathbf f$ discrete source|$\\mathbf z$ adjoint field',
 '$x$ input|$w$ weight|$b$ bias|$\\hat y$ prediction',
 '$k$ iteration|$\\mathbf w$ parameters|$\\alpha$ learning rate|$L$ loss',
 '$r$ residual|$c_w$ network prediction|$G_\\sigma$ Gaussian source profile|$\\mathbf x_0$ source position',
 '$p$ number of modes|$b_k$ branch coefficient|$t_k$ trunk basis function|$q$ rate',
 '$p$ modes retained|$a_k$ coefficient|$\\phi_k$ spatial mode',
 '$\\sigma_n$ sensor noise|$\\sigma_m$ surrogate error|$\\sigma_{\\mathrm{eff}}$ combined standard deviation',
 '$e$ location error|$(x_0,y_0)$ true position|$(\\hat x_0,\\hat y_0)$ estimated position',
 '$K$ diffusivity|$\\xi$ downwind distance|$U$ wind speed',
 '$\\mathcal I$ Fisher information|$J$ sensitivity matrix|$\\sigma_n$ noise standard deviation',
 '$d$ observed concentration|$F$ predicted concentration|$\\log$ natural logarithm',
 '$N_{\\mathrm{grid}}$ combinations|$n$ values per unknown|$d$ unknowns'
];
const arrow=icon('M5 12h14m-6-6 6 6-6 6');
const filter=$('#filter'),collapsedParts=new Set();
$('nav').addEventListener('toggle',event=>{
 const name=event.target.dataset.part;
 if(!name||filter.value||!event.target.isConnected)return;
 if(event.target.open)collapsedParts.delete(name);else collapsedParts.add(name);
},true);
function outline(){
 const query=filter.value.trim().toLowerCase();
 $('nav').innerHTML=parts.map(([start,roman,name],i)=>{
  const items=lessons.slice(start-1,(parts[i+1]?.[0]||19)-1).map(([title,,intro,heading,concept],j)=>{
   const n=start+j;
   if(query&&![title,name,intro,heading,concept,pad(n),chapters[n],...inlineFigures.defs[n].map(d=>d.title)].join(' ').toLowerCase().includes(query))return '';
   return `<a href="#${n}" ${n===current?'aria-current="page"':''}><span>${pad(n)}</span>${title}${done.has(n)?'<b aria-label="Completed">✓</b>':''}</a>`;
  }).join('');
  return items?`<details data-part="${roman}" ${query||!collapsedParts.has(roman)?'open':''}><summary><span>${roman}</span>${name}</summary>${items}</details>`:'';
 }).join('') || '<p class="note">No chapters found. Try a topic like “wind”.</p>';
 if(!query)$('nav').insertAdjacentHTML('beforeend','<details><summary>Book resources</summary>'+['Prerequisites','Reproduction guide','Tests','Notation','Selected solutions','Bibliography'].map((s,i)=>'<a target="_blank" href="book.pdf#page='+[201,205,211,213,217,225][i]+'">'+s+' ↗</a>').join('')+'</details><footer>Based on the book by<br><strong>Elie Rouphael</strong></footer>');
}
filter.oninput=outline;
function showCurrent(){
 const item=$('nav [aria-current]'),side=$('nav');
 if(!side.clientHeight)return;
 if(item&&(item.offsetTop<side.scrollTop||item.offsetTop+item.offsetHeight>side.scrollTop+side.clientHeight))side.scrollTop=Math.max(0,item.offsetTop-150);
}
$('#menu').addEventListener('click',showCurrent);
window.addEventListener('resize',showCurrent);
function progress(){
 $('progress').value=done.size;
 $('#count').textContent=done.size+' of 18';
 $('#complete').textContent=done.has(current)?'✓ Completed · Undo':'Mark complete';
 $('#complete').setAttribute('aria-pressed',done.has(current));
}
const steps=[
 ['step-0','Lesson','M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14'],
 ['experiment','Explore','M3 19h18M4 15l5-6 4 3 7-8'],
 ['concept','Equation','M19 5c-1-3-7-3-8 3l-2 9c-1 5-6 5-6 2M5 11h11m0 4 6 6m0-6-6 6'],
 ['practice','Practice','M5 3h14v18H5zM9 8h6M9 12h6M9 16h3'],
 ['check','Quiz','M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M7 12l3 3 7-7']
];
function render(){
 observer?.disconnect();
 const n=Number(location.hash.slice(1));
 current=Number.isInteger(n)&&lessons[n-1]?n:1;
 const [title,page,intro,heading,concept,formula,example,question,options,key,why]=lessons[current-1];
 const part=parts.filter(p=>p[0]<=current).pop();
 const unit=readingMarkup(current);
 document.title=title+' | Finding the Source';
 $('article').innerHTML=`
 <div class="row"><div class="kicker">Part ${part[1]} <i></i> Chapter ${pad(current)}</div>
 <a class="ref" target="_blank" href="book.pdf#page=${page}">Book p. ${page-12} ${icon('M6 18 18 6M7 6h11v11')}</a></div>
 <h1>${title}</h1><p class="lead">${intro}</p>
 <div class="jumps" role="group" aria-label="Jump to section">${steps.map(([id,text,path])=>'<button data-section="'+id+'">'+icon(path)+text+'</button>').join('')}</div>
 ${unit.reader}
 ${unit.guide}
 ${unit.reading}
 <section class="copy" id="concept" tabindex="-1"><small>Key equation</small><h2>${heading}</h2><p>${inline(concept)}</p>
 <div class="mathbox"><div class="display">${math(formula,true)}</div>
 <div class="definitions">${symbols[current-1].split('|').map(s=>'<span>'+inline(s)+'</span>').join('')}</div>
 <details class="latex"><summary>LaTeX source</summary><pre><code></code></pre><button class="textlink" id="copy">Copy LaTeX</button></details></div>
 </section>
 <section class="copy" id="example" tabindex="-1"><h2>Worked example</h2><p>${inline(example)}</p>
 ${code[current]?'<details class="python"><summary>Try it in Python</summary><pre><code></code></pre></details>':''}</section>
 <section id="experiment" tabindex="-1">${unit.labPrompt}<div id="interactive"></div></section>
 ${unit.problems}
 <section class="quiz" id="check" tabindex="-1"><small>Knowledge check</small><h3>${inline(question)}</h3>
 ${options.map((o,i)=>'<button><span>'+String.fromCharCode(i+65)+'</span><div>'+inline(o)+'</div></button>').join('')}<div role="status"></div></section>
 <div class="actions">${current>1?'<a class="textlink" href="#'+(current-1)+'">← Previous</a>':''}<button id="complete"></button>
 <a class="primary" href="#${current===18?1:current+1}">${current===18?'Back to start':'Next chapter'} ${arrow}</a></div>`;
 $('.latex code').textContent=formula;
 $('#copy').onclick=async e=>{
  const button=e.currentTarget;
  try{await navigator.clipboard.writeText(formula);button.textContent='Copied'}
  catch{getSelection().selectAllChildren($('.latex code'));button.textContent='Selected · Use your copy shortcut'}
 };
 if(code[current])$('.python code').textContent=code[current];
 document.querySelectorAll('.quiz button').forEach((b,i)=>b.onclick=()=>{
  $('.quiz .selected')?.classList.remove('selected','right','wrong');
  b.classList.add('selected',key===i?'right':'wrong');
  $('.quiz [role=status]').innerHTML=(key===i?'<strong>Correct.</strong> ':'<strong>Try again.</strong> ')+inline(why);
 });
 $('#complete').onclick=()=>{
  if(done.has(current))done.delete(current);else done.add(current);
  save('done',JSON.stringify([...done]));progress();
  const link=$('nav [aria-current]');
  if(link){
   if(done.has(current))link.insertAdjacentHTML('beforeend','<b aria-label="Completed">✓</b>');
   else link.querySelector('b')?.remove();
  }
 };
 collapsedParts.delete(part[1]);
 filter.value='';outline();showCurrent();progress();closeNav();
 window.scrollTo(0,0);
 if(current<=3)plumeLab();else calculator(current);
 inlineFigures.mount(current);
 setupReader();
}
window.addEventListener('hashchange',()=>{render();$('main').focus({preventScroll:true})});
