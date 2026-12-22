// Each chapter is local text. # starts a section, > a display equation, % a table,
// ~ a caution, ! the experiment prompt and ? a problem followed by its solution.
const chapters=[];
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
 const guide=`<div class="guide"><small>In this chapter</small><div class="section-list">${sections.map((s,i)=>'<button data-section="step-'+i+'"><span>'+pad(i+1)+'</span>'+s.title+'</button>').join('')}</div>
 <div class="viz-index"><small>Interactive figures</small>${figures.map(d=>'<button data-section="'+d.id+'"><span>'+d.number+'</span>'+d.title+'</button>').join('')}</div>
 ${before?'<div class="prior"><strong>Useful background</strong>'+before+'</div>':'<div class="prior">New to the maths? <button id="refresher" aria-haspopup="dialog">Open the math refresher</button></div>'}</div>`;
 const reading=sections.map((section,i)=>`<section class="copy lesson-step" id="step-${i}" tabindex="-1"><small>${n}.${i+1}</small><h2>${section.title}</h2>${lessonBlocks(section)}${inlineFigures.slot(n,i+1)}</section>`).join('');
 const labPrompt='<div class="lab-intro"><small>Try it yourself</small><p>'+inline(activity)+'</p></div>';
 const problems=`<section class="copy" id="practice" tabindex="-1"><h2>Practice problems</h2>${practice.map((s,i)=>'<div class="problem"><small>Problem '+(i+1)+'</small><p>'+inline(s.title)+'</p><details class="python"><summary>Worked solution</summary>'+lessonBlocks(s)+'</details></div>').join('')}</section>`;
 return {index,guide,reading,labPrompt,problems};
}
