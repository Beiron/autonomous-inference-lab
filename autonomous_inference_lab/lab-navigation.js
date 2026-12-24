function revealExperiment(){
 const runs=$('runs'), active=runs.querySelector('[aria-pressed=true]');
 if(!active||!$('list').open)return;
 const row=active.getBoundingClientRect(),box=runs.getBoundingClientRect();
 const top=box.top+active.closest('section').firstChild.offsetHeight;
 if(row.top<top)runs.scrollTop-=top-row.top;
 else if(row.bottom>box.bottom)runs.scrollTop+=row.bottom-box.bottom;
}

function experimentButton(run,date,item,active){
 const b=document.createElement('button'),id=document.createElement('span'),name=document.createElement('span');
 const info=document.createElement('small'),speed=document.createElement('span');
 id.className='index';id.textContent=item.name.split('-')[0];name.textContent=role(item);
 const stamp=item.start_label||'Time unavailable';
 const clock=stamp.replace(date+'  ','');
 info.textContent=`${clock} · ${num(item.target)} tokens`;
 const passed=item.passed??Object.values(item.checks||{}).filter(Boolean).length;
 speed.textContent=item.status==='checked'?`${passed}/6`:item.decode==null?item.status:num(item.decode,1)+' t/s';
 b.append(id,name,speed,info);b.dataset.panel=item.name;b.setAttribute('aria-pressed',active);
 b.title=stamp+(stamp.startsWith('≈')?' (estimated first sample)':'')+(item.settings?' · '+config(item):'');
 b.disabled=!web&&run!==data.selected;
 b.onclick=()=>{
  if(run===data.selected&&!loading)pick(item);
  else choose(run,item.name);
 };
 return b;
}

function runGroup(run){
 const group=document.createElement('section'),heading=document.createElement('h3');
 const date=run.slice(5,13).replace(/(....)(..)(..)/,'$1-$2-$3');
 const selectedRun=run===data.selected;
 group.dataset.run=run;
 heading.textContent=data.demo?'Thread count comparison':date+'  ·  '+run.slice(-6).match(/../g).join(':');
 if(selectedRun)heading.setAttribute('aria-current','true');
 const items=document.createElement('div');items.className='items';
 const panels=selectedRun?data.panels:data.history?.[run];
 if(panels?.length){
  items.append(...panels.map(item=>experimentButton(run,date,item,selectedRun&&item===current())));
 }else{
  items.textContent=panels?'No experiments yet':'Unavailable';
 }
 group.append(heading,items);
 return group;
}

function renderRuns(){
 const runs=$('runs'),focus=document.activeElement;
 const previous=runs.querySelector('[aria-pressed=true]');
 const changed=previous?.dataset.panel!==current()?.name||previous?.closest('section').dataset.run!==data.selected;
 const focusRun=focus.closest('section')?.dataset.run;
 const scroll=runs.scrollTop;
 runs.replaceChildren(...data.runs.map(runGroup));
 runs.scrollTop=scroll;
 if(focusRun){
  const group=runs.children[data.runs.indexOf(focusRun)];
  Array.from(group?.querySelectorAll('button')||[]).find(b=>b.dataset.panel===focus.dataset.panel)?.focus({preventScroll:true});
 }
 if(changed)revealExperiment();
}
