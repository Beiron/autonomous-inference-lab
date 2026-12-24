const web=/*LIVE*/false;
let data=/*DATA*/null, chosen=web?new URLSearchParams(location.search).get('run')||'':'', selected='', paused=false, timer=null, index=0;
let poll, loading=false, queued=false, previous='', pendingPanel='';
const $=id=>document.getElementById(id), num=(v,d=0)=>v==null?'—':v.toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:d});
const labels={'quality':'Quality checks','load':'Load','prepare':'Prepare','warmup':'Warmup','uncached-prefill':'Prefill','follow-up-prefill':'Follow-up','retrieval':'Retrieval','decode':'Decode','transition':'Transition','between-requests':'Between requests'};
const colour={'uncached-prefill':'var(--cpu)','decode':'var(--gpu)','follow-up-prefill':'var(--power)'};
const config=({settings:s})=>`${num(s.cpu)} CPU layers · ${num(s.threads)} threads · MTP ${num(s.depth)} · KV ${s.key??'—'}/${s.value??'—'}`;
const current=()=>data.panels?.find(p=>p.name===selected)||data.panels?.at(-1);
$('theme').onclick=()=>{
 const light=document.documentElement.classList.toggle('light');
 $('theme').setAttribute('aria-pressed',light);
};
const desktop=matchMedia('(min-width:860px)');
function placeExperiments(){ $('list').open=desktop.matches }
desktop.addEventListener('change',placeExperiments);
placeExperiments();
function closeList(){
 $('list').open=false;
 $('list').querySelector('summary').focus({preventScroll:true});
}
function pick(item){
 if(!item)return;
 stop();selected=item.name;paused=false;render();
 if(!desktop.matches&&$('list').open)closeList();
 if(desktop.matches&&$('comparison').getBoundingClientRect().top<0)$('comparison').scrollIntoView();
}
$('prev').onclick=()=>pick(data.panels[data.panels.indexOf(current())-1]);
$('next').onclick=()=>pick(data.panels[data.panels.indexOf(current())+1]);
document.addEventListener('keydown',e=>{if(!desktop.matches&&e.key==='Escape'&&$('list').open)closeList()});
$('list').ontoggle=revealExperiment;
const role=p=>p.name.split('-').slice(1,-1).join(' ').replace(/^./,s=>s.toUpperCase());
const title=p=>`${role(p)} · ${num(p.target)} tokens`;
let pinned=null;
function comparisonSample(run,p){
 const {selected,model,window,gpu}=run,{name,target,settings,status,decode,prefill,follow,free}=p;
 const special=name.match(/-(diagnostic|trace|quality|baseline|monitored)-/)?.[1];
 let reason=status==='measured'?'':status;
 if(p.deep)reason='profiled';
 if(special)reason=special;
 if(run.status==='invalid')reason='invalid run';
 return {selected,model,window,gpu,name,target,settings,status,decode,prefill,follow,free,reason};
}
function comparisonWarnings(a,b){
 const issues=[];
 for(const [key,label] of [['model','Model'],['window','Window'],['target','Input length'],['gpu','GPU']]){
  if(!a[key]||!b[key])issues.push(label+' unknown');
  else if(a[key]!==b[key])issues.push(label+' differs');
 }
 if(a.reason)issues.push('A: '+a.reason);
 if(b.reason)issues.push('B: '+b.reason);
 return issues;
}
function delta(cell,a,b){
 if(!Number.isFinite(a)||!Number.isFinite(b)||a<=0)return;
 const change=(b-a)/a*100, size=Math.min(100,Math.abs(change))/2;
 cell.textContent=(change>0?'+':'')+num(change,1)+'%';
 const bar=document.createElement('i');bar.style.setProperty('--start',(change<0?50-size:50)+'%');
 bar.style.setProperty('--size',size+'%');cell.append(bar);
}
function compare(){
 const a=pinned,b=comparisonSample(data,current()),table=$('pair');
 const same=a&&a.selected===b.selected&&a.name===b.name;
 $('clear').hidden=!a;$('pin').hidden=!!a;table.hidden=!a||same;table.replaceChildren();
 $('compareNote').textContent='';
 $('toggleSettings').hidden=table.hidden;
 $('instructions').textContent=!a?'':same?
  'Pinned: '+title(a)+'. Select another experiment or run.':
  'Changes are relative to A, not a ranking. Bars stop at ±100%.';
 if(table.hidden)return;
 const issues=comparisonWarnings(a,b);
 if(issues.length)$('compareNote').textContent='Not comparable · '+issues.join(' · ')+'. Changes hidden.';
 function row(label,left,right,change=''){
  const tr=table.insertRow();
  for(const value of [label,left,right,change]){
   const cell=document.createElement(tr.rowIndex===0||!tr.cells.length?'th':'td');
   cell.textContent=value??'—';tr.append(cell);
  }
  return tr.lastChild;
 }
 row('Experiment','A · pinned','B · current','Change');
 row('Run',a.selected,b.selected);row('Panel',a.name,b.name);
 for(const [label,key,d] of [['Decode · tok/s','decode',1],['Prefill · tok/s','prefill',1],['Follow-up · ms','follow',1],['Min free · MiB','free',0]]){
  const cell=row(label,num(a[key],d),num(b[key],d),'—');
  if(!issues.length)delta(cell,a[key],b[key]);
 }
 function setting(label,left,right){row(label,left,right).parentNode.classList.toggle('same-setting',left===right)}
 for(const [label,key] of [['Status','status'],['Model','model'],['GPU','gpu']])setting(label,a[key],b[key]);
 setting('Window',num(a.window),num(b.window));setting('Input tokens',num(a.target),num(b.target));
 for(const [label,key] of [['CPU layers','cpu'],['Threads','threads'],['MTP depth','depth'],['K cache','key'],['V cache','value'],['Batch','batch'],['Microbatch','ubatch']])setting(label,a.settings[key],b.settings[key]);
}
$('pin').onclick=()=>{pinned=comparisonSample(data,current());compare()};
$('clear').onclick=()=>{pinned=null;compare()};
function position(p,t){return Math.max(0,Math.min(1,t/Math.max(.01,p.points.at(-1)[0])))}
const series=[[[2,'GPU','%',100],[3,'CPU',' cores',8],[4,'Power',' W',300]],[[11,'RSS',' MiB'],[14,'Read',' MiB/s'],[15,'Write',' MiB/s']],[[9,'RX',' MiB/s'],[10,'TX',' MiB/s'],[5,'Free',' MiB']],[[16,'Minor','/s'],[17,'Major','/s'],[18,'Wait',' ms/s']]];
const channels=()=>series[$('mode').selectedIndex];
$('mode').onchange=()=>{draw(current());show(index)};
function heat(id,values){
 $(id).replaceChildren(...(values||[]).map((v,n)=>{const cell=document.createElement('span');cell.title=`${id==='cores'?'CPU':'Thread'} ${n}: ${num(v,1)}%`;cell.textContent=num(v)+(v==null?'':'%');cell.style.background=`color-mix(in srgb,var(--cpu) ${Math.min(65,(v||0)*.65)}%,transparent)`;return cell}));
}
function traceView(d){
 $('deep').hidden=!d;if(!d)return;
 $('traceSummary').textContent=`${num(d.gap_ms/d.duration_ms*100,1)}% internal gaps · ${num(d.duration_ms/1000,2)} s decode · ${num(d.boundary_ms,2)} ms at edges excluded from gaps`;
 $('issue').textContent=Object.entries(d.issues).map(([k,v])=>`${num(v)} ${k.replaceAll('_',' ')}`).join(' · ');
 const svg=$('deepchart'),n=d.gpu_pct.length, step=d.duration_ms/n, ceiling=Math.max(1,...d.cpu_cores);
 svg.replaceChildren();
 function rect(x,y,width,height,fill){const bar=document.createElementNS(svg.namespaceURI,'rect');for(const [k,v] of Object.entries({x,y,width,height,fill}))bar.setAttribute(k,v);svg.append(bar);return bar}
 for(let i=0;i<n;i++){
  const h=d.gpu_pct[i]*.62,c=d.cpu_cores[i]/ceiling*62;
  rect(i*600/n,64-h,600/n-.6,h,'var(--gpu)');rect(i*600/n,136-c,600/n-.6,c,'var(--cpu)');
 }
 const marker=rect(0,0,2,138,'var(--ink)');
 function locate(ms){const i=Math.min(n-1,Math.max(0,Math.floor(ms/step)));marker.setAttribute('x',ms*600/d.duration_ms);
  $('dt').textContent=`${num(i*step)}–${num((i+1)*step)} ms`;$('dg').textContent=`GPU ${num(d.gpu_pct[i],1)}%`;$('dc').textContent=`CPU ${num(d.cpu_cores[i],2)} cores`}
 svg.onpointermove=e=>{const box=svg.getBoundingClientRect();locate((e.clientX-box.left)*d.duration_ms/box.width)};
 locate(d.gaps[0]?.start_ms||0);
 const line=text=>{const el=document.createElement('div');el.textContent=text;return el};
 $('patterns').replaceChildren(...d.pairs.slice(0,3).map(p=>line(`${p.before} → ${p.after} · ${p.submission} · ${num(p.count)} gaps · ${num(p.ms,1)} ms`)));
 const groups=d.cpu_samples;
 $('cpuSamples').replaceChildren();
 if(groups){
  const count=obj=>Object.values(obj).reduce((a,b)=>a+b,0);
  const show=key=>`${num(groups[key]['GGML dot products']||0)} / ${num(count(groups[key]))}`;
  $('cpuSamples').append(line('CPU samples in GGML dot products'),line(`Inside late D→H / H→D gaps: ${show('inside')}`),line(`Elsewhere in decode: ${show('outside')}`));
  const note=document.createElement('small');note.textContent='Samples across threads, not a fraction of elapsed time.';$('cpuSamples').append(note);
 }
 $('gaps').replaceChildren(...d.gaps.map(g=>{const b=document.createElement('button');b.textContent=`${num(g.start_ms,2)} ms · ${g.before} → ${g.after} · ${g.submission} · gap ${num(g.ms,3)} ms`;
 const bar=document.createElement('i');bar.style.width=100*g.ms/d.gaps[0].ms+'%';b.append(bar);b.onclick=()=>locate(g.start_ms);return b}));
 $('kernels').replaceChildren(line('Summed kernel times can overlap.'),...d.kernels.map(k=>line(`${k.name} · ${num(k.ms,2)} ms`)),line('CPU events cover the whole profiled request, not just decode.'),...Object.entries(d.perf).map(([k,v])=>line(`${k}: ${num(v)}`)));
}
function results(p){
 const a=p.extra||{}, checks=Object.entries(p.checks||{}), quality=p.name.includes('-quality-');
 const screen=data.panels.findLast(item=>item.name.includes('-quality-'));
 $('screen').hidden=!screen||quality;
 if(screen){const all=Object.entries(screen.checks||{}),failures=all.filter(([,ok])=>!ok).map(([name])=>name);$('screenTitle').textContent=`Final configuration · ${all.length-failures.length}/6 quality checks passed`;$('screenText').textContent=failures.length?'Failed: '+failures.join(', '):all.length===6?'Synthetic checks only; not qualified for release.':'Checks incomplete.'}
 $('results').hidden=!quality&&!a.replies&&a.codes==null;
 $('headline').textContent=quality?'Quality checks · separate from timing':(p.deep||p.name.includes('-diagnostic-'))?'Diagnostic only · excluded from ranking':'Inference · '+(a.replies||0)+'/6 replies';
 const facts=quality?[]:[['First token · uncached',num(a.uncached_s,2)+' s'],['Retrieval',num(a.codes)+'/3'],['Generated tokens',num(a.tokens)],['Prompt reuse',num(a.reuse_pct,1)+'%'],['MTP accepted',num(a.draft_pct,1)+'%'],['GPU energy · est.',num(a.gpu_j_per_token,2)+' J/token'],['Text gaps · p50 / p95 / p99',[a.gap_p50,a.gap_p95,a.gap_p99].map(x=>num(x,1)).join(' / ')+' ms'],['Decode range',num(a.tps_low,1)+'–'+num(a.tps_high,1)+' tok/s']];
 if(p.sampled_replies!=null)facts.push(['Decodes sampled',`${p.sampled_replies}/6`]);
 if(p.host)facts.push(['Median host probe',num(p.host.host_probe_ms,2)+' ms'],['Peak server RSS',num(p.host.rss_mib)+' MiB']);
 $('facts').replaceChildren(...facts.map(([label,v])=>{const el=document.createElement('small'),b=document.createElement('b');el.textContent=label;b.textContent=v;el.append(b);return el}));
 $('checks').replaceChildren(...checks.map(([name,pass])=>{const div=document.createElement('div'),b=document.createElement('b');b.className=pass?'':'fail';b.textContent=pass?'Pass':'Fail';div.append(b,` · ${name}`);return div}));
 if(quality)$('checks').append('Synthetic checks only. Not a release qualification.');
}
const lineColors=['var(--gpu)','var(--cpu)','var(--power)'];
const maxima=[];
const y=(track,v)=>track*80+74-68*v/maxima[track];
function drawPhases(p){
 const spans=p.phases.length?p.phases:p.points.filter((row,i)=>!i||row[1]!==p.points[i-1][1]);
 const end=p.points.at(-1)[0],pixels=$('bands').clientWidth;
 spans.forEach(([t,phase],i)=>{
  const left=position(p,t), width=position(p,spans[i+1]?.[0]??end)-left;
  if(width<=0||!labels[phase])return;
  const band=document.createElement('span');band.title=labels[phase];
  band.style.left=left*100+'%';band.style.width=width*100+'%';band.style.color=colour[phase]||'var(--dim)';
  if(width*pixels>labels[phase].length*6+14)band.textContent=labels[phase];
  $('bands').append(band);
 });
}
function draw(p){
 const points=p.points, svg=$('plot');svg.replaceChildren();$('bands').replaceChildren();$('axis').replaceChildren();
 $('cursor').hidden=!points.length;$('scrub').hidden=!points.length;
 const divisions=$('timeline').clientWidth<440?3:6;
 function shape(kind,attrs){const el=document.createElementNS(svg.namespaceURI,kind);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);svg.append(el)}
 if(points.length){
  drawPhases(p);
  for(let i=0;i<=divisions;i++){
   const tick=document.createElement('span');tick.style.left=i/divisions*100+'%';tick.textContent=num(points.at(-1)[0]*i/divisions,points.at(-1)[0]<10?1:0)+'s';$('axis').append(tick);
   shape('path',{d:`M${640*i/divisions} 0V240`,stroke:'var(--line)','stroke-dasharray':'2 3'});
  }
 }
 const scales=[];
 channels().forEach(([field,label,unit,min=1],i)=>{
  const color=lineColors[i], bottom=74+80*i;
  maxima[i]=Math.max(min,...points.map(r=>Math.ceil(r[field]||0)));
  const channel=document.querySelectorAll('.channel')[i];channel.textContent=label;
  const scale=points.some(r=>r[field]!=null)?`0–${num(maxima[i])}${unit}`:'No data';
  channel.parentNode.querySelector('small').textContent=scale;scales.push(`${label} ${scale}`);
  shape('path',{d:`M0 ${bottom}H640`,stroke:'var(--line)'});
  let path='',area='',start,last;
  for(const row of points){
   if(row[field]==null){start=undefined;continue}
   const x=(640*position(p,row[0])).toFixed(2),v=y(i,row[field]).toFixed(2);
   if(start==null){if(last!=null)area+=`L${last} ${bottom}Z`;area+=`M${x} ${bottom}`;path+=`M${x} ${v}`;start=x}
   else path+=`L${x} ${v}`;
   area+=`L${x} ${v}`;last=x;
  }
  if(!path)return;
  shape('path',{d:area+`L${last} ${bottom}Z`,fill:color,opacity:.035});
  shape('path',{d:path,stroke:color,'stroke-width':1.35,'stroke-linejoin':'round','vector-effect':'non-scaling-stroke',fill:'none'});
 });
 svg.setAttribute('aria-label',scales.join(', '));
}
function show(i){
 const p=current(),r=p.points[i];if(!r)return;index=i;$('scrub').value=i;
 const [t,phase,gpu,cpu,w,free,clock,mem,temp,rx,tx]=r;
 $('cursor').style.left=100*position(p,t)+'%';$('time').textContent=num(t,1)+' s';$('duration').textContent=num(p.points.at(-1)[0],1)+' s';$('phase').textContent=labels[phase]||'Phase unavailable';
 channels().forEach(([field,,unit],j)=>{
  const v=r[field], dot=$('cursor').children[j];dot.hidden=v==null;
  if(!dot.hidden){dot.style.top=y(j,v)+'px';dot.style.background=lineColors[j]}
  $(['gpu','cpu','watts'][j]).textContent=v==null?'—':num(v,[3,14,15,18].includes(field)?1:0)+unit;
 });
 $('workers').hidden=!r[23];heat('cores',r[23]);heat('threads',r[24]);
 $('host').textContent=r[11]==null?'':`Server RSS ${num(r[11])} MiB · WSL available ${num(r[12])}/${num(r[13])} MiB · VRAM clock ${num(r[20])} MHz`+(r[19]==null?'':` · ${num(r[19])} timeslices/s · ${num(r[18],1)} ms/s scheduler wait`)+(r[21]?' · Power limited':'')+(r[22]?' · Heat limited':'');
 $('detail').textContent=`${num(free)} MiB free · ${num(clock)} MHz`+(mem==null?'':` · ${num(temp)} °C · Memory busy ${num(mem)}% · PCIe RX/TX ${num(rx)}/${num(tx)} MiB/s`);
}
function stop(){clearInterval(timer);timer=null;$('play').classList.remove('playing');$('play').textContent='Replay 4×'}
function seek(t){const pts=current().points;const i=pts.findIndex(r=>r[0]>=t);show(i<0?pts.length-1:i)}
$('play').onclick=()=>{if(timer){stop();return}const start=performance.now();paused=true;show(0);$('play').classList.add('playing');$('play').textContent='Pause';timer=setInterval(()=>{seek((performance.now()-start)/250);if(index===current().points.length-1)stop()},80)};
$('scrub').oninput=e=>{stop();paused=true;show(+e.target.value)};
$('timeline').onpointermove=e=>{if(timer||e.target===$('scrub')||!current().points.length)return;const rect=e.currentTarget.getBoundingClientRect();paused=true;seek((e.clientX-rect.left)/rect.width*current().points.at(-1)[0])};
$('timeline').onpointerleave=()=>{if(!timer&&current().status==='running'){paused=false;show(current().points.length-1)}};
function render(){
 $('state').textContent=({finished:'Complete',running:'Live',invalid:'Stopped',stale:'Stale · check process'})[data.status]||data.status||'No runs';$('state').dataset.live=data.status==='running';$('state').dataset.ok=data.status==='finished';
 $('state').dataset.stopped=data.status==='invalid';
 $('machine').textContent=data.model?`${data.model} · ${data.gpu} · ${num(data.window)} context`:'';
 $('demo').hidden=!data.demo;$('latest').hidden=!web||data.demo;$('content').hidden=!data.panels?.length;
 $('experiments').hidden=$('content').hidden;$('empty').hidden=!$('content').hidden;
 renderRuns();
 $('empty').textContent=data.runs.length?'Waiting for the first experiment…':'No runs recorded. Start a benchmark or open the synthetic demo.';
 $('status').textContent=data.demo?'':web?(chosen?'Viewing selected run':'Following newest run')+' · Read-only':'Saved snapshot';
 if($('content').hidden)return;
 compare();
 const p=current(), pos=data.panels.indexOf(p);$('panel').textContent=title(p);$('config').textContent=config(p);
 $('ordinal').textContent=`${pos+1} / ${data.panels.length}`;
 $('prev').disabled=pos===0;$('next').disabled=pos===data.panels.length-1;
 $('tiles').innerHTML=[['Decode',num(p.decode,1),'tok/s'],['Prefill',num(p.prefill),'tok/s'],['Follow-up',num(p.follow),'ms'],['Minimum free VRAM',num(p.free),'MiB']].map(([k,v,u])=>`<div><small>${k}</small><strong>${v} <span>${u}</span></strong></div>`).join('');
 $('legend').textContent=p.points.length&&!p.phases.length&&!p.points.some(r=>r[1])?'Legacy run · GPU samples only':'';
 $('sample').hidden=!p.points.length;
 $('hint').textContent=p.status==='invalid'?'Stopped. '+(p.insight||'This experiment is excluded from comparisons.'):p.hint?'Live · '+p.hint:p.status==='running'?'Live · waiting for a full measurement':data.demo?'':p.insight||'';
 $('play').disabled=p.points.length<2||p.status==='running';$('scrub').disabled=!p.points.length;$('scrub').max=Math.max(0,p.points.length-1);
 const recorded=data.panels.find(item=>item.deep);
 $('openTrace').hidden=!recorded||!!p.deep;
 $('openTrace').onclick=()=>{pick(recorded);$('deep').scrollIntoView()};
 traceView(p.deep);results(p);$('tiles').hidden=p.name.includes('-quality-')||[p.decode,p.prefill,p.follow,p.free].every(v=>v==null);$('workers').hidden=true;$('host').textContent='';
 draw(p);if(p.points.length)show(paused?Math.min(index,p.points.length-1):p.points.length-1);
 else{for(const id of ['time','phase','duration','gpu','cpu','watts','detail'])$(id).textContent='';$('phase').textContent=p.status==='running'?'Waiting for samples':'No samples recorded'}
 $('count').textContent=data.trials?`${data.decisions.length} / ${data.trials} candidates judged`:'Measurement only';
 $('decision').textContent=data.decisions.length?'Last decision: '+data.decisions.at(-1):'';
}
async function refresh(){
 clearTimeout(poll);
 // Drain the old response before requesting only the most recent selection.
 if(loading){queued=true;return}
 loading=true;queued=false;
 try{
  const res=await fetch('data'+(chosen?'?run='+encodeURIComponent(chosen):''),{cache:'no-store'});
  const body=await res.text();
  if(queued)return;
  if(!res.ok)throw Error();
  const switching=$('runs').hasAttribute('aria-busy');
  if(body===previous&&!switching&&!$('warn').textContent)return;
  const next=JSON.parse(body);
  if(next.selected!==data.selected||switching){
   stop();selected=next.selected===chosen?pendingPanel:'';paused=false;
   if(pendingPanel&&!desktop.matches)closeList();
   pendingPanel='';
  }
  if(chosen!==next.selected)chosen='';
  $('runs').removeAttribute('aria-busy');
  $('warn').textContent='';data=next;render();previous=body;
 }catch{
  if(queued)return;
  $('state').textContent='Disconnected';$('state').dataset.live=false;$('state').dataset.ok=false;
  $('warn').textContent='Showing the last snapshot. Reconnecting…';
 }finally{
  loading=false;
  if(queued)refresh();else poll=setTimeout(refresh,2000);
 }
}
function choose(run,panel=''){
 chosen=run;pendingPanel=panel;stop();
 $('runs').setAttribute('aria-busy','true');
 refresh();
}
$('latest').onclick=()=>{choose('');if(!desktop.matches)closeList()};
render();if(web&&!data.demo)poll=setTimeout(refresh,2000);
new ResizeObserver(()=>{if(!$('content').hidden)draw(current())}).observe($('timeline'));
