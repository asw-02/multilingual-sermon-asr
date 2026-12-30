"use strict";
const $=q=>document.querySelector(q), $$=q=>[...document.querySelectorAll(q)];
const player=$("audio"), panels=["#summary","#transcript","#exports"];
let current="", loaded="", result, jobs=[], last="", lines=new Map(), playing;
const clock=s=>[Math.floor(s/3600),Math.floor(s/60)%60,Math.floor(s)%60].map(n=>String(n).padStart(2,"0")).join(":");
function el(tag,text,cls,click){
  const n=document.createElement(tag); n.textContent=text;
  if(cls)n.className=cls;
  if(click)n.onclick=click;
  return n;
}
function error(e){$("#alert").textContent=e.message}
async function request(path="",method="GET",body){
  const headers={"X-Sermon":"local"};
  if(method==="PUT")headers["Content-Type"]="application/json";
  const r=await fetch("/api"+path,{method,headers,body});
  if(!r.ok)throw Error((await r.json()).detail||"Could not load data");
  return r.json();
}
function openJob(id){
  $("#view").value="sentences";$("#raw").checked=false;
  $("#check").checked=false;$("#lang").value=$("input[type=search]").value="";
  current=id;loaded="";result=null;player.pause();player.removeAttribute("src");
  $("#alert").textContent="";$("#state").replaceChildren();
  $("#result").hidden=true;$("#intro").hidden=$("#archive").hidden=!!id;
  $("#detail").hidden=!id;$("#title").textContent="";
  history.replaceState(null,"",id?"#"+id+(jump?.id===id?"@"+jump.time:""):location.pathname);window.scrollTo(0,0);
  refresh();
}
async function upload(file){
  if(!file)return;
  $("#alert").textContent="Saving file locally …";
  try{const item=await request("?name="+encodeURIComponent(file.name)+"&backend="+$("#backend").value+($("#tamil").value?"&tamil="+encodeURIComponent($("#tamil").value):""),"POST",file);openJob(item.id)}
  catch(e){error(e)}
  $("#file").value="";
}
$("#home").onclick=$(".back").onclick=()=>openJob("");
$("#new").onclick=$("#drop").onclick=()=>$("#file").click();
$("#file").onchange=e=>upload(e.target.files[0]);
for(const name of ["dragover","dragleave","drop"])document.addEventListener(name,e=>{
  e.preventDefault();$("#drop").classList.toggle("over",name==="dragover");
  if(name==="drop")upload(e.dataTransfer.files[0]);
});
async function remove(job){
  if(!confirm("Permanently delete the audio and results for “"+job.name+"”?"))return;
  try{await request("/"+job.id,"DELETE");await refresh()}catch(e){error(e)}
}
function seek(row,show=true){
  if(show){tab(1);$("#check").checked=false;$("#lang").value=$("input[type=search]").value="";transcript();
    lines.get(displayRows().find(r=>r.sources?.includes(row.id))?.id??row.id)?.scrollIntoView({block:"center"})}
  player.currentTime=row.start;player.play().catch(error);
}
function tab(i){
  panels.forEach((v,j)=>{$(v).hidden=i!==j;$$(".tabs button")[j].classList.toggle("on",i===j)});
}
$$(".tabs button").forEach((b,i)=>b.onclick=()=>tab(i));
$("#print").onclick=()=>window.print();
function processing(){
  return jobs.some(job=>job.id===current&&["running","queued"].includes(job.state));
}
function displayRows(){
  const view=$("#view").value;
  if($("#raw").checked||view==="rows"||!result.sentences)return result.rows;
  if(view==="sentences")return result.sentences;
  return result.paragraphs||result.reading||result.sentences;
}
// Build groups before applying filters. Filtering must not create artificial pairs.
function parallelGroups(rows){
  const blocks=[];
  let group;
  for(const row of rows){
    if(!group || row.start-group.end>6 || row.end-group.start>38 ||
       (row.lang==="ta" && group.de.length) ||
       (group[row.lang].length && row.speaker!==group[row.lang].at(-1).speaker)){
      group={start:row.start,ta:[],de:[]};blocks.push(group);
    }
    group[row.lang].push(row);group.end=row.end;
  }
  return blocks;
}
function columns(){
  const nodes=[];
  for(const group of parallelGroups(displayRows())){
    const block=el("div","","pair");
    let matches=0;
    for(const lang of ["ta","de"]){
      const cell=el("div","","side");
      for(const row of group[lang]){
        const line=lines.get(row.id);
        if(line){cell.append(line);matches++}
      }
      if(!cell.children.length)cell.append(el("span","—","meta"));
      block.append(cell);
    }
    if(matches)nodes.push(block);
  }
  return nodes;
}
function editRow(row,line){
  const id=current, input=el("textarea","");
  input.value=row.text;input.rows=4;
  const box=el("div","","correction");
  box.append(input,el("button","Save","primary",async()=>{
    try{
      const data=await request("/"+id+"/rows/"+row.id,"PUT",JSON.stringify({text:input.value,original:row.text}));
      if(id===current){
        const position=player.currentTime;
        render(data);tab(1);player.currentTime=position;
        lines.get(row.id)?.scrollIntoView({block:"center"});
      }
    }catch(e){window.alert(e.message)}
  }),el("button","Cancel","",transcript));
  line.lastChild.replaceWith(box);input.focus();
}
function transcript(){
  if($("#raw").checked)$("#view").value="rows";
  $("#view").disabled=$("#raw").checked||!result.sentences;
  const detailed=displayRows()===result.rows;
  const parallel=$("#view").value==="parallel";
  $("#lines").classList.toggle("parallel",parallel);
  $("#hint").textContent=parallel ? "Tamil and German grouped by timing. Pairs are not verified translations." :
     $("#view").value==="reading" ? "Rapid exchanges are grouped into paragraphs by speaker. Select any timestamp to listen." : "";
  lines=new Map();const q=$("input[type=search]").value.toLowerCase(), lang=$("#lang").value;
  for(const row of displayRows()){
    const text=$("#raw").checked?row.raw:row.text;
    if((lang&&row.lang!==lang)||($("#check").checked&&!row.review)||!text.toLowerCase().includes(q))continue;
    const line=el("div","","line"), button=el("button",clock(row.start)+"  "+row.lang.toUpperCase(),row.lang,()=>seek(row,false));
    button.title="Until "+clock(row.end)+" · Speaker "+(row.speaker||"unknown")+" · Lowest Whisper score in segment "+Math.round(row.confidence*100)+" %";
    if(row.review)button.append(el("span"," Review","badge"));
    const content=el("div",text||"– no words recognized –");
    content.lang=row.lang;
    if(detailed){
      const meta=el("details","","trace");
      meta.append(el("summary",button.title));
      if(row.decoder)meta.append(el("p","V11 E3 · "+row.decoder+" · "+row.device.toUpperCase(),"meta"));
      if(row.alternative)meta.append(el("p","Second pass · "+row.alternative,"meta"));
      for(const p of row.parts||[]){
        const score=pair=>["TA","DE"].map((k,i)=>k+" "+(100*pair[i]).toFixed(1)+"%").join(" · ");
        const hint=p.context?" · Context "+score(p.context):"";
        meta.append(el("button",clock(p.start)+" · "+score(p.scores)+hint,"",()=>seek(p,false)));
      }
      content.append(meta);
      if(!$("#raw").checked&&!processing())content.append(el("button","Edit text","edit",()=>editRow(row,line)));
    }
    const times=el("div","","times");
    times.append(button);
    for(const start of row.marks?.slice(1)||[]){
      times.append(el("button",clock(start),row.lang,()=>seek({start},false)));
    }
    line.append(times,content);lines.set(row.id,line);
  }
  $("#lines").replaceChildren(...(lines.size?(parallel?columns():lines.values()):[el("p","No matches.")]));
}
$$(".tools input,.tools select").forEach(n=>n.oninput=transcript);
function containsTime(row,time){
  return (row.ranges||[[row.start,row.end]]).some(([a,b])=>a<=time&&time<b);
}
player.ontimeupdate=()=>{
  if(!result)return;
  playing?.classList.remove("playing");
  playing=lines.get(displayRows().find(r=>containsTime(r,player.currentTime))?.id);
  playing?.classList.add("playing");
};
async function retry(){
  try{await request("/"+current+"/summary","POST");openJob(current)}catch(e){error(e)}
}
function editSummary(){
  const box=el("div","","card editor"),fields={};
  for(const [key,label] of Object.entries({topic_de:"Topic (German)",topic_ta:"Topic (Tamil)",ta:"Tamil",de:"German"})){
    const field=el("label",label),input=el("textarea","");
    input.rows=key.startsWith("topic")?2:6;input.value=result.summary?.[key]||"";
    fields[key]=input;field.append(input);box.append(field);
  }
  const id=current;
  box.append(el("button","Save","primary",async()=>{
    const body=Object.fromEntries(Object.entries(fields).map(([k,v])=>[k,v.value]));
    try{
      const saved=await request("/"+id+"/summary","PUT",JSON.stringify(body));
      if(id===current)render(saved);
    }catch(e){window.alert(e.message)}
  }),el("button","Cancel","",()=>render(result)));
  $("#summary").replaceChildren(box);
}
function render(data){
  result=data;
  if(!data.sentences)$("#view").value="rows";
  else if(!loaded)$("#view").value=data.reading?"reading":"sentences";
  $("#view option[value=reading]").disabled=!data.reading;
  const {rows,duration,summary,references,warnings}=data;
  $("#result").hidden=false;
  player.src="/api/"+current+"/audio";
  $("#timeline").replaceChildren(...rows.map(r=>{
    const bar=el("button","",r.lang,()=>seek(r));bar.title=clock(r.start)+" · "+r.lang;
    bar.tabIndex=-1;bar.style.left=100*r.start/duration+"%";bar.style.width=100*(r.end-r.start)/duration+"%";return bar;
  }));
  $("#warnings").replaceChildren(...warnings.map(w=>el("p",w)));
  if(data.summary_stale){
    $("#warnings").append(el("p","The transcript changed after this summary was generated."));
    if(!data.edited)$("#warnings").append(el("button","Refresh summary","primary",retry));
  }
  const card=el("div","","card");card.append(el("h2","Bible references"));
  card.append(el("p",references.length?"Select a timestamp to check a detected reference. Verse ranges follow the Schlachter 2000 edition.":"No references detected.","meta"));
  for(const ref of references){
    const block=el("div","","refs");
    block.append(el("b",ref.de+" · "+ref.ta));
    if(!ref.valid||ref.inferred)block.append(el("span",ref.valid?" Inferred · review":" Invalid reference · review","badge"));
    for(const id of ref.evidence){
      const r=rows.find(x=>x.id===id);if(r)block.append(el("button",clock(r.start),"",()=>seek(r)));
    }
    card.append(block);
  }
  $("#summary").replaceChildren(card);
  if(summary){
    $("#summary").append(el("p",data.edited?"Edited version":"Automatic draft · check against the recording","badge"),el("h2",summary.topic_de),el("h3",summary.topic_ta));
    const grid=el("div","","grid");
    for(const lang of ["ta","de"]){
      const box=el("div","","card");box.lang=lang;
      box.append(el("b",lang==="ta"?"Tamil":"German",lang),el("p",summary[lang]));
      grid.append(box);
    }
    $("#summary").append(grid);
  }else $("#summary").append(el("button","Generate summary","primary",retry));
  $("#summary").append(el("p",data.models,"meta"),el("button","Edit topic and summary","edit",editSummary));
  $("#exports").replaceChildren(...Object.entries({"md":"Sermon with summary · Markdown","json":"All data · JSON","ta.txt":"Tamil · Text","de.txt":"German · Text","srt":"Both languages · SRT","ta.srt":"Tamil · SRT","de.srt":"German · SRT"}).map(([k,v])=>{
    const a=el("a",v+" ↓");a.href="/api/"+current+"/export/"+k;return a;
  }));
  if(data.pipeline===3 && data.websiteVersion) websitePanel(data,current);
  transcript();tab(0);
}
let tick=0;
async function refresh(){
  const t=++tick;
  try{
    const data=await request();if(t!==tick)return;
    if(!$("#backend").dataset.ready){
      $("#tamil").replaceChildren(...Object.entries(data.tamil_models).map(([v,label])=>{
        const option=el("option",label);option.value=v;return option;
      }));
      $("#tamil").value=data.tamil;
      $("#tamilLabel").hidden=false;
      $("#backendLabel").hidden=!data.parakeet;
      $("#backend").options[0].textContent="Whisper "+data.whisper;
      $("#backend").value=data.backend;
      $("#backend").dataset.ready="1";
    }
    const showModels=()=>{
      const ta=$("#tamil").value;
      $("#models").textContent=[
        $("#backend").selectedOptions[0]?.textContent,
        "TA · "+data.tamil_models[ta],
        ta!=="whisper"&&data.has_cadence?"Cadence-Fast":"",
        data.models.includes(" · NLLB · ")?"NLLB":"",
        data.models.split(" · ").at(-1),
        data.voice?"WeSpeaker":"speaker matching off"
      ].filter(Boolean).join(" · ");
    };
    $("#tamil").onchange=$("#backend").onchange=showModels;
    showModels();
    jobs=data.jobs;
    if(!current){
      if(last===JSON.stringify(jobs))return;last=JSON.stringify(jobs);
      $("#jobs").replaceChildren(...jobs.map(j=>{
        const item=el("div","","item");
        item.append(el("button",j.name,"",()=>openJob(j.id)),el("span",j.stage,"meta"));
        if(["done","error"].includes(j.state))item.append(el("button","Delete","remove",()=>remove(j)));
        return item;
      }));
      if(!jobs.length)$("#jobs").append(el("p","No recordings yet.","meta"));
      return;
    }
    const job=jobs.find(j=>j.id===current);
    if(!job){openJob("");return}
    $("#title").textContent=job.name;
    const busy=["running","queued"].includes(job.state);
    if(busy){
      const p=el("progress","");p.max=100;p.value=job.progress;
      $("#state").replaceChildren(job.stage+" · "+job.progress+" %",p);
    }else if(job.state==="error")$("#state").textContent=job.stage;
    const key=current+job.state+job.version;
    if(job.available&&loaded!==key){
      const d=await request("/"+current);if(t!==tick)return;
      const wasReading=!!result&&!$("#transcript").hidden;
      const position=player.currentTime;
      const wasPlaying=!player.paused;
      if(!result?.sentences&&d.sentences)$("#view").value="sentences";
      if(!result?.reading&&d.reading&&$("#view").value==="sentences")$("#view").value="reading";
      render(d);loaded=key;
      if(wasReading)tab(1);
      if(position>0)player.currentTime=position;
      if(wasPlaying)player.play().catch(error);
      if(jump && jump.id===current){
        const row=displayRows().find(r=>containsTime(r,jump.time))||displayRows().find(r=>r.start>jump.time);
        if(row){
          tab(1);player.currentTime=jump.time;
          lines.get(row.id)?.scrollIntoView({block:"center"});
        }
        jump=null;
      }
      if(job.state==="done")$("#state").textContent=clock(d.duration)+" · "+d.rows.length+" segments · "+d.rows.filter(r=>r.review).length+" to review";
      if(job.state==="done"&&d.tamil_backend==="v11"){
        const counts=["sermon","general"].filter(profile=>d.rows.some(r=>r.decoder===profile)).map(profile=>d.rows.filter(r=>r.decoder===profile).length+" "+profile);
        $("#state").append(" · V11 E3 · "+counts.join(" / "));
      }
      if(busy)$("#result").querySelectorAll("button.primary,.edit").forEach(n=>n.remove());
    }
  }catch(e){error(e)}
}
function openLink(){
  const [id,seconds]=location.hash.slice(1).split("@");
  const t=Number(seconds);
  jump=Number.isFinite(t)&&t>=0?{id,time:t}:null;
  openJob(/^[0-9a-f]{32}$/.test(id)?id:"");
}
let jump=null;
addEventListener("hashchange",openLink);
openLink();setInterval(()=>{if(jobs.some(j=>["queued","running"].includes(j.state)))refresh()},2200);


async function downloadWebsite(path,name,status,body){
  status.textContent="Processing locally … Keep this tab open. Previously computed vectors will be reused.";
  try{
    const response=await fetch(path,{method:"POST",headers:{"X-Sermon":"local","Content-Type":"application/json"},body});
    if(!response.ok){
      const detail=(await response.json()).detail;
      throw Error(typeof detail==="string"?detail:"Please check the request.");
    }
    const a=el("a","");
    a.download=name;a.href=URL.createObjectURL(await response.blob());a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000);
    status.textContent="Download started. Keep the file private and check it in the website admin.";
  }catch(e){status.textContent=e.message}
}

function websitePanel(data,id){
  const box=el("div","","website"),label=el("label",""),confirmed=el("input","");
  confirmed.type="checkbox";
  label.append(confirmed," I checked the transcript, timing, Bible references and summary against this recording.");
  const status=el("p","");status.setAttribute("role","status");
  const button=el("button","Download website JSON","primary",async()=>{
    button.disabled=confirmed.disabled=true;
    await downloadWebsite("/api/"+id+"/website?reviewed=true&version="+data.websiteVersion,"sermon.json",status);
    confirmed.checked=confirmed.disabled=false;
  });
  const uncertain=data.rows.filter(row=>row.review).length;
  const blocked=data.summary_stale||data.references.some(ref=>!ref.valid||!ref.evidence.length);
  if(blocked)status.textContent="Check invalid Bible references and refresh any outdated summary first.";
  confirmed.disabled=!!blocked;
  button.disabled=true;
  confirmed.onchange=()=>{button.disabled=!confirmed.checked};
  box.append(el("b","Website export"),el("p",uncertain+" segments flagged for review · "+
    data.references.length+" references · "+(data.summary?"Bilingual summary":"No summary")+" · No chapters"),
    label,button,status);
  $("#exports").prepend(box);
}

$("#songs").onchange=()=>{
  const file=$("#songs").files[0];
  $("#processSongs").disabled=!file||file.size>8*1024*1024;
  $("#songProgress").textContent=file&&file.size>8*1024*1024?"Maximum request size is 8 MiB.":"";
};
$("#processSongs").onclick=async()=>{
  const file=$("#songs").files[0];
  if(!file)return;
  $("#songs").disabled=$("#processSongs").disabled=true;
  const batch=file.name.match(/^songs-request-([a-f0-9]{64})\.json$/);
  const name=batch?"songs-result-"+batch[1]+".json":"songs-result.json";
  await downloadWebsite("/api/website/songs",name,$("#songProgress"),file);
  $("#songs").disabled=$("#processSongs").disabled=false;
};
