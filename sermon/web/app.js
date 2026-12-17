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
  current=id;loaded="";result=null;player.pause();player.removeAttribute("src");
  $("#alert").textContent="";$("#state").replaceChildren();
  $("#result").hidden=true;$("#intro").hidden=$("#archive").hidden=!!id;
  $("#detail").hidden=!id;$("#title").textContent="";
  history.replaceState(null,"",id?"#"+id:location.pathname);window.scrollTo(0,0);
  refresh();
}
async function upload(file){
  if(!file)return;
  $("#alert").textContent="Saving file locally …";
  try{const item=await request("?name="+encodeURIComponent(file.name),"POST",file);openJob(item.id)}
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
  if(show){tab(1);$("#check").checked=false;$("select").value=$("input[type=search]").value="";transcript();
    lines.get(row.id)?.scrollIntoView({block:"center"})}
  player.currentTime=row.start;player.play().catch(error);
}
function tab(i){
  panels.forEach((v,j)=>{$(v).hidden=i!==j;$$(".tabs button")[j].classList.toggle("on",i===j)});
}
$$(".tabs button").forEach((b,i)=>b.onclick=()=>tab(i));
$("#print").onclick=()=>window.print();
function transcript(){
  lines=new Map();const q=$("input[type=search]").value.toLowerCase(), lang=$("select").value;
  for(const row of result.rows){
    const text=$("#raw").checked?row.raw:row.text;
    if((lang&&row.lang!==lang)||($("#check").checked&&!row.review)||!text.toLowerCase().includes(q))continue;
    const line=el("div","","line"), button=el("button",clock(row.start)+"  "+row.lang.toUpperCase(),row.lang,()=>seek(row,false));
    button.title="Until "+clock(row.end)+" · Speaker "+(row.speaker||"unknown")+" · Lowest Whisper score in segment "+Math.round(row.confidence*100)+" %";
    if(row.review)button.append(el("span"," Review","badge"));
    line.append(button,el("span",text||"– no words recognized –"));lines.set(row.id,line);
  }
  $("#lines").replaceChildren(...(lines.size?lines.values():[el("p","No matches.")]));
}
$$(".tools input,.tools select").forEach(n=>n.oninput=transcript);
player.ontimeupdate=()=>{
  if(!result)return;
  playing?.classList.remove("playing");
  playing=lines.get(result.rows.find(r=>r.start<=player.currentTime&&r.end>player.currentTime)?.id);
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
  const {rows,duration,summary,references,warnings}=data;
  $("#result").hidden=false;
  player.src="/api/"+current+"/audio";
  $("#timeline").replaceChildren(...rows.map(r=>{
    const bar=el("button","",r.lang,()=>seek(r));bar.title=clock(r.start)+" · "+r.lang;
    bar.tabIndex=-1;bar.style.left=100*r.start/duration+"%";bar.style.width=100*(r.end-r.start)/duration+"%";return bar;
  }));
  $("#warnings").replaceChildren(...warnings.map(w=>el("p",w)));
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
  transcript();tab(0);
}
let tick=0;
async function refresh(){
  const t=++tick;
  try{
    const data=await request();if(t!==tick)return;
    $("#models").textContent=data.models+(data.voice?" · WeSpeaker":" · speaker matching off");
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
    const key=current+job.state;
    if(job.available&&loaded!==key){
      const d=await request("/"+current);if(t!==tick)return;
      render(d);loaded=key;
      if(job.state==="done")$("#state").textContent=clock(d.duration)+" · "+d.rows.length+" segments · "+d.rows.filter(r=>r.review).length+" to review";
      if(busy)$("#summary").querySelectorAll("button.primary,.edit").forEach(n=>n.remove());
    }
  }catch(e){error(e)}
}
openJob(location.hash.slice(1));setInterval(()=>{if(jobs.some(j=>["queued","running"].includes(j.state)))refresh()},2200);
