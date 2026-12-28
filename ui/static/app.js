'use strict';
const $ = id => document.getElementById(id);
const icons = {
 home:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 layers:'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
 scan:'M3 8V4a1 1 0 011-1h4 M16 3h4a1 1 0 011 1v4 M21 16v4a1 1 0 01-1 1h-4 M8 21H4a1 1 0 01-1-1v-4 M3 12h18 M9 8h6 M9 16h6',
 lab:'M9 3h6 M10 3v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3 M8 14h8 M11 17h1',
 records:'M5 5h13a2 2 0 012 2v13H6a2 2 0 01-2-2V5a2 2 0 012-2h11 M8 10h8 M8 14h6',
 study:'M3 3v18h18 M8 16v-5 M13 16V6 M18 16V9',
 chip:'M5 5h14v14H5z M9 9h6v6H9z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M2 15h3 M19 9h3 M19 15h3',
 shield:'M12 2l8 4v6q0 7-8 10-8-3-8-10V6z M8.5 12l2.5 2.5 5-5',
 menu:'M3 6h18 M3 12h18 M3 18h18',
 help:'M22 12a10 10 0 11-20 0 10 10 0 1120 0 M9 9a3 3 0 116 0c0 2-3 2-3 5 M12 17h.01',
 info:'M22 12a10 10 0 11-20 0 10 10 0 1120 0 M12 11v6 M12 7h.01',
 right:'M5 12h14 M13 6l6 6-6 6', plus:'M12 5v14 M5 12h14', x:'M6 6l12 12 M6 18L18 6',
 upload:'M12 16V3 M6 9l6-6 6 6 M3 15v5h18v-5', download:'M12 3v13 M6 10l6 6 6-6 M3 17v4h18v-4',
 grid:'M3 3h18v18H3z M9 3v18 M15 3v18 M3 9h18 M3 15h18',play:'M6 4l13 8-13 8z',
 search:'M17 10a7 7 0 11-14 0 7 7 0 1114 0 M15.5 15.5L21 21',
 refresh:'M20 6v5h-5 M4 18v-5h5 M20 11A8 8 0 006 6 M4 13a8 8 0 0014 5',
 users:'M13 8a4 4 0 11-8 0 4 4 0 118 0 M2 21v-2q0-4 7-4t7 4v2 M17 5a4 4 0 010 7 M19 16q3 1 3 5',
 photo:'M3 4h18v16H3z M3 17l5-5 4 4 4-5 5 6 M10 9a1.4 1.4 0 11-2.8 0 1.4 1.4 0 112.8 0',
 zoom:'M17 10a7 7 0 11-14 0 7 7 0 1114 0 M15 15l6 6 M7 10h6 M10 7v6',
 check:'M5 12l5 5L20 7', send:'M3 4l19 8-19 8 4-8z M7 12h15',
 waves:'M3 7q3-3 6 0t6 0 6 0 M3 12q3-3 6 0t6 0 6 0 M3 17q3-3 6 0t6 0 6 0',
};
function icon(key) {
 return `<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[key]}"/></svg>`;
}
const esc = v => String(v ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (n,d=2) => n==null ? '—' : Number(n).toFixed(d);
const date = iso => new Date(iso).toLocaleString('sv-SE',{hour12:false}).slice(0,16);
const methodName = rec => rec.version.startsWith('dct')?'DCT-QIM':rec.version.split('/')[0].toUpperCase();
const recordUrl = id => '/copy?id='+id;
const download = (url,label='下载副本') => `<a class="btn" href="${esc(url)}&amp;download=1" download>${icon('download')}${label}</a>`;
const pages = {home:'系统概览',issue:'水印嵌入',verify:'提取与溯源',lab:'鲁棒性测试',records:'分发记录',study:'实验分析'};
let info, study, records=[], recPage=0, verifyFile, sourceFile, sourceMode='sample', lastIssued;
let currentTab='compare', labId='', labData={}, running=false, cancel=false, issuing=false, verifying=false;
let toastTimer;
const localUrls = {};
function localUrl(key,file) {
 if(localUrls[key])URL.revokeObjectURL(localUrls[key]);
 localUrls[key]=URL.createObjectURL(file);
 return localUrls[key];
}
function toast(msg) {
 $('toast').textContent=msg; $('toast').hidden=false;
 clearTimeout(toastTimer); toastTimer=setTimeout(()=>$('toast').hidden=true,4500);
}
function note(key,text='',error=false) {
 $(key+'-note').textContent=text; $(key+'-note').classList.toggle('bad',error);
}
function modal(title,body,wide=false) {
 $('modal-title').textContent=title; $('modal-body').innerHTML=body;
 $('modal').classList.toggle('wide',wide); $('modal').showModal(); $('modal').scrollTop=0;
}
async function api(name,fields) {
 const opts={};
 if(fields){
   const body=new FormData();
   for(const [key,value] of Object.entries(fields)) if(value!=null)body.append(key,value);
   Object.assign(opts,{method:'POST',headers:{'X-RS-Local':'1'},body});
 }
 let res;
 try{res=await fetch('/api/'+name,opts)}catch{throw Error('连接中断。请确认本机服务仍在运行，重新分发前请先检查记录。')}
 const data=await res.json().catch(()=>({error:'请求未能完成，请检查图像大小或终端信息。'}));
 if(!res.ok||data.error)throw Error(data.error);
 return data;
}
function imageBox(id,title,url,caption='',empty='等待生成',alt='') {
 $(id).innerHTML=`<div class="photo-title">${esc(title)}</div>`+
  (url?`<button class="picture" type="button" data-zoom="${esc(title)}" aria-label="放大${esc(title)}"><img src="${esc(url)}" alt="${esc(title)}"><span>${icon('zoom')}</span></button>`:
  `<div class="placeholder">${icon('photo')}<span>${esc(empty)}</span></div>`)+
  `<small class="caption" title="${esc(caption)}">${esc(caption)}</small>`;
 const img=$(id).querySelector('img');
 if(img) img.onerror=()=>imageBox(id,title,null,'',alt||'图像读取失败');
}
function empty(ic,title,subtitle,actions='') {
 return `<div class="empty"><span class="empty-icon">${icon(ic)}</span><b>${title}</b><p>${subtitle}</p>${actions}</div>`;
}
function stats(items) {
 return `<div class="stats">${items.map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join('')}</div>`;
}
function kv(items) {
 return `<dl>${items.map(([k,v])=>`<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`;
}
function table(head,rows) {
 return `<div class="scroll"><table><thead><tr>${head.map(v=>`<th>${v}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function nav(open) {
 $('rail').classList.toggle('open',open); $('shade').hidden=!open;
}
function route(){
 let [key,subpage]=location.hash.slice(1).split('/');
 if(!Object.hasOwn(pages,key))key='home';
 for(const id in pages)$(id).hidden=id!==key;
 $('title').textContent=pages[key]; document.title=pages[key]+' · RS-WaterNet';
 for(const a of $('nav').querySelectorAll('a'))a.classList.toggle('active',a.hash==='#'+key);
 nav(false); window.scrollTo(0,0); requestAnimationFrame(()=>window.scrollTo(0,0));
 if(key==='records'||key==='home'||key==='lab')reloadRecords().catch(e=>toast(e.message));
 if(key==='lab')labTab(['cases','compare'].includes(subpage)?subpage:'personal',false);
 if(key==='verify')shortcuts();
 if(key==='study')renderStudy();
}
async function reloadRecords(){
 records=(await api('records')).records;
 overview(); historyTable(); labSelect();
}
function overview(){
 const blocks=[
 ['send','累计分发',records.length,'份','records'],
 ['users','登记接收方',new Set(records.map(r=>r.recipient)).size,'个','records'],
 ['photo','已分发原图',new Set(records.map(r=>r.source_sha)).size,'张','records'],
 ['lab','失真测试条件',Object.keys(info.conditions).length,'种','lab']];
 $('overview-counts').innerHTML=blocks.map(([ic,name,val,unit,target])=>`<a class="count" href="#${target}"><span class="tile">${icon(ic)}</span><div><small>${name}</small><div><b>${val}</b> ${unit}</div></div></a>`).join('');
 $('recent').innerHTML=records.length?table(['水印编号','接收方','分发时间'], records.slice(0,4).map(r=>[
  `<button class="link mono" data-detail="${r.identifier}">${r.identifier}</button>`,
  `<span class="clip" title="${esc(r.recipient)}">${esc(r.recipient)}</span>`,date(r.issued_utc).slice(5)])):
  empty('records','暂无分发记录','生成的水印副本将在这里显示。','<a href="#issue">创建第一份副本 →</a>');
 const d=study?.groups.test[0];
 $('overview-study').innerHTML=d?`<div class="pair quality"><div><small>PSNR</small><b>${fmt(d.psnr)} <small>dB</small></b></div><div><small>SSIM</small><b>${fmt(d.ssim,4)}</b></div></div>`+
 ['png','jpeg70'].map(k=>`<div class="barline"><span>${k==='png'?'PNG':'JPEG 70'} 恢复率</span><b>${fmt(d.stats[k].rate)}%</b></div><div class="bar"><div style="width:${d.stats[k].rate}%"></div></div>`).join(''):
 '暂时无法读取历史报告';
}
function historyTable(){
 const q=$('query').value.trim().toLowerCase();
 const rows=records.filter(r=>[r.identifier,r.recipient,r.source].some(v=>v.toLowerCase().includes(q)));
 const n=10,total=Math.ceil(rows.length/n);
 recPage=Math.max(0,Math.min(recPage,total-1));
 $('record-total').textContent=rows.length+' 份';
 $('history').innerHTML=rows.length?table(['水印编号','接收方','算法','分发时间','状态','操作'],rows.slice(n*recPage,n*(recPage+1)).map(r=>[
  `<button class="link mono" data-detail="${r.identifier}">${r.identifier}</button>`,
  `<span class="clip" title="${esc(r.recipient)}">${esc(r.recipient)}</span>`,methodName(r),date(r.issued_utc),'<span class="pill ok">有效</span>',
  `<div class="actions"><button class="link" data-detail="${r.identifier}">详情</button><a href="${recordUrl(r.identifier)}&amp;download=1" download>下载</a><button class="link" data-test="${r.identifier}">测试</button></div>`])):
  empty('records',q?'无匹配记录':'暂无分发记录',q?'请检查编号、接收方或文件名。':'请先在水印嵌入页面生成副本。');
 $('pager').innerHTML=total>1?`<button class="btn" id="prev" ${recPage?'':'disabled'}>上一页</button> ${recPage+1} / ${total} <button class="btn" id="next" ${recPage+1<total?'':'disabled'}>下一页</button>`:'';
}
function recordDetail(id){
 const r=records.find(r=>r.identifier===id);
 if(!r)return;
 modal('分发记录 · '+id,kv([['接收方',r.recipient],['分发时间',date(r.issued_utc)],['原图文件',r.source],['算法与强度',methodName(r)+' / '+r.strength],['登记版本',r.version],['原图 SHA-256',r.source_sha],['副本 SHA-256',r.copy_sha]])+
  `<div class="buttons">${download(recordUrl(id))}<button class="btn primary" data-test="${id}">鲁棒性测试</button></div>`);
}

function validateFile(file){
 if(!file||!file.size||file.size>16*1024*1024)throw Error('请选择不超过 16 MB 的非空 JPG 或 PNG 图片。');
 if(!['image/png','image/jpeg'].includes(file.type)&&!/\.(png|jpe?g)$/i.test(file.name))throw Error('请提供 PNG 或 JPEG 图片。');
}
function dropZone(id,fn) {
 const box=$(id+'-drop'), input=$(id+'-file');
 const select=file=>{
   if(!file||input.disabled)return;
   try{validateFile(file);fn(file)}
   catch(e){
    if(id==='source'){sourceFile=null;renderSource();note('issue',e.message,true)}
    else {verifyFile=null;$('verify-preview').replaceChildren();resetVerdict();note('verify',e.message,true)}
   }
 };
 input.onchange=()=>{select(input.files[0]);input.value=''};
 box.ondragover=e=>{e.preventDefault();box.classList.add('drag')};
 box.ondragleave=()=>box.classList.remove('drag');
 box.ondrop=e=>{e.preventDefault();box.classList.remove('drag');select(e.dataTransfer.files[0])};
}
function renderSource() {
 if(issuing)return;
 $('samples').hidden=sourceMode!=='sample'; $('source-drop').hidden=sourceMode==='sample';
 for(const b of $('source-mode').children)b.classList.toggle('active',b.dataset.mode===sourceMode);
 for(const b of $('thumbs').children)b.classList.toggle('selected',b.dataset.key===$('sample').value);
 if(sourceMode==='sample'){
  const s=info.samples.find(v=>v.key===$('sample').value);
  imageBox('cover','原始图像',s?'/sample?id='+s.key:null,s?.name);
 }else imageBox('cover','原始图像',sourceFile?localUrls.source:null,sourceFile?.name,'请上传原图');
 clearIssue();
}
function clearIssue() {
 if(issuing)return;
 imageBox('marked','水印副本',null,'','等待嵌入水印');
 $('issue-result').innerHTML='<div class="tip">'+icon('info')+'接收方名称仅保存在本机登记库中。影像内嵌入的是经 BCH 编码的随机编号。</div>';
 $('method-note').textContent={v1:'默认模型 · 神经网络嵌入与盲提取',v2:'纹理加权 · 与 V1 使用相同权重',dct:'传统对照 · DCT 量化索引调制，使用 CPU'}[$('method').value];
 note('issue'); $('issue-btn').disabled=false;
}
function issueLock(on) {
 issuing=on;
 for(const element of $('issue-form').querySelectorAll('input,select,button'))element.disabled=on;
 if(!info.samples.length)$('source-mode').firstElementChild.disabled=true;
}
async function issue(e){
 e.preventDefault(); if(issuing||$('issue-btn').disabled)return;
 const recipient=$('who').value.trim();
 if(!recipient)return note('issue','请填写接收方名称。',true);
 const args={recipient,method:$('method').value,token:crypto.randomUUID()};
 if(sourceMode==='sample')args.sample=$('sample').value;
 else if(sourceFile)args.file=sourceFile;
 else return note('issue','请先选择原图。',true);
 issueLock(true); note('issue','正在嵌入、存盘并盲提取自检…');
 let done=false;
 try{
  const a=await api('issue',args);
  const r=a.record,id=r.identifier; lastIssued=id; done=true;
  if(sourceMode==='upload')imageBox('cover','原始图像','/source?id='+id,r.source);
  imageBox('marked','水印副本',recordUrl(id),id+'.png');
  $('issue-result').innerHTML=`<div class="result-head"><span class="pill ok">${icon('check')} 自检通过</span><strong>${esc(r.recipient)}</strong><span class="mono">${id}</span></div>`+
   stats([[term('PSNR'),a.metrics_error?'—':(a.psnr==null?'∞':fmt(a.psnr))+' dB'],[term('SSIM'),fmt(a.ssim,4)],['分发与自检',fmt(a.ms,1)+' ms']])+
   `<div class="buttons">${download(recordUrl(id))}<button class="btn" id="issue-slide">滑动对比</button><button class="btn" id="residual">局部与残差</button><button class="btn" id="code-view">查看编码</button><button class="btn primary" data-test="${id}">鲁棒性测试 ${icon('right')}</button></div>`;
  $('issue-slide').onclick=()=>slider('/source?id='+id,recordUrl(id),'原始图像','水印副本');
  $('code-view').onclick=()=>encoding(id,a.target);
  $('residual').onclick=()=>residual(id).catch(e=>toast(e.message));
  note('issue',a.metrics_error?'已登记，画质指标计算失败。':'已登记。更换接收方可继续分发。');
  reloadRecords().catch(e=>toast(e.message));
 }catch(err){note('issue',err.message,true)}
 finally{issueLock(false);$('issue-btn').disabled=done}
}
async function residual(id){
 const images=await Promise.all(['/source?id='+id,recordUrl(id)].map(async src=>{
  const img=new Image();img.src=src;await img.decode();return img;
 }));
 modal('同位置局部对比 · '+id,`<div class="gain"><span>点击原图同步定位，绝对差按通道放大。</span><label>残差倍数 <input id="gain" type="range" min="1" max="60" value="20"></label><output id="gain-value">20×</output></div>
 <div class="triplet crop">${['原图 · 点击定位','水印副本','绝对残差'].map((n,i)=>`<div><h4>${n}</h4><canvas width="1024" height="1024" id="full${i}"></canvas><canvas width="160" height="160" id="part${i}"></canvas></div>`).join('')}</div><small id="position"></small>`,true);
 const ctx=[0,1,2].map(i=>$('full'+i).getContext('2d',{willReadFrequently:true}));
 images.forEach((img,i)=>ctx[i].drawImage(img,0,0,1024,1024));
 const a=ctx[0].getImageData(0,0,1024,1024),b=ctx[1].getImageData(0,0,1024,1024);
 const base=new Uint8ClampedArray(a.data.length);
 for(let i=0;i<base.length;i++)if(i%4!==3)base[i]=Math.abs(a.data[i]-b.data[i]);
 let cx=512,cy=512;
 function updateGain(){
  const k=Number($('gain').value);
  $('gain-value').textContent=k+'×';
  for(let i=0;i<base.length;i++)if(i%4!==3)a.data[i]=base[i]*k;
  ctx[2].putImageData(a,0,0);region(cx,cy);
 }
 $('gain').oninput=updateGain;
 function region(x,y){
  cx=x;cy=y;
  x=Math.max(0,Math.min(Math.round(x)-80,864)); y=Math.max(0,Math.min(Math.round(y)-80,864));
  ctx[0].drawImage(images[0],0,0,1024,1024);
  ctx.forEach((c,i)=>$('part'+i).getContext('2d').drawImage(c.canvas,x,y,160,160,0,0,160,160));
  ctx[0].strokeStyle='#18ffce';ctx[0].lineWidth=6;ctx[0].strokeRect(x,y,160,160);
  $('position').textContent='选区左上角 ('+x+', '+y+')  ·  160 × 160 px';
 }
 $('full0').onclick=e=>region(e.offsetX*1024/e.target.clientWidth,e.offsetY*1024/e.target.clientHeight);updateGain();
}
function resetVerdict() {
 $('verdict').innerHTML=empty('scan','等待提取','无需原图、原始编号或接收方信息。')+
  '<div class="steps">图像解码 <span>→</span> BCH 纠错 <span>→</span> 登记查询 <span>→</span> 摘要比对</div>';
 note('verify');
}
function shortcuts(){
 $('verify-shortcuts').innerHTML=(lastIssued?'<button type="button" class="link" id="latest">使用本次分发副本</button>':'')+
 (info.samples.length?'<button type="button" class="link" id="negative">使用未嵌入原图</button>':'');
 if($('latest'))$('latest').onclick=()=>importVerify(recordUrl(lastIssued),'副本.png');
 if($('negative'))$('negative').onclick=()=>importVerify('/sample?id='+$('sample').value,'内置样例原图.png');
}
function setVerify(file){
 if(verifying)return;
 verifyFile=file;
 $('verify-drop').classList.remove('tall');$('verify-drop').classList.add('mini');
 imageBox('verify-preview','待检文件',localUrl('verify',file),file.name);
 resetVerdict();
}
async function importVerify(url,name){
 if(verifying)return toast('请等待当前提取完成。');
 try{
   const res=await fetch(url);
   if(!res.ok)throw Error('无法读取图像。');
   const blob=await res.blob();
   setVerify(new File([blob],name,{type:blob.type}));
   location.hash='verify';
 }catch(err){toast(err.message)}
}
async function verify(e){
 e.preventDefault(); if(verifying)return;
 if(!verifyFile)return note('verify','请先选择待检图像。',true);
 verifying=true; resetVerdict(); note('verify','正在解码并核对登记库…');
 const lock=on=>$('verify-form').querySelectorAll('input,select,button').forEach(v=>v.disabled=on);
 lock(true);
 try{
  const data=await api('verify',{method:$('decoder').value,file:verifyFile});
  const r=data.record;
  const style=r?(data.review?'warn':'ok'):'neutral';
  const text=!r?data.reason:(data.review?'编号命中，文件摘要不同。请人工复核传播过程。':'编号和文件摘要均与登记副本一致。');
  $('verdict').innerHTML=`<div class="verdict ${style}">${icon(style==='ok'?'shield':'info')}<div><h3>${data.status}</h3><p>${esc(text)}</p></div></div>`+
    (r?kv([['水印编号',r.identifier],['登记接收方',r.recipient],['分发时间',date(r.issued_utc)],['登记算法',methodName(r)+' / '+r.strength],['BCH 纠错',data.corrected+' 位'],['文件摘要',data.review?'不一致':'一致']]):
     data.details.map(d=>`<p class="reason">${decoderName(d)} · ${esc(d.reason||'结果冲突')}</p>`).join(''))+
    `<details><summary>技术详情 · ${data.ms} ms</summary>${kv([['待检 SHA-256',data.sha],...(r?[['登记 SHA-256',r.copy_sha]]:[])])}${data.details.map(d=>`<h4>${decoderName(d)} · 63 位预测${d.matched?' · 命中':''}</h4><code class="bits">${d.bits.match(/.{1,7}/g).join(' ')}</code><p class="hint">${esc(d.reason||'纠错 '+d.corrected+' 位')}</p>`).join('')}<p class="hint">盲提取缺少目标码字，纠错位数不代表真实误码率。</p></details>`;
  note('verify');
 }catch(err){note('verify',err.message,true)}
 finally{verifying=false;lock(false)}
}
function decoderName(d){return d.decoder==='dct'?'DCT-QIM':'V1 / V2'}

function labSelect() {
 $('lab-empty').hidden=!!records.length; $('lab-ui').hidden=!records.length;
 if(!records.length){
  $('lab-empty').innerHTML='<article class="panel">'+empty('lab','还没有可测试的副本','生成并登记副本后，就可以模拟压缩、噪声和缩放。','<div class="buttons"><a href="#issue" class="btn primary">前往水印嵌入 →</a><button class="btn" data-opencases>先体验经典案例</button></div>')+'</article>';return;
 }
 const next=records.find(r=>r.identifier===labId)||records[0];
 $('lab-id').innerHTML=records.map(r=>`<option value="${r.identifier}">${r.identifier} · ${esc(r.recipient)} · ${methodName(r)}</option>`).join('');
 $('lab-id').value=next.identifier;
 if(labId!==next.identifier||!Object.keys(labData).length&&!running)labReset(next.identifier);
}
function labReset(uid){
 labId=uid;labData={};note('lab'); $('lab-log').hidden=true;
 $('lab-id').value=uid;
 const r=records.find(v=>v.identifier===uid);
 if(!r)return;
 imageBox('lab-source','原始图像','/source?id='+uid,r.source,'','原图未缓存，可继续测试');
 imageBox('lab-copy','水印副本',recordUrl(uid),uid+' · '+methodName(r));
 showSim();
}
function transferUrl(key){return '/transfer?id='+labId+'&condition='+encodeURIComponent(key)}
function showSim(){
 const key=$('condition').value, d=labData[key];
 $('lab-explain').textContent=explain(key);
 if(!d){
  imageBox('lab-output','传播后图像',null,'','等待模拟');
  $('lab-result').innerHTML='';return;
 }
 const url=transferUrl(key),filename=key.includes('jpeg')?'传播图.jpg':'传播图.png';
 imageBox('lab-output',info.conditions[key],url,`${d.width} × ${d.height} · ${fmt(d.size/1024,1)} KB`);
 $('lab-result').innerHTML=stats([['目标编号',labId],['盲提取编号',d.identifier||'未译出'],[term('BER'),fmt(d.ber,2)+'%'],['误码位数',d.errors+' / 63'],['恢复结果',badge(d)]])+
  `<div class="buttons">${download(url,'下载传播图')}<button id="transfer-slider" class="btn">滑动对比</button><button class="btn" id="sim-trace">BCH 逐位对照</button><button id="to-verify" class="btn">${icon('scan')}送往独立核验</button></div>`;
 $('transfer-slider').onclick=()=>slider(recordUrl(labId),url,'水印副本',info.conditions[key]);
 $('sim-trace').onclick=()=>showTrace(d,labId);
 $('to-verify').onclick=()=>importVerify(url,filename);
}
function badge(d){return d.recovered?'<span class="pill ok">恢复成功</span>':'<span class="pill warn">未恢复</span>'}
function labLog(){
 const keys=Object.keys(info.conditions).filter(k=>labData[k]);
 const count=keys.filter(k=>labData[k].recovered).length;
 $('lab-log').hidden=!keys.length;
 $('lab-log').innerHTML=`<div class="panel-title"><h3>本张副本 · 测试明细</h3><small>已恢复 ${count} / ${keys.length} 项</small></div>`+
  table(['条件','输出尺寸','纠错前误码率','误码数','提取编号','恢复结果','操作'],keys.map(k=>{
   const d=labData[k];
   return [info.conditions[k],d.width+' × '+d.height,`<div class="mini-bar"><div class="bar"><div style="width:${d.ber}%"></div></div>${fmt(d.ber)}%</div>`,
   d.errors+' / 63',d.identifier||'未译出',badge(d),`<button class="link" data-see="${k}">查看</button>`];
  }))+'<p class="hint">BER 使用预测的 63 位与目标 BCH 码字逐位比较。相同副本与条件使用固定噪声种子。导出包含本次已完成的条件。</p>'+exportsUI();
}
async function simulate(all){
 if(running){if(all)cancel=true;return}
 running=true; cancel=false; const selected=$('condition').value;
 const keys=all?Object.keys(info.conditions):[selected];
 for(const key of ['lab-id','condition','run-one'])$(key).disabled=true;
 $('run-all').disabled=!all;
 if(all)$('run-all').textContent='停止测试';
 try{
  let i=0;
  for(const k of keys){
   if(cancel)break;
   note('lab',`正在处理 ${++i} / ${keys.length} · ${info.conditions[k]}`);
   labData[k]=await api('simulate',{id:labId,condition:k});
   $('condition').value=k; showSim();labLog();
  }
  if(labData[selected]){$('condition').value=selected;showSim()}
  note('lab',cancel?'已停止，已完成的条件保留在下方。':`本次完成 ${i} 项，结果仅适用于当前副本。`);
 }catch(err){note('lab',err.message,true)}
 finally{
   running=false;
   for(const key of ['lab-id','condition','run-one','run-all'])$(key).disabled=false;
   $('run-all').innerHTML=icon('grid')+'测试全部 14 项';
 }
}
function figures(keys){
 return `<div class="figures">${keys.map(key=>{
   const name=study.images.find(n=>n.startsWith(key+'-'));
   return name?`<button data-zoom="实验报告 · 图 ${key}" class="figure"><img loading="lazy" src="/figure?name=${esc(name)}" alt="实验图 ${key}"><span>${icon('zoom')} 放大图 ${key}</span></button>`:'';
 }).join('')}</div>`;
}
function methodsTable(rows){
 return table(['算法','强度 / 步长','PSNR (dB)','SSIM','PNG BER','PNG 恢复','JPEG 70 恢复','未达标项'],rows.map(m=>[
  '<b>'+m.name+'</b>',m.strength,fmt(m.psnr),fmt(m.ssim,4),fmt(m.stats.png.ber,3)+'%',fmt(m.stats.png.rate)+'%',fmt(m.stats.jpeg70.rate)+'%',m.failed||'—']));
}
function conditionTable(split,choice){
 const methods=study.groups[split];
 const keys=Object.keys(info.conditions);
 return '<h4>各条件完整编号恢复率</h4>'+table(['失真条件',...methods.map(m=>m.name)],keys.map(k=>[
  info.conditions[k],...methods.map(m=>{
   const a=m.stats[k];
   return `<span class="heat" style="background:rgba(16,170,151,${(a.rate/100)**4*.23})">${fmt(a.rate)}% <small>${a.correct}/${a.n}</small></span>`;
  })]))+'<h4>按条件查看查询明细</h4>'+
  `<select id="study-condition" aria-label="分析条件">${keys.map(k=>`<option value="${k}" ${k===choice?'selected':''}>${info.conditions[k]}</option>`).join('')}</select><div id="condition-detail"></div>`;
}
function studyDetails(){
 const split=currentTab==='test'?'test':'val', rows=study.groups[split];
 const key=$('study-condition').value;
 $('condition-detail').innerHTML=table(['算法','BER','正确恢复','拒识','错归属','负例误匹配','直接读取 → BCH'],rows.map(m=>{
   const d=m.stats[key],b=m.bch[key];
   return [m.name,fmt(d.ber,3)+'%',d.correct+'/'+d.n,d.rejected,d.wrong,d.negative+'/'+d.neg_total,b?b.direct+' → '+b.bch:'—'];
 }));
}
function renderStudy(){
 for(const b of $('study-tabs').children)b.classList.toggle('active',b.dataset.tab===currentTab);
 if(!study){$('study-content').innerHTML='<article class="panel">无法读取 runs/compare01/report，请检查汇总文件。</article>';return}
 const test=currentTab==='test';
 const rows=study.groups[test?'test':'val'];
 const tex=study.texture.matched;
 let title,body,figs;
 if(currentTab==='compare'){
  title='验证集 · 匹配 V1 画质';figs=['01','04'];
  body=`<p>以 V1 强度 8 的 ${fmt(rows[0].psnr)} dB 为参照，选择画质接近的 V2 和 DCT-QIM 参数。</p>`+
   methodsTable(rows)+`<div class="tip">${icon('info')}V1 验证集 PNG 误码率为 ${fmt(rows[0].stats.png.ber,3)}%，略高于 1% 目标。2 月 20 日出现集中失败。40 ± 0.5 dB 组仅 DCT-QIM 命中，未作跨方法排名。</div>`;
 }else if(currentTab==='ablate'){
  title='验证集 · 纹理加权与 BCH 纠错';figs=['05','06'];
  body=stats([['V2 平滑区 MAE 降幅',fmt(100*tex.smooth_mae_reduction)+'%'],['JPEG 70 恢复率降幅',fmt(100*tex.jpeg70_drop)+' 个百分点'],['保留方案','V1 · 8']])+
  '<p>V2 复用 V1 权重，按局部纹理调整嵌入强度。匹配画质后，JPEG 70 的恢复率降幅超过 2 个百分点，未达到采用条件。平滑区域不能直接视为海雾区域。</p>'+
  '<h4>同一份预测 · V1 直接读取与 BCH 译码</h4>'+table(['条件','直接读取前 36 位','BCH 译码','恢复率提升'],Object.entries(rows[0].bch).map(([k,b])=>[info.conditions[k],b.direct+' / '+b.n,b.bch+' / '+b.n,fmt(100*(b.bch-b.direct)/b.n)+' 个百分点']));
 }else{
  title=test?'独立测试 · 补充分析':'验证集 · 传播失真';figs=test?['08','09']:['02','03'];
  body=(test?methodsTable(rows)+'<div class="tip">'+icon('info')+'V1 测试成绩已在横向比较前查看，比较作为补充分析。三种方案本次各有 4,242 次正例与 2,828 次负例查询，未观察到错归属或负例误匹配。样本有限，仍有误匹配风险。</div>':'')+
   conditionTable(test?'test':'val','jpeg70');
 }
 $('study-content').innerHTML=`<article class="panel"><div class="panel-title"><h3>${title}</h3><small>归档数据 · compare01</small></div>${body}</article>`;
 if(figs.some(k=>study.images.some(n=>n.startsWith(k+'-')))){
   $('study-content').insertAdjacentHTML('beforeend',`<article class="panel spaced"><div class="panel-title"><h3>原始实验图表</h3><small>点击放大</small></div>${figures(figs)}</article>`);
 }
 if($('study-condition')){$('study-condition').onchange=studyDetails;studyDetails()}
}

function openHelp(){
 modal('使用说明',`<h4>一次完整的分发与核验</h4>
 <ol><li>进入「水印嵌入」，选择内置样例或上传原图。填写接收方，生成并下载 PNG 副本。</li>
 <li>将副本改名后在「提取与溯源」上传，检查编号和 SHA-256 摘要。下载和改名不会改变文件字节。</li>
 <li>进入「鲁棒性测试」，选择 JPEG 70，执行模拟并下载传播图。重新上传后，若编号仍能恢复，文件摘要不同会提示人工复核。</li>
 <li>选择「使用未嵌入原图」作负例。无法确认仅表示当前未得到唯一登记结果。</li></ol>
 <h4>看懂一次失败</h4><p>${info.neural?'在「鲁棒性测试 → 经典案例」依次选择「BCH 纠错」与「纠错边界」。观察红色误码和蓝色纠正位，或点击「三算法对比」用同一原图、编号与条件重新计算。案例编号与分发库隔离。':'在「鲁棒性测试 → 经典案例」查看 DCT-QIM 的缩放测试。导入权重并重启后可运行神经网络案例和三算法对比。'}</p>
 <p>点击「滑动对比」拖动分界线。已完成的测试可导出 PDF、CSV、三图对照和 BER 图表，图像可能包含原图像素，请按授权使用。</p>
 <h4>本机运行</h4><p>系统只连接本机。副本与接收方保存在 runs/demo_distribution，保留最近四张上传原图的内存缓存，关闭服务后释放。登记库不与命令行版本共用。</p>
 <p>「实验分析」只读历史结果。「鲁棒性测试」按当前副本执行。BCH 将 36 位编号编码成 63 位，最多可纠正 5 位错误。</p>
 <p class="hint">${info.neural?'V1 / V2 · SHA-256 '+info.weights.slice(0,16)+'… · '+info.device.toUpperCase():'仅 DCT-QIM · 请在项目根目录执行 python -m scripts.model import 权重文件路径，然后重启服务。'}</p>
 <div class="buttons"><button class="btn" id="stop-server">停止本机服务</button></div>`);
 $('stop-server').onclick=async()=>{
   if(issuing||verifying||running||liveBusy)return toast('请等当前操作完成后再停止。');
   if(!confirm('确定停止本机服务并释放模型？已登记的副本会保留。'))return;
   try{
     await api('stop',{confirm:'stop-local-ui'});
     $('modal').close(); $('online').textContent='服务已停止'; $('online').classList.remove('ready');
     $('device').textContent='服务已停止';$('gpu').textContent='运行 ui.cmd 可重新启动';
     document.querySelector('main').innerHTML='<article class="panel">'+empty('shield','本机服务已停止','运行 ui.cmd 重新启动，然后刷新页面。')+'</article>';
     window.removeEventListener('hashchange',route);$('help').disabled=true;$('nav').inert=true;
   }catch(e){$('modal').close();toast(e.message)}
 };
}
function initSource(){
 if(info.samples[0]?.key==='synthetic'){
  $('source-mode').firstElementChild.textContent='合成样例';
  document.querySelector('label[for="sample"]').textContent='测试图像';
  document.querySelector('.eyebrow').textContent='合成测试图 · 非遥感观测数据';
 }
 const pretty=s=>s.key==='synthetic'?'合成测试图':!/^\d{8}_\d{4}/.test(s.name)?'训练样例 '+s.key:s.name.slice(0,4)+'-'+s.name.slice(4,6)+'-'+s.name.slice(6,8)+'  '+s.name.slice(9,11)+':'+s.name.slice(11,13);
 $('sample').innerHTML=info.samples.map(s=>`<option value="${s.key}">${pretty(s)}</option>`).join('');
 $('thumbs').innerHTML=info.samples.slice(0,4).map(s=>`<button type="button" data-key="${s.key}" title="${pretty(s)}"><img loading="lazy" alt="${pretty(s)}" src="/sample?id=${s.key}"></button>`).join('');
 if(!info.samples.length){
  sourceMode='upload'; $('source-mode').firstElementChild.disabled=true;
  $('scene').hidden=true;
 }else{
  const s=info.samples[0];
  $('scene').src='/sample?id='+s.key;
  $('scene-note').textContent=pretty(s)+'   /   RGB  1024 × 1024';
 }
 for(const b of $('source-mode').children)b.onclick=()=>{sourceMode=b.dataset.mode;renderSource()};
 for(const b of $('thumbs').children)b.onclick=()=>{$('sample').value=b.dataset.key;renderSource()};
 $('sample').onchange=renderSource;
 $('who').oninput=clearIssue; $('method').onchange=clearIssue;
 dropZone('source',file=>{sourceFile=file;localUrl('source',file);renderSource()});
 $('issue-form').onsubmit=issue;renderSource();
}
function onClick(e){
 const b=e.target.closest('button');
 if(!b)return;
 if(b.hasAttribute('data-detail'))recordDetail(b.dataset.detail);
 if(b.hasAttribute('data-test')){
   if(running)return toast('请等待当前测试完成。');
   $('modal').close();
   const id=b.dataset.test;
   labTab('personal',false);if(labId!==id)labReset(id);
   location.hash='lab';
 }
 if(b.hasAttribute('data-zoom')){
   const img=b.querySelector('img');
   modal(b.dataset.zoom,`<div class="zoom-scroll"><img id="zoom-img" src="${esc(img.src)}" alt="${esc(b.dataset.zoom)}"></div><p class="hint">点击图像切换适应窗口与原始尺寸。</p>`,true);
   $('zoom-img').onclick=()=>$('zoom-img').classList.toggle('actual');
 }
 if(b.hasAttribute('data-see')&&!running){
   $('condition').value=b.dataset.see;showSim();$('lab-ui').scrollIntoView({block:'start',behavior:'smooth'});
 }
 if(b.id==='prev'||b.id==='next'){recPage+=b.id==='prev'?-1:1;historyTable()}
}
async function boot(){
 for(const v of document.querySelectorAll('[data-i]'))v.outerHTML=icon(v.dataset.i);
 $('nav').innerHTML=Object.entries(pages).map(([id,name])=>(id==='issue'?'<small>水印工作台</small>':id==='records'?'<small>数据管理</small>':'')+`<a href="#${id}">${icon(id==='issue'?'layers':id==='verify'?'scan':id)}${name}</a>`).join('');
 $('flow').innerHTML=[['photo','选择原图'],['chip','36 位编号'],['shield','BCH 编码'],['layers','嵌入与分发'],['waves','传播失真'],['scan','盲提取溯源']].map(([key,name])=>`<span>${icon(key)}${name}</span>`).join(icon('right'));
 $('menu').onclick=()=>nav(true);$('shade').onclick=$('nav').onclick=()=>nav(false);
 $('close').onclick=()=>$('modal').close();
 $('modal').onclick=e=>{if(e.target===$('modal')&&!(e.clientX>=$('modal').getBoundingClientRect().left&&e.clientX<=$('modal').getBoundingClientRect().right&&e.clientY>=$('modal').getBoundingClientRect().top&&e.clientY<=$('modal').getBoundingClientRect().bottom))$('modal').close()};
 try{
   info=await api('info');
   info.neural ??= Boolean(info.weights);
   study=await api('study').catch(()=>null);
   $('device').textContent=info.device==='cuda'?'CUDA 加速':'CPU 推理';
   $('gpu').textContent=info.gpu||'本机处理器';
   if(!info.neural){
     $('method').value='dct';
     for(const option of $('method').options)if(option.value!=='dct')option.disabled=true;
     $('decoder').value='dct';
     for(const option of $('decoder').options)if(option.value!=='dct')option.disabled=true;
     $('gpu').textContent='未安装 V1 / V2 权重';
   }
   $('online').textContent=info.neural?'V1 模型就绪':'仅 DCT-QIM';$('online').classList.add('ready');
   $('help').onclick=openHelp;
   initSource();
   dropZone('verify',setVerify);$('decoder').onchange=resetVerdict;$('verify-form').onsubmit=verify;resetVerdict();
   $('condition').innerHTML=Object.entries(info.conditions).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');
   $('condition').value='jpeg70';$('condition').onchange=showSim;
   initLab();
   $('lab-id').onchange=()=>labReset($('lab-id').value);
   $('run-one').onclick=()=>simulate(false);$('run-all').onclick=()=>simulate(true);
   $('query').oninput=()=>{recPage=0;historyTable()};
   $('refresh').onclick=()=>reloadRecords().then(()=>toast('已刷新分发记录')).catch(e=>toast(e.message));
   for(const b of $('study-tabs').children)b.onclick=()=>{currentTab=b.dataset.tab;renderStudy()};
   document.addEventListener('click',onClick);
   window.addEventListener('hashchange',route);route();
 }catch(e){$('fatal').hidden=false;$('fatal').textContent=e.message;$('online').textContent='连接异常';console.error(e)}
}
boot();
