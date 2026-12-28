'use strict';
const terms={
 PSNR:'峰值信噪比，用 dB 表示。比较同一原图时越高，通常意味着嵌入造成的像素改动越小。',
 SSIM:'结构相似性。越接近 1，说明原图与水印图的亮度、对比度和结构越相似。',
 BER:'纠错前误码率。将 63 位预测与已知目标逐位比较，错误位数除以 63。盲核验没有已知目标，不能据此计算。',
 BCH:'纠错编码。36 位编号加 27 位校验形成 63 位码字，可保证纠正最多 5 位错误。超出范围可能拒绝译码或误纠。',
 '编号恢复':'译出的 9 位十六进制编号与目标完整一致才算成功。成功不代表文件字节未发生变化。',
 'SHA-256':'文件内容的数字摘要。仅改名时不变，即使图像看起来相同，重新保存也可能改变摘要。',
};
const presets={
 clean:['原副本回读','V1 · PNG','shield'],
 compression:['压缩后恢复','V1 · JPEG 70','layers'],
 repair:['BCH 纠错','V1 · JPEG 50','chip'],
 limit:['纠错边界','V1 · JPEG 30','scan'],
 scale:['缩小后读码','DCT-QIM · 0.5×','grid'],
 negative:['未嵌入原图','负例 · 双解码器','photo']
};
let liveBusy=false,activeCase='',caseRun=null,compareRun=null,cmpUpload=null;
function term(k){
 return `<button class="term glossary" type="button" aria-label="${k} 指标说明" title="${esc(terms[k])}">${k} ${icon('help')}</button>`;
}
function explain(key){
 if(key==='png')return '保留水印副本原始文件字节，检查没有传播失真时能否读回编号。';
 if(key==='scale0.75_jpeg70')return '先从 1024 × 1024 缩小至 768 × 768，再按 JPEG 质量 70 压缩一次。模拟平台缩图后重新保存。';
 if(key.startsWith('jpeg'))return `按 JPEG 质量 ${key.slice(4)} 压缩，分辨率不变。数值越小，通常细节损失越多。质量参数不代表文件大小百分比。`;
 if(key.startsWith('gauss'))return `向每个颜色通道添加标准差 σ = ${key.slice(5)} 的高斯噪声，像素取值范围 0 到 255。σ 越大，颗粒通常越明显。`;
 const ratio=Number(key.slice(5)),n=ratio*1024;
 return `宽高各${ratio<1?'缩小':'放大'}至原来的 ${ratio*100}%，输出 ${n} × ${n}，像素数为原图的 ${ratio*ratio*100}%。检查重采样后能否读出编号。`;
}
function labTab(name,update=true){
 if(update&&location.hash.startsWith('#lab')){
   history.replaceState(null,'',name==='personal'?'#lab':'#lab/'+name);
 }
 $('toast').hidden=true;
 for(const b of $('lab-tabs').children){
   const on=b.dataset.mode===name;
   b.classList.toggle('active',on);$('mode-'+b.dataset.mode).hidden=!on;
 }
 if(name==='cases'&&!caseRun&&!liveBusy)runLive(info.neural?'limit':'scale');
}
function gridBits(bits,target='',prediction=''){
 if(!bits)return `<div class="no-code">${icon('info')}<b>未输出码字</b><small>无法据此确定编号</small></div>`;
 return `<div class="code-grid">${Array.from(bits,(bit,i)=>{
  const wrong=target&&target[i]!==bit, fixed=prediction&&prediction[i]!==bit;
  const state=wrong?'wrong':fixed?'fixed':i<36?'msg':'parity';
  const hint=`第 ${i+1} 位 · ${i<36?'信息':'校验'}位 · ${bit}${wrong?'，目标为 '+target[i]:fixed?'，由 '+prediction[i]+' 纠正':''}`;
  return `<span class="${state}" title="${hint}">${bit}</span>`;
 }).join('')}</div>`;
}
function encoding(uid,target){
 const chars=Array.from(uid,(c,i)=>`<div><b>${c}</b><code>${target.slice(i*4,i*4+4)}</code></div>`).join('');
 modal('嵌入内容 · '+uid,`<p>每个十六进制字符代表 4 位。9 个字符共 36 位，保留开头的 0。</p><div class="hex-row">${chars}</div>
 <div class="encoding-layout"><div>${gridBits(target)}</div><div><h3>63 位 BCH 码字</h3>
 <p class="legend"><i class="msg"></i>前 36 位 · 编号</p><p class="legend"><i class="parity"></i>后 27 位 · 校验</p>
 <p class="hint">从左到右、从上到下读取。接收方名称保存在本机，图像中仅写入编码后的编号。</p></div></div>`);
}
function bitPanel(d){
 const indexes=Array.from(d.bits, (v,i)=>v!==d.target[i]?i+1:0).filter(Boolean);
 const text=d.ties?`DCT 有 ${d.ties} 位投票平局，按规则拒绝读码。`:!d.fixed?'BCH 未能译出有效码字。':
   !d.recovered?'译出内容与目标不一致，未恢复真实编号。':
   d.errors?`BCH 纠正了 ${d.corrected} 位，完整编号已恢复。`:'预测与目标完全一致，无需纠错。';
 return `<div class="decode-box">
 <div class="panel-title flexwrap"><h3>逐位对照 <small>63 位 BCH 码字</small></h3>
   <div class="legend"><i class="msg"></i>信息<i class="parity"></i>校验<i class="wrong"></i>错误<i class="fixed"></i>已纠正</div></div>
 <div class="code-row">${[['目标码字',d.target],['纠错前预测',d.bits],['译码后码字',d.fixed]].map(([title,bits],i)=>`<div><b>${i+1}　${title}</b>${gridBits(bits,i?d.target:'',i===2?d.bits:'')}</div>`).join('')}</div>
 <div class="decode-summary"><b>${text}</b>${indexes.length?`<p>错误位置（从 1 起）　${indexes.join('、')}</p>`:''}
 <p class="hint">每行 9 位，前四行为编号。BCH 保证纠正至多 5 位错误，超过时可能译码失败或误纠。</p></div></div>`;
}
function showTrace(d,id){
 modal('BCH 纠错 · '+id,bitPanel(d),true);
}
function slider(left,right,a,b){
 modal('滑动对比',`<div class="split-tools"><span>拖动分界线，使用方向键微调。</span>
 <button class="btn" id="zoom-pair">同步放大 2×</button>
 <button class="btn" id="full-pair">全屏查看</button></div>
 <div id="split-view">
  <img src="${esc(right)}" alt="${esc(b)}">
  <div class="split-left"><img src="${esc(left)}" alt="${esc(a)}"></div>
  <span class="side-label">${esc(a)}</span><span class="side-label right-label">${esc(b)}</span>
  <span class="split-divider"><b>↔</b></span>
  <input type="range" aria-label="分界位置" id="split-range" min="0" max="100" value="50">
 </div>
 <p class="hint" id="split-help">两边按相同画幅显示。缩放后的图片会适配画幅。双击或点按放大按钮观察细节。</p>`,true);
 const frame=$('split-view'),range=$('split-range'),dialog=$('modal');
 dialog.classList.add('split-dialog');
 range.oninput=()=>frame.style.setProperty('--cut',range.value+'%');
 const zoom=()=>{
   const on=frame.classList.toggle('magnified');
   $('zoom-pair').textContent=on?'恢复全图':'同步放大 2×';
   $('split-help').textContent=on?'按住 Shift 并移动鼠标，或在图中双击，改变两侧放大中心。':'两边按相同画幅显示，缩放图会适配画幅。';
 };
 function focus(e){
   const rect=frame.getBoundingClientRect();
   frame.style.setProperty('--focus',`${100*(e.clientX-rect.left)/rect.width}% ${100*(e.clientY-rect.top)/rect.height}%`);
 }
 frame.onpointermove=e=>{if(e.shiftKey)focus(e)};
 frame.ondblclick=e=>{focus(e);if(!frame.classList.contains('magnified'))zoom()};
 $('zoom-pair').onclick=zoom;
 $('full-pair').onclick=()=>{
   const on=dialog.classList.toggle('expanded');
   $('full-pair').textContent=on?'退出全屏':'全屏查看';
 };
 dialog.addEventListener('close',()=>dialog.classList.remove('split-dialog','expanded'),{once:true});
}
function exportsUI(){
 return `<div class="export-actions"><strong>导出结果</strong>${[['pdf','PDF 报告'],['csv','CSV 数据'],['images','图像对比'],['chart','BER 图表']].map(([f,t])=>`<button class="btn" data-export="${f}">${icon('download')}${t}</button>`).join('')}</div>`;
}
async function exportRun(btn){
 if(btn.disabled)return;
 const token=btn.closest('[data-snapshot]')?.dataset.snapshot;
 if(!token&&running)return toast('请待本轮测试结束后导出。');
 const body=new FormData();
 body.append('format',btn.dataset.export);
 if(token)body.append('token',token);
 else{
  body.append('id',labId);body.append('selected',$('condition').value);
  body.append('fields',Object.keys(labData).join(','));
 }
 const old=btn.innerHTML;btn.disabled=true;btn.textContent='生成中…';
 try{
  const response=await fetch('/api/export',{method:'POST',headers:{'X-RS-Local':'1'},body});
  if(!response.ok)throw Error((await response.json()).error||'生成失败');
  const name=response.headers.get('Content-Disposition').match(/filename="(.+?)"/)[1];
  const a=document.createElement('a');
  a.href=URL.createObjectURL(await response.blob());a.download=name;
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),45000);
  toast('导出成功 · '+name.split('.').pop().toUpperCase());
 }catch(e){toast(e.message)}
 finally{btn.innerHTML=old;btn.disabled=false}
}

function asset(data,key){return '/example-image?token='+data.token+'&part='+key}
function renderCase(data){
 const root=$('cases-result'),r=data.rows[0],key=data.condition,negative=!key;
 root.innerHTML=`<article class="panel spaced" data-snapshot="${data.token}">
   <div class="panel-title flexwrap"><h3>${presets[activeCase][0]} <small>${esc(data.source)}</small></h3><small>内置案例 · 与分发库隔离</small></div>
   <div class="case-body">
    <div id="example-picture"></div>
    <div id="case-meta"></div>
   </div>
   ${negative?'':bitPanel(r)+exportsUI()}
  </article>`;
 const src=asset(data,negative?'original':r.method+'-out');
 imageBox('example-picture',negative?'未嵌入原图':r.label+' · '+info.conditions[key],src,negative?'无目标编号':r.width+' × '+r.height+' px');
 if(negative){
  const hit=data.rows.some(v=>v.matched);
  $('case-meta').innerHTML=`<div class="verdict ${hit?'warn':'neutral'}">${icon('scan')}<div><h3>${hit?'意外命中':'无法确认'}</h3><p>使用无水印原图匹配案例编号，未提供目标码字。</p></div></div>`+
   table(['解码器','译出候选','匹配案例编号'],data.rows.map(v=>[decoderName({decoder:v.method}),v.identifier||'未译出',v.matched?'是':'否']))+
   '<p class="hint">无水印输入也可能译出候选编号。只有命中有效登记才有来源线索，此处不计算 BER。</p>'+download(src,'下载原图');
  return;
 }
 const story=r.ties?'DCT 投票出现平局，按规则拒识。':!r.identifier?'未能通过 BCH 译码，无法恢复原编号。':!r.recovered?'可以译出候选码字，但与嵌入编号不一致。':r.errors?`纠错前存在 ${r.errors} 位误码，BCH 纠正后成功恢复。`:'预测 63 位全对，无需纠错。';
 $('case-meta').innerHTML=`<div class="verdict ${r.recovered?'ok':'warn'}">${icon(r.recovered?'check':'info')}<div><h3>${r.recovered?'完整编号已恢复':'编号未恢复'}</h3><p>${story}</p></div></div>`+
   stats([['目标编号',data.uid],['译出编号',r.identifier||'未译出'],[term('BER'),fmt(r.ber)+'%'],['错误位数',r.errors+' / 63']])+
   `<p class="hint">${explain(key)}</p><div class="buttons"><button class="btn" id="case-split">${icon('layers')}滑动对比</button>${download(src,'下载当前图')}<button class="btn" id="compare-case">三算法对比 ${icon('right')}</button></div>`;
 $('case-meta').insertAdjacentHTML('beforeend','<p class="hint">本页直接对照已知编号。案例未登记到“我的副本”，单独上传核验可能显示“无法确认”。</p>');
 $('case-split').onclick=()=>slider(asset(data,key==='png'?'original':r.method),src,key==='png'?'原图':'水印副本',info.conditions[key]);
 $('compare-case').hidden=!info.neural;
 $('compare-case').onclick=()=>{
  $('cmp-source').value='';resetCmp();$('cmp-condition').value=key;$('cmp-uid').value=data.uid;
  $('cmp-explain').textContent=explain(key);labTab('compare');runLive();
 };
}
function renderComparison(data){
 const root=$('compare-result');
 const rows=data.rows;
 root.innerHTML=`<article class="panel spaced" data-snapshot="${data.token}">
 <div class="panel-title flexwrap"><h3>${info.conditions[data.condition]} <small>同图同编号 · ${data.uid}</small></h3><small class="source-title">${esc(data.source)}</small></div>
 <div class="live-pics">${rows.map((r,i)=>`<div><div id="live-photo-${i}"></div><div class="live-links">
  <button class="link" data-original="${i}">原图 / 水印</button><button class="link" data-transfer="${i}">水印 / 传播</button></div></div>`).join('')}</div>`+
 table(['算法 / 参数','设备',term('PSNR'),term('SSIM'),'嵌入','提取',term('BER'),'恢复结果','详情'],rows.map((r,i)=>[
  `<b>${r.label} / ${r.strength}</b>`,r.device.toUpperCase(),(r.psnr===null?'∞':fmt(r.psnr))+' dB',fmt(r.ssim,4),
  fmt(r.encode_ms)+' ms',fmt(r.decode_ms)+' ms',fmt(r.ber)+'%',badge(r),
  `<button class="link" data-bits="${i}">查看位图</button>`]))+
 `<p class="hint">画质比较原图与水印副本。BER 和完整编号按传播后图像计算。计时仅覆盖单次算法调用，设备不同，首次运行可能包含预热开销。${data.condition.startsWith('gauss')?'三种方法使用同一噪声种子 '+data.seed+'。':''}</p>
 <p class="hint">对照不产生分发记录，保留所有结果。图像对比导出以 V1 为例，报告和数据表包含三种算法。</p>${exportsUI()}</article>`;
 rows.forEach((r,i)=>{
  const src=asset(data,r.method),out=asset(data,r.method+'-out');
  imageBox('live-photo-'+i,r.label+' · 传播图',out,`PNG 回读${r.png_ok?'通过':'未通过'} · 传播后误码 ${r.errors}/63`);
  root.querySelector(`[data-original="${i}"]`).onclick=()=>slider(asset(data,'original'),src,'原始图像',r.label+' 水印');
  root.querySelector(`[data-transfer="${i}"]`).onclick=()=>slider(src,out,r.label+' 水印',info.conditions[data.condition]);
  root.querySelector(`[data-bits="${i}"]`).onclick=()=>showTrace(r,data.uid+' · '+r.label);
 });
}
function resetCmp(){
 cmpUpload=null;
 $('cmp-source').querySelector('[value="upload"]')?.remove();
 $('cmp-file-name').textContent='也可以使用本地 1024 × 1024 RGB 或不透明 RGBA 图片。';
 clearComparison();
}
function clearComparison(){
 $('compare-result').replaceChildren();note('compare');compareRun=null;
 $('cmp-explain').textContent=explain($('cmp-condition').value);
}
async function runLive(key=''){
 if(liveBusy)return toast('正在推理，请稍候。');
 const area=key?'cases':'compare';
 const args=key?{case:key}:{uid:$('cmp-uid').value.trim(),condition:$('cmp-condition').value};
 if(!key){
   if(cmpUpload)args.file=cmpUpload;
   else args.sample=$('cmp-source').value;
 }else{
   activeCase=key;
   for(const b of $('case-cards').children)b.classList.toggle('selected',b.dataset.case===key);
 }
 const controls=document.querySelectorAll('#case-cards button,#compare-form input,#compare-form select,#compare-form button,#compare-case');
 liveBusy=true;controls.forEach(c=>c.disabled=true);
 $(area+'-result').replaceChildren();
 note(area,key?(key==='negative'?'正在对原图进行盲提取…':'正在嵌入并解码案例…'):'正在依次测试 V1、V2 和 DCT-QIM…');
 try{
   const data=await api('live',args);
   note(area);
   if(key){caseRun=data;renderCase(data)}
   else {compareRun=data;renderComparison(data)}
 }catch(e){note(area,e.message,true)}
 finally{
   liveBusy=false;controls.forEach(c=>c.disabled=false);
   if(!key&&!$('mode-cases').hidden&&!caseRun)runLive(info.neural?'limit':'scale');
 }
}
function initLab(){
 $('case-cards').innerHTML=Object.entries(presets).filter(([key])=>info.neural||key==='scale').map(([key,[title,sub,ic]],i)=>
  `<button data-case="${key}"><span>${icon(ic)} <small>0${i+1}</small></span><b>${title}</b><small>${sub}</small></button>`).join('');
 for(const b of $('case-cards').children)b.onclick=()=>runLive(b.dataset.case);
 for(const b of $('lab-tabs').children)b.onclick=()=>labTab(b.dataset.mode);
 $('cmp-source').innerHTML='<option value="">内置对照图</option>'+$('sample').innerHTML;
 $('cmp-source').onchange=resetCmp;
 $('cmp-uid').oninput=clearComparison;
 $('cmp-condition').innerHTML=$('condition').innerHTML;
 $('cmp-condition').value='jpeg30';$('cmp-condition').onchange=clearComparison;
 $('cmp-file').onchange=()=>{
  const f=$('cmp-file').files[0];if(!f)return;
  $('cmp-file').value='';
  try{validateFile(f)}catch(e){return toast(e.message)}
  resetCmp();cmpUpload=f;
  const option=new Option('已上传 · '+f.name,'upload',true,true);
  $('cmp-source').add(option);$('cmp-source').value='upload';
  $('cmp-file-name').textContent=f.name;
 };
 $('compare-form').onsubmit=e=>{e.preventDefault();runLive()};
 clearComparison();showSim();
 if(!info.neural){
   $('compare-form').hidden=true;
   $('compare-result').innerHTML='<article class="panel">'+empty('chip','三算法对比需要 V1 / V2 权重','按 README 导入权重并重启服务后即可运行。','<a href="#study">查看三算法历史结果 →</a>')+'</article>';
 }
 document.addEventListener('click',e=>{
   const b=e.target.closest('button');if(!b)return;
   if(b.matches('.glossary'))modal('指标与术语',kv(Object.entries(terms)));
   if(b.hasAttribute('data-export'))exportRun(b);
   if(b.hasAttribute('data-opencases'))labTab('cases');
 });
}
