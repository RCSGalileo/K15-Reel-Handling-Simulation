'use strict';
const T=THREE,$=s=>document.getElementById(s),V=T.Vector3,Q=T.Quaternion,mat=T.Matrix4;
const stage={approach:'接近料盘',close_R:'右爪夹持',lift:'提离中心销',carry_R:'右臂转运',receive:'左臂接盘',release:'右臂松开',flip_L:'左臂翻转',insert:'插入库位',seat:'落座',open_L:'左爪松开',retreat:'撤手',place:'入库姿态',pick:'右臂抓取',join:'路径衔接'};
const engine=(()=>{try{return new T.WebGLRenderer({canvas:$('cv'),antialias:true,preserveDrawingBuffer:true})}catch(e){$('scene').innerHTML='<div class="notice">当前环境无法启动 WebGL。请解压完整文件夹后使用开启硬件加速的 Edge 或 Chrome 浏览器打开。</div>';throw e}})();
engine.setPixelRatio(Math.min(1.7,devicePixelRatio));engine.setClearColor(0xe3eef2);
const root=new T.Scene(),camera=new T.PerspectiveCamera(38,1,.015,100);
camera.up.set(0,0,1);root.fog=new T.Fog(0xe2ecef,5.1,13);
const hemi=new T.HemisphereLight(0xffffff,0xb2c3ce,1.75);hemi.position.set(0,0,4);root.add(hemi);
for(const [x,y,z,c,p] of [[-2,-3,6,0xfffbef,2.05],[3,1,4,0xc8e8ff,1.42],[1,-4,1,0xd0e5ff,.37]]){
 const light=new T.DirectionalLight(c,p);light.position.set(x,y,z);root.add(light)
}
const plane=new T.Mesh(new T.PlaneGeometry(60,60),new T.MeshStandardMaterial({color:0xbacbd4}));plane.position.z=-.003;root.add(plane);
const grid=new T.GridHelper(24,96,0xa3b8c2,0xa3b8c2);grid.rotation.x=Math.PI/2;grid.position.z=-.002;grid.material.transparent=true;grid.material.opacity=.54;root.add(grid);
const shadows=[];for(const [x,y,w,h] of [[0,.17,2.4,1.05],[.49,-.66,1.3,1.15],[1.18,.3,1.42,1.3]]){
 const c=document.createElement('canvas');c.width=c.height=128;const ctx=c.getContext('2d'),g=ctx.createRadialGradient(64,64,1,64,64,64);
 g.addColorStop(0,'#12344590');g.addColorStop(.45,'#16394d58');g.addColorStop(1,'#16394d00');ctx.fillStyle=g;ctx.fillRect(0,0,128,128);
 const sh=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:new T.CanvasTexture(c),transparent:true,depthWrite:false}));sh.position.set(x,y,-.001);root.add(sh);shadows.push(sh)
}
let dirty=true;
const links=[],moving={},stocks={},slots={},meshes={},bodies=[],grip=[],slotObjects=[];
let payload,base;const stand=new T.Group(),origin=new T.Group();root.add(stand);stand.add(origin);origin.position.set(-1.18,-.30,0);
let t=INITIAL.slice(),edit=true,busy=null,online=false,epoch=0,warning='',db=DB;
const index=d=>new Map(d.rows.map(r=>[r.id,r])),archives=[index(DB),index(BEST)];
let verified=archives[0],local=new Map();

SCENE.b.forEach(([name,parent,p,q,j,type,axis],id)=>{
 const obj=new T.Group();obj.position.fromArray(p);obj.quaternion.fromArray(q);
 (id?bodies[parent]:root).add(obj);bodies.push(obj);
 if(j>=0&&j<32)links.push({obj,j,type,p:new V(...p),q:new Q(...q),axis:new V(...axis)});
 if(name==='base_link')base=obj;
 if(name==='payload')payload=obj;
 if(name==='left_gripper_base_link')grip[0]=obj;
 if(name==='right_gripper_base_link')grip[1]=obj;
});
function decode(s,typ){const t=atob(s),b=new Uint8Array(t.length);for(let i=0;i<t.length;i++)b[i]=t.charCodeAt(i);return new typ(b.buffer)}
for(const [key,[vertex,face]] of Object.entries(SCENE.m)){
 const geo=new T.BufferGeometry();geo.setAttribute('position',new T.BufferAttribute(decode(vertex,Float32Array),3));geo.setIndex(new T.BufferAttribute(decode(face,Uint32Array),1));geo.computeVertexNormals();meshes[key]=geo;
}
const box=new T.BoxGeometry(2,2,2),cylinder=new T.CylinderGeometry(1,1,2,28).rotateX(Math.PI/2);
const paint=new Map(),batches={};
function surface(color){
 const c=new T.Color(color);const k=c.getHex();
 if(!paint.has(k))paint.set(k,new T.MeshStandardMaterial({color:c,metalness:.12,roughness:.58,side:T.DoubleSide}));
 return paint.get(k);
}
for(const [name,parent,type,mid,p,q,size,rgb] of SCENE.g){
 const geo=type===7?meshes[mid]:type===5?cylinder:box;
 const x=new T.Object3D();x.position.fromArray(p);x.quaternion.fromArray(q);
 if(type===6)x.scale.fromArray(size);else if(type===5)x.scale.set(size[0],size[0],size[1]);
 x.updateMatrix();
 let color=new T.Color().setRGB(...rgb,T.SRGBColorSpace);
 if(name.startsWith('moving_'))color=new T.Color(0xff770a);
 const stock=/^(feed|stock)_/.test(name);
 if(stock)color=new T.Color('ac'.includes(name.split('_')[1])?0x7894a8:0x485d70);
 const isSlot=name.startsWith('slot_');
 const onStand=/^(cart$|pedestal$|spring|feed_)/.test(name);
 if(!isSlot&&!parent&&!stock&&!onStand){
    let k=geo.uuid+color.getHex();
    (batches[k]??={geo,color,all:[]}).all.push(x.matrix);continue
 }
 const obj=new T.Mesh(geo,surface(color));obj.position.copy(x.position);obj.quaternion.copy(x.quaternion);obj.scale.copy(x.scale);(onStand?origin:bodies[parent]).add(obj);
 if(stock)stocks[name]=obj;
 if(isSlot){const [,l,i]=name.split('_');obj.userData={l:+l,i:+i+1};slots[l+'-'+(+i+1)]=obj;slotObjects.push(obj)}
 if(name.startsWith('moving_'))moving[name.slice(-1)]=obj;
}
for(const {geo,color,all} of Object.values(batches)){
 const inst=new T.InstancedMesh(geo,surface(color),all.length);
 all.forEach((x,i)=>inst.setMatrixAt(i,x));inst.instanceMatrix.needsUpdate=true;root.add(inst);
}
const point=new V();let az=0,el=0,dist=0,view=0;
let mode='empty',level=3,slot=25,r,anim=[],elapsed=0,total=0,play=false;
function refreshCam(){
 camera.position.copy(point).add(new V(Math.cos(az)*Math.cos(el),Math.sin(az)*Math.cos(el),Math.sin(el)).multiplyScalar(dist));
 camera.lookAt(point);camera.updateMatrixWorld();dirty=true
}
function preset(n){
 view=n;const coords=[[.435,-.16,1.03,-.93,.38,4.38],[t[3]/1000,t[4]/1000,.84,-1.26,1.2,1.82],[t[0]/1000+.09,-.23,1.21,-.5,.44,1.87],[DB.xx[level][slot-1],.02,DB.levels[level-1]+.125,-2.24,.26,level>4||level===1?1.42:.94],[.4,-.13,.65,-Math.PI/2,1.558,3.65]][n];
 point.fromArray(coords);[az,el,dist]=coords.slice(3);refreshCam();document.querySelectorAll('[data-cam]').forEach(b=>b.classList.toggle('active',+b.dataset.cam===n))
}
document.querySelectorAll('[data-cam]').forEach(b=>b.onclick=()=>preset(+b.dataset.cam));
function resize(){const w=$('scene').clientWidth,h=$('scene').clientHeight;engine.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();dirty=true}
new ResizeObserver(resize).observe($('scene'));resize();
let drag=null;
const cv=$('cv');
cv.oncontextmenu=e=>e.preventDefault();cv.ondblclick=()=>preset(0);
function ray(e){
 const rc=new T.Raycaster(),b=cv.getBoundingClientRect();
 rc.setFromCamera({x:(e.clientX-b.left)*2/b.width-1,y:1-(e.clientY-b.top)*2/b.height},camera);
 return rc
}
cv.onpointerdown=e=>{
 cv.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,b:e.button,move:0};
 if(!edit||e.button)return;
 root.updateMatrixWorld(true);
 const h=ray(e).intersectObjects([base,stand,payload],true).find(a=>a.object.visible);
 if(!h)return;
 let o=h.object;while(o&&o!==base&&o!==stand&&o!==payload)o=o.parent;
 if(o===payload&&elapsed>0)return;
 const j=o===base?0:3;
 Object.assign(drag,{j,p:h.point,plane:new T.Plane(new V(0,0,1),-h.point.z),t:t.slice(),startX:e.clientX,spin:e.shiftKey});
};
cv.onpointermove=e=>{
 if(!drag)return;
 const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.move+=Math.abs(dx)+Math.abs(dy);drag.x=e.clientX;drag.y=e.clientY;
 if(drag.j!=null){
   if(drag.move<3)return;
   const p=ray(e).ray.intersectPlane(drag.plane,new V()),j=drag.j,next=drag.t.slice();
   if(drag.spin)next[j+2]=Math.round(next[j+2]+(e.clientX-drag.startX)*.5);
   else if(p){next[j]+=Math.round(1000*(p.x-drag.p.x));next[j+1]+=Math.round(1000*(p.y-drag.p.y))}
   if(next.every(x=>Math.abs(x)<=100000))apply(next);
   return
 }
 if(!drag.b&&!e.shiftKey){az-=dx*.008;el=Math.min(1.56,Math.max(.02,el+dy*.007))}
 else{const ratio=dist*.7/cv.clientHeight;point.addScaledVector(new V().setFromMatrixColumn(camera.matrixWorld,0),-dx*ratio).addScaledVector(new V().setFromMatrixColumn(camera.matrixWorld,1),dy*ratio)}
 refreshCam()
};
cv.onpointerup=e=>{
 if(drag&&drag.move<4&&!drag.b&&drag.j==null){
 const sel=ray(e).intersectObjects(slotObjects)[0];if(sel){let {l,i}=sel.object.userData;choose(l,i)}}
 drag=null
};
cv.onpointercancel=()=>drag=null;
cv.onwheel=e=>{e.preventDefault();dist=Math.min(9,Math.max(.21,dist*Math.exp(Math.sign(e.deltaY)*.12)));refreshCam()};
function rotation(a){return new mat().set(...a[0],0,...a[1],0,...a[2],0,0,0,0,1)}
function pose(q,h,A){
 for(const it of links){
    if(it.type===2)it.obj.position.copy(it.p).addScaledVector(it.axis,q[it.j]);
    else it.obj.quaternion.copy(it.q).multiply(new Q().setFromAxisAngle(it.axis,q[it.j]));
 }
 if(h<0){payload.position.fromArray(A[0]);payload.quaternion.setFromRotationMatrix(rotation(A[1]))}
 else{
  grip[h].getWorldPosition(payload.position);grip[h].getWorldQuaternion(payload.quaternion);
  payload.position.add(new V(0,0,DB.offset[r.model]).applyQuaternion(payload.quaternion));
  payload.quaternion.multiply(new Q().setFromRotationMatrix(rotation(A).transpose()))
 }
 dirty=true
}
function seek(t){
 if(!total)return;
 elapsed=Math.max(0,Math.min(t,total));const [u,v,a,b,h,A,name]=anim.find(s=>s[1]>=elapsed);
 const alpha=(elapsed-u)/(v-u);pose(a.map((x,j)=>x+alpha*(b[j]-x)),h,A);
 $('phase').textContent=stage[name];$('clock').textContent=elapsed.toFixed(2)+' / '+total.toFixed(2)+' s';$('time').value=elapsed/total*10000;
}
const keys = new Map();
for (const row of DB.rows) {
 const id=[row.mode,row.layout,row.post].join('/');
 if(!keys.has(id)) keys.set(id,new Map());
 keys.get(id).set(row.layer+'-'+row.slot,row);
}
let active,layout='ac',post=1;
const names=['角盘','角盘','中央','角盘','角盘'];
const sizes={a:'普通 7 寸',b:'双窗 7 寸',c:'13 寸',d:'15 寸'};
const label=p=>'P'+p+' '+names[p-1]+' · '+sizes[layout[p===3?1:0]];
$('layout').innerHTML=['ac','ad','bc','bd'].map(u=>'<option value="'+u+'">中央 '+sizes[u[1]]+'　 /　四角 '+sizes[u[0]]+'</option>').join('');
function controls(){
 $('solve').disabled=!online||!!busy||!!warning;
 $('cancel').disabled=!busy;
 $('scope').disabled=!!busy;
}
function status(msg){$('status').textContent=msg}
function normal(){status(!online?'运行 python server.py 可验证新布局':warning?'请先排除重叠或位置冲突':verified.size===4400?'已载入 4,400 条精确结果 · 可重新计算':'本机求解器已连接 · 预估不计入通过数')}
async function api(action,p={}){
 const res=await fetch('/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});
 const data=await res.json();if(!res.ok||data.error)throw new Error(data.error||'服务不可用');return data
}
if(location.protocol==='http:')api('ping').then(()=>{online=true;controls();normal()}).catch(()=>status('未连接本机求解器，请运行 python server.py'));
function cancel(){
 epoch++;if(busy?.key)api('cancel',{key:busy.key}).catch(()=>{});
 busy=null;controls()
}
$('cancel').onclick=()=>{cancel();status('已取消，保留之前的验证结果')};
$('solve').onclick=async()=>{
 if(busy||warning||!online)return;
 const id=++epoch,task={t:t.slice(),u:layout,p:post,mode,l:level,i:slot,scope:$('scope').value};
 const tag=task.scope==='all'?'全任务':task.scope==='one'?r.id:layout+' P'+post+' '+(mode==='empty'?'空架':'随机');
 busy={};controls();status('正在启动…');
 try{
   const {key}=await api('start',task);
   if(id!==epoch){await api('cancel',{key});return}
   busy.key=key;
   while(id===epoch){
     const info=await api('status',{key});if(id!==epoch)return;
     status(tag+' · '+info.step+'　'+info.done+' / '+info.total+'　通过 '+info.passed+'　'+info.seconds+' s');
     if(info.ready){
       const data=await api('result',{key});if(id!==epoch||data.pose.join()!==t.join())return;
       const next=new Map(verified);for(const row of data.rows)next.set(row.id,row);
       db={clips:{...db.clips,...data.clips}};verified=next;
       local.set(t.join(),{db,verified});if(local.size>6)local.delete(local.keys().next().value);
       const reasons={};for(const row of data.rows)if(!row.ok){const k=stage[row.phase]||row.phase;reasons[k]=(reasons[k]||0)+1}
       const top=Object.entries(reasons).sort((a,b)=>b[1]-a[1]).slice(0,2).map(([n,c])=>n+' '+c).join('、');
       status(tag+' 已完成 '+info.done+'/'+info.total+'　通过 '+info.passed+'　'+info.seconds+' s'+(top?'　主要未通过阶段　'+top:''));
       refresh();break
     }
     await new Promise(resolve=>setTimeout(resolve,450))
   }
 }catch(e){if(id===epoch){if(busy?.key)api('cancel',{key:busy.key}).catch(()=>{});status('验证中止 · '+e.message)}}
 finally{if(id===epoch){busy=null;controls()}}
};
function apply(value){
 cancel();stop();t=value.slice();warning=invalid(t);
 const key=t.join(),init=key===INITIAL.join(),best=key===BEST.pose.join(),cache=local.get(key);
 db=cache?.db||(init?DB:best?BEST:{clips:{}});
 verified=cache?.verified||(init?archives[0]:best?archives[1]:new Map());
 base.position.set(t[0]/1000,t[1]/1000,0);base.rotation.z=t[2]*rad;
 stand.position.set(t[3]/1000,t[4]/1000,0);stand.rotation.z=t[5]*rad;
 for(const [i,obj] of [[1,base],[2,stand]])shadows[i].position.set(obj.position.x,obj.position.y,-.001);
 t.forEach((v,j)=>$('f'+j).value=v);
 $('station').textContent=init?'初始布局':best?'推荐布局':'自定义布局';
 $('coords').innerHTML='横向净距 <b>'+Math.round(gap(t))+' mm</b>　最近小盘 <b>P'+nearest(t)+'</b>';
 $('warn').textContent=warning;
 normal();controls();refresh()
}
for(let i=0;i<6;i++)$('f'+i).onchange=e=>{const a=t.slice(),v=e.target.valueAsNumber;if(!Number.isFinite(v)||Math.abs(v)>100000){e.target.value=t[i];return}a[i]=v;apply(a)};
$('best').onclick=()=>{apply(BEST.pose);preset(0)};
$('init').onclick=()=>{apply(INITIAL);preset(0)};
$('edit').onclick=()=>{
 edit=!edit;$('edit').classList.toggle('on',edit);$('edit').textContent=edit?'编辑布局':'查看模式';
 $('hint').textContent=edit?'拖动设备移动 · Shift 拖动设备旋转 · 拖空白转视角 · 滚轮缩放':'左键旋转 · 右键平移 · 滚轮缩放 · 双击复位'
};
function load(row){
 r=row;stop();total=0;elapsed=0;anim=[];const set=new Set(r.stock);
 for(const [name,obj] of Object.entries(stocks))obj.visible=set.has(name);
 for(const [name,obj] of Object.entries(moving))obj.visible=name===r.model;
 $('selection').textContent='第 '+level+' 层　'+String(slot).padStart(2,'0')+' 号槽';
 $('state').textContent=r.pending?(warning?'布局无效':r.pred?'预估可达':'预估困难'):r.ok?'已通过':'未通过';$('state').className='state'+(r.pending?' pending':r.ok?'':' bad');
 $('task').textContent=r.id;$('number').textContent=r.pending?'尚未验证':'精确验证';
 for(const id of ['time','play','reset','speed'])$(id).disabled=!r.ok;
 if(r.ok){
  for(const [name,h,A,pts,dt] of [...db.clips[r.head],...db.clips[r.tail]]){
   dt.forEach((d,i)=>{anim.push([total,total+d,pts[i],pts[i+1],h,A,name]);total+=d});
   anim.push([total,total+.09,pts.at(-1),pts.at(-1),h,A,name]);total+=.09
  }
  $('note').textContent='腰部四轴累计行程 '+(+r.travel_deg).toFixed(1)+'°　·　复核 '+r.frames.toLocaleString()+' 帧。';seek(0)
 }else{
  const [x,y]=posts(t)[post-1],c=Math.cos(t[5]*rad),s=Math.sin(t[5]*rad);
  pose(DB.standby,-1,[[x/1000,y/1000,DB.posts[r.model][r.post-1][2]],[[c,-s,0],[s,c,0],[0,0,1]]]);
  $('time').value=0;$('phase').textContent=stage[r.phase]||r.phase;$('clock').textContent='供料初态';
  if(r.pending){$('phase').textContent=warning?'布局冲突':'快速预估';$('note').textContent=warning||'仅筛查距离、朝向和相邻占位。交接、翻转、碰撞及腰部限幅需精确验证。';return}
  $('note').textContent=(r.obj1==='IK'?'限幅内未找到逆运动学解':r.obj1==='search'?'路径未连通':'候选干涉　'+r.obj1+' × '+r.obj2)+'。无完整轨迹。'
 }
}
function choose(l,i){
 const key=l+'-'+i, next=active.get(key);
 if(!next)return;
 level=l;slot=i;load(next);
 $('rows').querySelectorAll('.sel').forEach(x=>x.classList.remove('sel'));
 $('s'+key).classList.add('sel');
 for(const [k,obj] of Object.entries(slots))obj.material=surface(k===key?0xff8000:obj.userData.tint);
 if(view===3)preset(3);
}
function refresh(){
 stop();
 const get=p=>new Map([...keys.get([mode,layout,p].join('/'))].map(([k,x])=>[k,verified.get(x.id)||{id:x.id,model:x.model,post:p,layer:x.layer,slot:x.slot,stock:x.stock,ok:0,pending:true,pred:!warning&&forecast(t,x)}]));
 active=get(post);
 $('layout').value=layout;
 $('post').innerHTML=[1,2,3,4,5].map(p=>{
   const a=[...get(p).values()],n=a.filter(x=>x.pending).length;
   return '<option value="'+p+'">'+label(p)+(nearest(t)===p?' · 最近':'')+'　'+(warning?'无效':n===a.length?'估 '+a.filter(x=>x.pred).length:'已过 '+a.filter(x=>x.ok).length)+' / '+a.length+'</option>'
 }).join('');
 $('post').value=post;
 $('scope').options[1].textContent='当前料盘 · '+active.size;
 for(const md of ['empty','random'])$(md).classList.toggle('on',mode===md);
 $('mapTitle').textContent=label(post);
 $('rows').innerHTML='';
 let pass=0,pending=0,pred=0;
 for(let l=1;l<=6;l++){
  const n=DB.xx[l].length;let cells='',passed=0,available=0,estimated=0,unknown=0;
  for(let i=1;i<=n;i++){
   const key=l+'-'+i,a=active.get(key);
   if(a){pass+=a.ok;passed+=a.ok;available++;if(a.pending){pending++;unknown++;if(a.pred){estimated++;pred++}}}
   const color=!a||warning?'#e6ebef':a.pending?a.pred?'#f4d685':'#c0d4e7':a.ok?'#116f67':'#f5c8be';
   slots[key].userData.tint=parseInt(color.slice(1),16);
   const title='第 '+l+' 层 '+i+' 号 · '+(!a?'盘型不适用':warning|| (a.pending?a.pred?'预估可达':'预估困难':a.ok?'通过':'未通过'));
   cells+='<button id="s'+key+'" title="'+title+'" aria-label="'+title+'" class="cell" data-key="'+key+'" '+(!a?'disabled':'')+' style="color:'+(!a?'#788895':a.ok?'white':'#304555')+';background:'+color+'">'+i+'</button>';
  }
  $('rows').insertAdjacentHTML('beforeend','<div class="rack"><b>第 '+l+' 层<small>'+['13/15','7','7','7','13','15'][l-1]+' 寸</small></b><div style="grid-template-columns:repeat('+n+',1fr)">'+cells+'</div><span>'+(available&&!warning?(unknown===n?'估 '+estimated:passed)+' / '+n:'—')+'</span></div>');
 }
 $('overall').textContent=warning?'布局无效':pending===active.size?'预估可达 '+pred+' / '+pending:'已通过 '+pass+' / '+active.size+(pending?' · 待验 '+pending:'　'+(100*pass/active.size).toFixed(1)+'%');
 $('sum').textContent=warning||('适用 '+active.size+' 槽　已通过 '+pass+'　未通过 '+(active.size-pending-pass)+'　待验证 '+pending+'（预估可达 '+pred+'）');
 const next=active.get(level+'-'+slot)||[...active.values()].find(t=>t.ok)||active.values().next().value;
 choose(next.layer,next.slot);
}
function stop(){play=false;$('play').textContent='▶　播放'}
$('rows').onclick=e=>{if(e.target.dataset.key)choose(...e.target.dataset.key.split('-').map(Number))};
$('layout').onchange=()=>{layout=$('layout').value;refresh()};
$('post').onchange=()=>{post=+$('post').value;refresh()};
for(const md of ['empty','random'])$(md).onclick=()=>{mode=md;refresh()};
$('play').onclick=()=>{if(play)return stop();if(elapsed>=total)seek(0);play=true;$('play').textContent='Ⅱ　暂停'};
$('time').oninput=()=>{stop();seek(total*$('time').value/10000)};
$('reset').onclick=()=>{stop();seek(0)};
window.onkeydown=e=>{if(['SELECT','INPUT','BUTTON'].includes(e.target.tagName))return;if(e.key===' '){e.preventDefault();$('play').click()}if(e.key==='ArrowRight'||e.key==='ArrowLeft'){stop();seek(elapsed+(e.key==='ArrowRight'?.06:-.06))}};
let then=performance.now();
function tick(now){if(play){seek(elapsed+Math.max(0,Math.min(.12,(now-then)/1000))*+$('speed').value);if(elapsed>=total)stop()}then=now;
 if(dirty){engine.render(root,camera);dirty=false}requestAnimationFrame(tick)}
apply(INITIAL);preset(0);requestAnimationFrame(tick)
