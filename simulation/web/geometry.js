const INITIAL=[460,-695,104,1180,300,0],rad=Math.PI/180;
function rot(a,x,y){const c=Math.cos(a*rad),s=Math.sin(a*rad);return [c*x-s*y,s*x+c*y]}
function posts(t){return [[-210,-210],[210,-210],[0,0],[-210,210],[210,210]].map(([x,y])=>{let [u,v]=rot(t[5],x,y);return [u+t[3],v+t[4]]})}
function nearest(t){let d=Infinity,n;posts(t).forEach(([x,y],i)=>{const r=Math.hypot(x-t[0],y-t[1]);if(i!==2&&r<d-1e-6){n=i+1;d=r}});return n}
function overlap(A,B){return [A[2],A[2]+90,B[2],B[2]+90].every(a=>{
 const ext=o=>{let [x,y]=rot(o[2]-a,1,0);return Math.abs(x)*o[3]+Math.abs(y)*o[4]};
 return Math.abs(rot(-a,A[0]-B[0],A[1]-B[1])[0])<ext(A)+ext(B)-1e-7})}
function gap(t){return t[3]-580-300*rot(t[5],1,0).reduce((s,x)=>s+Math.abs(x),0)}
function invalid(t){
 if(t.some(q=>!Number.isFinite(q)||Math.abs(q)>100000))return '位姿参数无效';
 const [x,y,a,c,d,b]=t,[dx,dy]=rot(a,9.7,0),robot=[x+dx,y+dy,a,335,274],stand=[c,d,b,300,300],rack=[0,200,0,580,200];
 if(overlap(robot,rack))return '底盘与大架重叠';
 if(overlap(robot,stand))return '底盘与弹簧架重叠';
 if(overlap(stand,rack))return '弹簧架与大架重叠';
 if(gap(t)<-1e-7)return '请将弹簧架移到大架右侧';
 for(const [i,[xx,yy]] of posts(t).entries())for(const [o,s] of [[robot,'底盘'],[rack,'大架']]){
    const [u,v]=rot(-o[2],xx-o[0],yy-o[1]);
    if(Math.hypot(Math.max(0,Math.abs(u)-o[3]),Math.max(0,Math.abs(v)-o[4]))<(i===2?190.5:89))return 'P'+(i+1)+' 料盘投影与'+s+'重叠'
 }
 return ''
}
function forecast(t,row){
 const [x,y,a]=t,{layer:l,slot:i,model:k}=row,[sx,sy]=posts(t)[row.post-1],[u,v]=rot(-a,sx-x,sy-y),radius={a:89,b:89,c:165,d:190.5}[k];
 if(u< -215||v< -1140||v>270||Math.hypot(u-139,v+225,435)>1090+radius||Math.hypot(u,v)<340)return false;
 const yaw=(a%360+360)%360;if(yaw<=42||yaw>=150||y<=-1030||y>=-365)return false;
 const [dx,dy]=rot(-a,1000*DB.xx[l][i-1]-x,5+radius-y),height=1000*DB.levels[l-1]+radius;
 if(dx<120||dy< -415||dy>[600,630,620,630,696,370][l-1]||(l>=5&&dy<(l===5?-165:0))||Math.hypot(dx-139,dy-225,Math.max(0,Math.abs(height-1311)-95))>[1125,1050,1050,1050,1190,1310][l-1])return false;
 return !('ab'.includes(k)&&row.stock.some(q=>q.startsWith('stock_')&&(q.endsWith('_'+l+'_'+(i-2))||q.endsWith('_'+l+'_'+i))))
}
