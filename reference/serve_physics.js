// ---- serve physics (port of serve_sim.py, side view: x down court, z up, topspin > 0)
const P={g:9.81,rho:1.21,m:0.0577,R:0.0335,If:0.55,xNet:11.885,xSL:18.285,xBL:23.77,hNet:0.914};
P.K=0.5*P.rho*Math.PI*P.R*P.R/P.m;
const RPM=2*Math.PI/60;
function acc(vx,vz,w,o){
  const v=Math.hypot(vx,vz)||1e-9;let ax=0,az=o.grav?-P.g:0;
  const S=Math.max(P.R*Math.abs(w)/v,1e-9);
  if(o.drag){const cd=0.508+Math.pow(22.053+4.196*Math.pow(S,-2.5),-0.4);ax-=P.K*cd*v*vx;az-=P.K*cd*v*vz;}
  if(o.magnus&&w!==0){const cl=1/(2.022+0.981/S),sg=Math.sign(w);ax+=P.K*cl*v*sg*vz;az-=P.K*cl*v*sg*vx;}
  return[ax,az];
}
// fly one serve. o: {H,back,v(m/s),th(deg),w(rad/s),grav,drag,magnus,e,mu,rx(receiver x), path:bool, bounce:bool}
function fly(o){
  let x=-o.back,z=o.H,th=o.th*Math.PI/180,vx=o.v*Math.cos(th),vz=o.v*Math.sin(th),w=o.w,t=0;
  const dt=o.dt||1e-3,r={zNet:NaN,xLand:NaN,tLand:NaN,vLand:NaN,aIn:NaN,vOut:NaN,aOut:NaN,
    peakZ:NaN,peakX:NaN,zBL:NaN,zRx:NaN,tRx:NaN,vRx:NaN,x2:NaN,path:o.path?[[x,z]]:null};
  let bounced=false;const tmax=o.tmax||3.5;
  while(t<tmax){
    const k1=acc(vx,vz,w,o),k2=acc(vx+.5*dt*k1[0],vz+.5*dt*k1[1],w,o),k3=acc(vx+.5*dt*k2[0],vz+.5*dt*k2[1],w,o),k4=acc(vx+dt*k3[0],vz+dt*k3[1],w,o);
    const nx=x+dt*(vx+dt/6*(k1[0]+k2[0]+k3[0])),nz=z+dt*(vz+dt/6*(k1[1]+k2[1]+k3[1]));
    let nvx=vx+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]),nvz=vz+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]);
    if(!bounced&&x<P.xNet&&nx>=P.xNet)r.zNet=z+(P.xNet-x)/(nx-x)*(nz-z);
    if(bounced){
      if(x<P.xBL&&nx>=P.xBL)r.zBL=z+(P.xBL-x)/(nx-x)*(nz-z);
      if(x<o.rx&&nx>=o.rx){const f=(o.rx-x)/(nx-x);r.zRx=z+f*(nz-z);r.tRx=t+f*dt;r.vRx=Math.hypot(vx,vz);}
      if(nz>r.peakZ){r.peakZ=nz;r.peakX=nx;}
    }
    if(nz<=P.R){
      const f=(z-P.R)/(z-nz),bx=x+f*(nx-x),bvx=vx+f*(nvx-vx),bvz=vz+f*(nvz-vz);
      if(bounced){r.x2=bx;if(r.path)r.path.push([bx,P.R]);break;}
      r.xLand=bx;r.tLand=t+f*dt;r.vLand=Math.hypot(bvx,bvz);r.aIn=Math.atan2(-bvz,bvx)*180/Math.PI;
      if(!o.bounce)break;
      const u=bvx-P.R*w,js=o.mu*(1+o.e)*P.m*Math.abs(bvz),jg=P.m*Math.abs(u)/(1+1/P.If),j=Math.min(js,jg)*Math.sign(u);
      vx=bvx-j/P.m;vz=-o.e*bvz;w=w+j/(P.If*P.m*P.R);x=bx;z=P.R+1e-6;t+=f*dt;bounced=true;
      r.vOut=Math.hypot(vx,vz);r.aOut=Math.atan2(vz,vx)*180/Math.PI;r.wOut=w;r.peakZ=P.R;r.peakX=bx;
      if(r.path)r.path.push([x,z]);continue;
    }
    x=nx;z=nz;vx=nvx;vz=nvz;t+=dt;if(r.path)r.path.push([x,z]);
    if(x>o.rx+8)break;
  }
  return r;
}
// launch-angle window: [thNet (lowest that clears net), thLong (highest that lands in)]
function windowOf(o){
  const zNeed=P.hNet+P.R,base=Object.assign({},o,{bounce:false,path:false,dt:2e-3});
  let a0=-25,a1=25,b0=-25,b1=25;
  for(let i=0;i<24;i++){
    const ma=(a0+a1)/2,ra=fly(Object.assign(base,{th:ma}));
    if(ra.zNet>=zNeed)a1=ma;else a0=ma;
    const mb=(b0+b1)/2,rb=fly(Object.assign(base,{th:mb}));
    if(rb.xLand<=P.xSL)b0=mb;else b1=mb;
  }
  return{lo:a1,hi:b0};
}
// launch angle that lands at x = target (monotone in angle below the max-range angle)
function aimFor(o,xT){
  const base=Object.assign({},o,{bounce:false,path:false,dt:2e-3});let a0=-25,a1=25;
  for(let i=0;i<24;i++){const m=(a0+a1)/2,r=fly(Object.assign(base,{th:m}));if(r.xLand<xT)a0=m;else a1=m;}
  return(a0+a1)/2;
}
function Phi(x){const t=1/(1+0.2316419*Math.abs(x)),d=0.3989423*Math.exp(-x*x/2),p=d*t*(0.3193815+t*(-0.3565638+t*(1.781478+t*(-1.821256+t*1.330274))));return x>0?1-p:p;}
