// Position-based granular dynamics (contact + Coulomb friction + gravity) and a small z-buffer rasteriser.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
struct V{float x,y,z;};
static inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(V a,float s){return {a.x*s,a.y*s,a.z*s};}
static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline float len(V a){return std::sqrt(dot(a,a));}
// container: cx cy yaw z0 z1 a0 b0 a1 b1 corner_radius wall_thickness
struct Box{float cx,cy,c,s,z0,z1,a0,b0,a1,b1,rc,t;};
static inline float rrect(float u,float v,float a,float b,float rc,float&gu,float&gv){
  float qx=std::fabs(u)-(a-rc),qy=std::fabs(v)-(b-rc),d;
  if(qx>0&&qy>0){float l=std::sqrt(qx*qx+qy*qy);gu=qx/l;gv=qy/l;d=l-rc;}
  else if(qx>qy){gu=1;gv=0;d=qx-rc;} else {gu=0;gv=1;d=qy-rc;}
  if(u<0)gu=-gu; if(v<0)gv=-gv; return d;
}
// Coulomb friction on the tangential part of the relative displacement rel, given normal push pen
static inline V fric(V rel,V n,float pen,float mus,float muk){
  V t=rel-n*dot(rel,n); float l=len(t);
  if(l<mus*pen) return t; if(l<1e-12f) return {0,0,0};
  float k=std::min(1.f,muk*pen/l); return t*k;
}
static bool container(const Box&B,V&x,V o,float r,float mu){
  float du=x.x-B.cx,dv=x.y-B.cy;
  if(du*du+dv*dv>(B.a1+B.b1+0.03f)*(B.a1+B.b1+0.03f)) return false;
  if(x.z>B.z1+r) return false;
  float u=B.c*du+B.s*dv,v=-B.s*du+B.c*dv;
  float ou=B.c*(o.x-B.cx)+B.s*(o.y-B.cy),ov=-B.s*(o.x-B.cx)+B.c*(o.y-B.cy);
  auto frac=[&](float z){return std::min(1.f,std::max(0.f,(z-B.z0)/(B.z1-B.z0)));};
  float f=frac(x.z),a=B.a0+(B.a1-B.a0)*f,b=B.b0+(B.b1-B.b0)*f,gu,gv;
  float d=rrect(u,v,a,b,B.rc,gu,gv);
  float fo=frac(o.z),g1,g2;
  float dold=rrect(ou,ov,B.a0+(B.a1-B.a0)*fo,B.b0+(B.b1-B.b0)*fo,B.rc,g1,g2);
  bool hit=false; V n={0,0,0}; float pen=0;
  if(d>-r && d<B.t+r){
    if(o.z>=B.z1+r*0.5f){ n={0,0,1}; pen=B.z1+r-x.z; }
    else if(dold<B.t*0.5f){ pen=d+r; n={-(B.c*gu-B.s*gv),-(B.s*gu+B.c*gv),0}; }
    else { pen=B.t+r-d; n={B.c*gu-B.s*gv,B.s*gu+B.c*gv,0}; }
    if(pen>0){ x=x+n*pen; x=x-fric(x-o,n,pen,mu,mu*0.9f); hit=true; }
  }
  if(d<0 && x.z<B.z0+r && o.z>B.z0-r){ pen=B.z0+r-x.z; x.z+=pen; V nz={0,0,1}; x=x-fric(x-o,nz,pen,mu,mu*0.9f); hit=true; }
  return hit;
}
extern "C" {
// par: r, dt, mu_pp, mu_scoop, mu_wall, scoop_half_thickness, table_z, sleep_eps, damping, cohesion
int simulate(int n,float*pos,int nsteps,const float*poseR,const float*poseO,int ntri,const float*tri,
             const float*boxes,const float*par,int every,float*out){
  float r=par[0],dt=par[1],mu=par[2],mus=par[3],muw=par[4],th=par[5],zt=par[6],eps=par[7],damp=par[8],maxpen=par[9]*dt;
  V*x=(V*)pos; std::vector<V> v(n,{0,0,0}),o(n),xb(n);
  std::vector<char> held(n,0),act(n,1); std::vector<int> wake(n,20); int nreb=0;
  Box B[2];
  for(int k=0;k<2;k++){const float*p=boxes+11*k;B[k]={p[0],p[1],std::cos(p[2]),std::sin(p[2]),p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10]};}
  const int HS=1<<15; std::vector<int> head(HS),nxt(n),start(n+1),nb; nb.reserve(n*16);
  float skin=0.0022f,D=2*r,cell=D+skin;
  auto hsh=[&](int i,int j,int k){return (unsigned)(i*73856093u^j*19349663u^k*83492791u)&(HS-1);};
  bool rebuild=true; std::vector<int> ord(n);
  // scoop geometry
  struct T{V a,b,c,n;}; std::vector<T> tr(ntri); V cen={0,0,0};
  for(int t=0;t<ntri;t++){const float*p=tri+9*t; T q={{p[0],p[1],p[2]},{p[3],p[4],p[5]},{p[6],p[7],p[8]},{0,0,0}}; V nn=cross(q.b-q.a,q.c-q.a); q.n=nn*(1/len(nn)); tr[t]=q; cen=cen+(q.a+q.b+q.c)*(1.f/(3*ntri));}
  float rad=0; for(auto&q:tr)for(V p:{q.a,q.b,q.c}) rad=std::max(rad,len(p-cen)); rad+=r+th+0.004f;
  int frame=0;
  for(int s=0;s<nsteps;s++){
    const float*R=poseR+9*s,*O=poseO+3*s,*R0=poseR+9*(s?s-1:0),*O0=poseO+3*(s?s-1:0);
    bool moving=false; for(int k=0;k<9;k++) if(std::fabs(R[k]-R0[k])>2e-6f) moving=true; for(int k=0;k<3;k++) if(std::fabs(O[k]-O0[k])>5e-7f) moving=true;
    V wcen={R[0]*cen.x+R[1]*cen.y+R[2]*cen.z+O[0],R[3]*cen.x+R[4]*cen.y+R[5]*cen.z+O[1],R[6]*cen.x+R[7]*cen.y+R[8]*cen.z+O[2]};
    for(int i=0;i<n;i++){
      o[i]=x[i]; V d=x[i]-wcen; if(moving && dot(d,d)<rad*rad) wake[i]=std::max(wake[i],4);
      act[i]=wake[i]>0; if(act[i]){wake[i]--; v[i].z-=9.81f*dt; x[i]=x[i]+v[i]*dt;} else v[i]={0,0,0};
    }
    if(rebuild){
      std::fill(head.begin(),head.end(),-1);
      // bottom-up ordering speeds up the convergence of the stacked contacts
      for(int i=0;i<n&&nreb==0;i++)ord[i]=i; if(nreb++%8==0) std::stable_sort(ord.begin(),ord.end(),[&](int a,int b){return x[a].z<x[b].z;});
      for(int i=0;i<n;i++){unsigned h=hsh((int)std::floor(x[i].x/cell),(int)std::floor(x[i].y/cell),(int)std::floor(x[i].z/cell)); nxt[i]=head[h]; head[h]=i;}
      nb.clear();
      for(int ii=0;ii<n;ii++){int i=ord[ii]; start[ii]=nb.size(); int ci=(int)std::floor(x[i].x/cell),cj=(int)std::floor(x[i].y/cell),ck=(int)std::floor(x[i].z/cell);
        unsigned seen[27];int ns=0;
        for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++){unsigned h=hsh(ci+a,cj+b,ck+c); bool dup=false; for(int q=0;q<ns;q++)if(seen[q]==h){dup=true;break;} if(dup)continue; seen[ns++]=h;
          for(int j=head[h];j>=0;j=nxt[j]) if(j>i){V d=x[i]-x[j]; if(dot(d,d)<cell*cell) nb.push_back(j);}}
      }
      start[n]=nb.size(); xb.assign(x,x+n); rebuild=false;
    }
    // particle - particle
    for(int ii=0;ii<n;ii++){int i=ord[ii];
      for(int k=start[ii];k<start[ii+1];k++){int j=nb[k]; if(!act[i]&&!act[j]) continue; V d=x[i]-x[j]; float d2=dot(d,d); if(d2>=D*D||d2<1e-14f) continue;
        float l=std::sqrt(d2),pen=std::min(D-l,maxpen); V nn=d*(1/l);
        // the lower particle of a pair is heavier in the solve ("mass scaling" for stacks)
        float wi=0.5f+std::max(-0.32f,std::min(0.32f,nn.z*0.4f)),wj=1-wi;
        x[i]=x[i]+nn*(pen*wi); x[j]=x[j]-nn*(pen*wj);
        V f=fric((x[i]-o[i])-(x[j]-o[j]),nn,pen,mu,mu*0.85f);
        x[i]=x[i]-f*wi; x[j]=x[j]+f*wj;
      }
    }
    // scoop (in its own frame, so friction acts on the motion relative to the scoop)
    V wc={R[0]*cen.x+R[1]*cen.y+R[2]*cen.z+O[0],R[3]*cen.x+R[4]*cen.y+R[5]*cen.z+O[1],R[6]*cen.x+R[7]*cen.y+R[8]*cen.z+O[2]};
    auto loc=[](const float*R,const float*O,V p){V d={p.x-O[0],p.y-O[1],p.z-O[2]}; return V{R[0]*d.x+R[3]*d.y+R[6]*d.z,R[1]*d.x+R[4]*d.y+R[7]*d.z,R[2]*d.x+R[5]*d.y+R[8]*d.z};};
    float R2=rad*rad, reach=r+th;
    for(int i=0;i<n;i++){
      held[i]=0; V d=x[i]-wc; if(!act[i]||dot(d,d)>R2) continue;
      V p=loc(R,O,x[i]),q=loc(R0,O0,o[i]); bool hit=false;
      // inside of the scoop (convex: four walls, open rim): a pea that was inside stays behind every wall
      bool inner=true; float zr=-1e9f;
      for(const T&t:tr){ V cin=cen-t.a; float sg=dot(cin,t.n)>0?1.f:-1.f; if(sg*dot(q-t.a,t.n)<-0.0005f){inner=false;break;} }
      if(inner){ // rim plane through A, C, T
        V A=tr[2].a,Tp=tr[0].c,Cc=tr[1].a; V rn=cross(Cc-A,Tp-A); rn=rn*(1/len(rn)); if(rn.z<0)rn=rn*-1.f; if(dot(q-A,rn)>r) inner=false; }
      if(inner){
        for(const T&t:tr){ float sg=dot(cen-t.a,t.n)>0?1.f:-1.f; V nn=t.n*sg; float pen=reach-dot(p-t.a,nn); if(pen>0){pen=std::min(pen,3*maxpen); p=p+nn*pen; p=p-fric(p-q,nn,pen,mus,mus*0.9f); hit=true;} }
      } else for(const T&t:tr){
        float sd=dot(p-t.a,t.n); if(std::fabs(sd)>3*reach) continue;
        float s0=dot(q-t.a,t.n);
        V pr=p-t.n*sd;
        V e0=t.b-t.a,e1=t.c-t.b,e2=t.a-t.c;
        bool in=dot(cross(e0,pr-t.a),t.n)>=0&&dot(cross(e1,pr-t.b),t.n)>=0&&dot(cross(e2,pr-t.c),t.n)>=0;
        V nn; float pen;
        if(in){
          float side=(std::fabs(s0)>1e-5f?s0:sd)>=0?1.f:-1.f; pen=reach-side*sd;
          if(pen<=0||pen>2.2f*reach) continue; nn=t.n*side;
        } else {
          V best={0,0,0}; float bd=1e9f; const V*ps[3]={&t.a,&t.b,&t.c}; V es[3]={e0,e1,e2};
          for(int k=0;k<3;k++){float u=std::max(0.f,std::min(1.f,dot(p-*ps[k],es[k])/dot(es[k],es[k]))); V c=*ps[k]+es[k]*u; float l=len(p-c); if(l<bd){bd=l;best=c;}}
          if(bd>=reach||bd<1e-6f) continue; nn=(p-best)*(1/bd); pen=reach-bd;
        }
        pen=std::min(pen,3*maxpen); p=p+nn*pen; p=p-fric(p-q,nn,pen,mus,mus*0.9f); hit=true;
      }
      if(hit){x[i]={R[0]*p.x+R[1]*p.y+R[2]*p.z+O[0],R[3]*p.x+R[4]*p.y+R[5]*p.z+O[1],R[6]*p.x+R[7]*p.y+R[8]*p.z+O[2]}; held[i]=1;}
    }
    float mx=0;
    for(int i=0;i<n;i++){
      if(!act[i]){ V m0=x[i]-o[i]; if(dot(m0,m0)<eps*eps*4){x[i]=o[i]; continue;} act[i]=1; wake[i]=6; }
      container(B[0],x[i],o[i],r,muw); container(B[1],x[i],o[i],r,muw);
      if(x[i].z<zt+r){float pen=zt+r-x[i].z; x[i].z+=pen; V nz={0,0,1}; x[i]=x[i]-fric(x[i]-o[i],nz,pen,muw,muw);}
      V d=x[i]-o[i]; float l=len(d);
      if(l<eps && !(held[i]&&moving)){x[i]=o[i]; v[i]={0,0,0};}
      else { v[i]=d*(damp/dt); float sp=l/dt; if(sp>1.6f) v[i]=v[i]*(1.6f/sp); }
      if(l>3*eps) wake[i]=std::max(wake[i],6);
      V m=x[i]-xb[i]; mx=std::max(mx,dot(m,m));
    }
    for(int ii=0;ii<n;ii++){int i=ord[ii]; for(int k=start[ii];k<start[ii+1];k++){int j=nb[k];
        V a=x[i]-o[i],b=x[j]-o[j]; float th2=16*eps*eps; bool fa=dot(a,a)>th2,fb=dot(b,b)>th2; if(!fa&&!fb) continue;
        V d=x[i]-x[j]; if(dot(d,d)>D*D*1.2f) continue; if(fa) wake[j]=std::max(wake[j],4); if(fb) wake[i]=std::max(wake[i],4); }}
    if(mx>skin*skin*0.25f) rebuild=true;
    if(every>0 && (s+1)%every==0){std::memcpy(out+3*n*frame,x,sizeof(V)*n); frame++;}
  }
  return frame;
}
// depth buffer rasteriser; cam-space input (x right, y down, z forward)
void spheres(int n,const float*p,const float*rad,const int*col,float f,float cx,float cy,int W,int H,float*z,int*id){
  for(int i=0;i<n;i++){float X=p[3*i],Y=p[3*i+1],Z=p[3*i+2]; if(Z<0.05f)continue;
    float u=cx+f*X/Z,v=cy+f*Y/Z,rr=f*rad[i]/Z;
    int x0=std::max(0,(int)std::ceil(u-rr)),x1=std::min(W-1,(int)std::floor(u+rr)),y0=std::max(0,(int)std::ceil(v-rr)),y1=std::min(H-1,(int)std::floor(v+rr));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float a=(x-u)/rr,b=(y-v)/rr,q=a*a+b*b; if(q>1)continue; float d=Z-rad[i]*std::sqrt(1-q); if(d<z[y*W+x]){z[y*W+x]=d;id[y*W+x]=col[i];}}
  }
}
void triangles(int n,const float*p,const int*col,float f,float cx,float cy,int W,int H,float*z,int*id){
  for(int i=0;i<n;i++){const float*q=p+9*i; float u[3],v[3],iz[3]; bool ok=true;
    for(int k=0;k<3;k++){if(q[3*k+2]<0.05f){ok=false;break;} iz[k]=1/q[3*k+2]; u[k]=cx+f*q[3*k]*iz[k]; v[k]=cy+f*q[3*k+1]*iz[k];}
    if(!ok)continue;
    float A=(u[1]-u[0])*(v[2]-v[0])-(u[2]-u[0])*(v[1]-v[0]); if(std::fabs(A)<1e-6f)continue;
    int x0=std::max(0,(int)std::ceil(std::min({u[0],u[1],u[2]}))),x1=std::min(W-1,(int)std::floor(std::max({u[0],u[1],u[2]}))),
        y0=std::max(0,(int)std::ceil(std::min({v[0],v[1],v[2]}))),y1=std::min(H-1,(int)std::floor(std::max({v[0],v[1],v[2]})));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      float w1=((x-u[0])*(v[2]-v[0])-(u[2]-u[0])*(y-v[0]))/A,w2=((u[1]-u[0])*(y-v[0])-(x-u[0])*(v[1]-v[0]))/A,w0=1-w1-w2;
      if(w0<-1e-4f||w1<-1e-4f||w2<-1e-4f)continue; float d=1/(w0*iz[0]+w1*iz[1]+w2*iz[2]); if(d<z[y*W+x]){z[y*W+x]=d;id[y*W+x]=col[i];}
    }
  }
}
}
