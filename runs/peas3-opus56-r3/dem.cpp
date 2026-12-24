// Discrete element simulation of dried peas (spheres with friction and rolling resistance)
// against a moving scoop (thin triangles) and two fixed open containers.
// Forces: gravity, elastic-damped normal contact, Coulomb friction with elastic history,
// rolling friction with elastic history. The scoop is kinematic; peas only feel it by contact.
#include <cmath>
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif
#include <vector>
#include <cstring>
#include <algorithm>
typedef float F;
struct V{F x,y,z;};
static inline V operator+(V a,V b){return{a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return{a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(V a,F s){return{a.x*s,a.y*s,a.z*s};}
static inline F dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline V cross(V a,V b){return{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static inline F len(V a){return sqrtf(dot(a,a));}
struct Mat{F mu,mur,co;}; // friction, rolling friction, interlock (weak attraction, N)
struct Par{F kn,kt,cn,ct,m,I,g,dt;Mat pp,scoop,wall;};
struct Pair{int i,j;V s,q;};
struct Slot{V s,q;bool on;};
// open container: rounded rectangle whose size varies linearly from floor to rim
struct Box{F cx,cy,c,s,hx0,hy0,hx1,hy1,r,z0,z1,th;};
static const int NT=8,NW=NT+5; // scoop triangles, 2*(floor,wall)+ground
struct Sim{
  int n;Par p;F skin;
  std::vector<V>x,v,w,f,t,x0;std::vector<F>R;std::vector<Pair>pr;std::vector<Slot>wl;
  std::vector<char>act;std::vector<int>ai,ap; // awake peas, pairs with an awake pea
  void lists(){ai.clear();ap.clear();for(int i=0;i<n;i++)if(act[i])ai.push_back(i);for(int e=0;e<(int)pr.size();e++)if(act[pr[e].i]||act[pr[e].j])ap.push_back(e);}
  Box bx[2];F ground;
  int nt;int tri[NT][3];V pt[16],pv[16];int np;
  // blocks for sleeping
  static constexpr F bs=0.02f;static const int BX=40,BY=40,BZ=30;
  std::vector<float>timer;std::vector<int>blk;std::vector<V>ptm;
  F ox=-0.05f,oy=-0.3f,oz=-0.1f;
  int block(V a){int i=(int)((a.x-ox)/bs),j=(int)((a.y-oy)/bs),k=(int)((a.z-oz)/bs);
    i=std::min(std::max(i,1),BX-2);j=std::min(std::max(j,1),BY-2);k=std::min(std::max(k,1),BZ-2);return (i*BY+j)*BZ+k;}
};
static void contact(Sim&S,const Mat&m,F over,V n,V vr,V wr,F Ri,V&s,V&q,V&fo,V&to,F meff){
  // n: unit normal pointing to body i; vr: velocity of i minus other at the contact; wr: relative spin
  Par&p=S.p;F dt=p.dt;F vn=dot(vr,n);
  F fn=p.kn*over-p.cn*meff*vn;if(fn<0)fn=0;
  V vt=vr-n*vn;
  s=s-n*dot(s,n);s=s+vt*dt;
  V ft=s*(-p.kt)-vt*(p.ct*meff);
  F l=len(ft),mx=m.mu*fn;
  if(l>mx){F k=mx/(l+1e-20f);ft=ft*k;s=(ft+vt*(p.ct*meff))*(-1/p.kt);}
  // rolling: elastic up to a torque limit
  F kr=p.kn*Ri*Ri*0.1f;q=q+wr*dt;V tr=q*(-kr);F lt=len(tr),mt=m.mur*Ri*fn;
  if(lt>mt){F k=mt/(lt+1e-20f);tr=tr*k;q=tr*(-1/kr);}
  fo=n*(fn-m.co)+ft;to=tr;
}
static V closestTri(V p,V a,V b,V c){
  V ab=b-a,ac=c-a,ap=p-a;F d1=dot(ab,ap),d2=dot(ac,ap);if(d1<=0&&d2<=0)return a;
  V bp=p-b;F d3=dot(ab,bp),d4=dot(ac,bp);if(d3>=0&&d4<=d3)return b;
  F vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0)return a+ab*(d1/(d1-d3));
  V cp=p-c;F d5=dot(ab,cp),d6=dot(ac,cp);if(d6>=0&&d5<=d6)return c;
  F vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0)return a+ac*(d2/(d2-d6));
  F va=d3*d6-d5*d4;if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0)return b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6)));
  F dn=1/(va+vb+vc);return a+ab*(vb*dn)+ac*(vc*dn);
}
static void rebuild(Sim&S){
  int n=S.n;S.skin=(S.ai.size()&&S.ai.size()<1500)?0.005f:0.0025f; // few awake peas: longer list, fewer rebuilds
  F cs=0.0f;for(int i=0;i<n;i++)cs=std::max(cs,2*S.R[i]);cs+=S.skin;
  V lo={1e9f,1e9f,1e9f},hi={-1e9f,-1e9f,-1e9f};
  for(auto&a:S.x){lo.x=std::min(lo.x,a.x);lo.y=std::min(lo.y,a.y);lo.z=std::min(lo.z,a.z);hi.x=std::max(hi.x,a.x);hi.y=std::max(hi.y,a.y);hi.z=std::max(hi.z,a.z);}
  int nx=std::min(200,(int)((hi.x-lo.x)/cs)+1),ny=std::min(200,(int)((hi.y-lo.y)/cs)+1),nz=std::min(120,(int)((hi.z-lo.z)/cs)+1);
  std::vector<int>cid(n);
  auto C=[&](V a,int&i,int&j,int&k){i=std::min(nx-1,(int)((a.x-lo.x)/cs));j=std::min(ny-1,(int)((a.y-lo.y)/cs));k=std::min(nz-1,(int)((a.z-lo.z)/cs));};
  // old contacts with history, by lower index
  std::vector<int>oh(n,-1),on(S.pr.size());std::vector<Pair>old;old.swap(S.pr);
  for(int e=0;e<(int)old.size();e++){Pair&q=old[e];if(dot(q.s,q.s)+dot(q.q,q.q)>0){on[e]=oh[q.i];oh[q.i]=e;}}
  std::vector<int>st(nx*ny*nz+1,0),ord(n);
  for(int a=0;a<n;a++){int i,j,k;C(S.x[a],i,j,k);cid[a]=(i*ny+j)*nz+k;st[cid[a]+1]++;}
  for(size_t c=1;c<st.size();c++)st[c]+=st[c-1];
  {std::vector<int>cur(st.begin(),st.end()-1);for(int a=0;a<n;a++)ord[cur[cid[a]]++]=a;}
  std::vector<V>xs(n);std::vector<F>rs(n);for(int e=0;e<n;e++){xs[e]=S.x[ord[e]];rs[e]=S.R[ord[e]];}
  auto test=[&](int e,int from,int to){V xa=xs[e];F ra=rs[e]+S.skin;for(int g=from;g<to;g++){V d=xa-xs[g];F r=ra+rs[g];
      if(dot(d,d)<r*r){int a=ord[e],b=ord[g];if(!S.act[a]&&!S.act[b]&&0)continue;if(a>b)std::swap(a,b);Pair q={a,b,{0,0,0},{0,0,0}};
        for(int h=oh[a];h>=0;h=on[h])if(old[h].j==b){q.s=old[h].s;q.q=old[h].q;break;}S.pr.push_back(q);}}};
  for(int e=0;e<n;e++){int c=cid[ord[e]],k=c%nz,j=(c/nz)%ny,i=c/nz/ny;
    test(e,e+1,st[c+1+(k+1<nz)]);
    for(int o=0;o<4;o++){int I=i+(o>0),J=j+(o==0?1:o-2);if(I>=nx||J<0||J>=ny)continue;int b=(I*ny+J)*nz;test(e,st[b+std::max(k-1,0)],st[b+std::min(k+1,nz-1)+1]);}}
  S.x0=S.x;S.lists();
}
extern "C"{
Sim* dem_new(int n,const F*x,const F*R,const F*par,const F*boxes,F ground,int nt,const int*tri){
  Sim*S=new Sim;S->n=n;S->x.resize(n);S->R.assign(R,R+n);memcpy(S->x.data(),x,12*n);
  V z={0,0,0};S->v.assign(n,z);S->w.assign(n,z);S->f.assign(n,z);S->t.assign(n,z);S->act.assign(n,1);
  S->wl.assign((size_t)n*NW,Slot{z,z,false});S->skin=0.0025f;
  Par&p=S->p;p.kn=par[0];p.kt=par[1];p.cn=par[2];p.ct=par[3];p.m=par[4];p.g=par[5];p.dt=par[6];
  p.pp={par[7],par[8],par[13]};p.scoop={par[9],par[10],0};p.wall={par[11],par[12],0};
  memcpy(S->bx,boxes,sizeof(Box)*2);S->ground=ground;S->nt=nt;memcpy(S->tri,tri,12*nt);S->np=0;
  S->timer.assign(Sim::BX*Sim::BY*Sim::BZ,0.3f);S->blk.resize(n);
  rebuild(*S);return S;}
void dem_free(Sim*S){delete S;}
void dem_get(Sim*S,F*x,F*v){memcpy(x,S->x.data(),12*S->n);memcpy(v,S->v.data(),12*S->n);}
// move the scoop vertices linearly from A to B over ns steps
void dem_run(Sim*Sp,int ns,int np,const F*A,const F*B){
  Sim&S=*Sp;Par&p=S.p;F dt=p.dt;int n=S.n;
#if defined(__SSE2__)
  _mm_setcsr(_mm_getcsr()|0x8040); // no denormals
#endif
  V vel[16];for(int k=0;k<np;k++){for(int c=0;c<3;c++)((F*)&vel[k])[c]=(B[3*k+c]-A[3*k+c])/(ns*dt);}
  S.np=np;if((int)S.ptm.size()!=np){S.ptm.assign(np,V{9,9,9});}
  for(int st=0;st<ns;st++){
    F a=(st+1)/(F)ns;
    for(int k=0;k<np;k++){S.pt[k]=V{A[3*k]+(B[3*k]-A[3*k])*a,A[3*k+1]+(B[3*k+1]-A[3*k+1])*a,A[3*k+2]+(B[3*k+2]-A[3*k+2])*a};}
    // activity, every 20 steps
    if(st%20==0){
      const int BY=Sim::BY,BZ=Sim::BZ;
      F md=0;for(int k=0;k<np;k++)md=std::max(md,len(S.pt[k]-S.ptm[k]));
      auto wake=[&](int b){for(int i=-1;i<2;i++)for(int j=-1;j<2;j++)for(int k=-1;k<2;k++)S.timer[b+(i*BY+j)*BZ+k]=0.15f;};
      if(md>0.0003f&&np){V lo=S.pt[0],hi=lo;for(int k=0;k<np;k++){V q=S.pt[k];S.ptm[k]=q;lo.x=std::min(lo.x,q.x);lo.y=std::min(lo.y,q.y);lo.z=std::min(lo.z,q.z);hi.x=std::max(hi.x,q.x);hi.y=std::max(hi.y,q.y);hi.z=std::max(hi.z,q.z);}
        F h=Sim::bs;for(F x=lo.x;x<hi.x+h;x+=h)for(F y=lo.y;y<hi.y+h;y+=h)for(F z=lo.z;z<hi.z+h;z+=h)wake(S.block(V{x,y,z}));}
      for(int i=0;i<n;i++){int b=S.blk[i]=S.block(S.x[i]);if(S.act[i]&&dot(S.v[i],S.v[i])>0.01f*0.01f)wake(b);}
      for(int i=0;i<n;i++){char c=S.timer[S.blk[i]]>0;if(!c){S.v[i]=S.w[i]=V{0,0,0};}S.act[i]=c;}
      for(auto&t:S.timer)if(t>0)t-=20*dt;
      S.lists();
    }
    if(st%4==0){F lim=S.skin*0.45f;lim*=lim;for(int i:S.ai){V d=S.x[i]-S.x0[i];if(dot(d,d)>lim){rebuild(S);break;}}}
    for(int i:S.ai){S.f[i]=V{0,0,-p.g*p.m};S.t[i]=V{0,0,0};}
    F mh=p.m*0.5f;
    for(int e:S.ap){Pair&q=S.pr[e];int i=q.i,j=q.j;
      V d=S.x[i]-S.x[j];F rr=S.R[i]+S.R[j],d2=dot(d,d);
      if(d2>=rr*rr){q.s=q.q=V{0,0,0};continue;}
      F l=sqrtf(d2)+1e-12f;V nn=d*(1/l);
      V sp=S.w[i]*S.R[i]+S.w[j]*S.R[j];V vr=S.v[i]-S.v[j]-cross(sp,nn);
      V fo,to;contact(S,p.pp,rr-l,nn,vr,S.w[i]-S.w[j],S.R[i],q.s,q.q,fo,to,mh);
      V tt=cross(nn,fo);
      S.f[i]=S.f[i]+fo;S.f[j]=S.f[j]-fo;S.t[i]=S.t[i]-tt*S.R[i]+to;S.t[j]=S.t[j]-tt*S.R[j]-to;
    }
    // scoop + walls
    V tn[NT],tlo[NT],thi[NT];
    V slo={9,9,9},shi={-9,-9,-9};
    for(int k=0;k<S.nt&&np;k++){V A0=S.pt[S.tri[k][0]],B0=S.pt[S.tri[k][1]],C0=S.pt[S.tri[k][2]];
      tn[k]=cross(B0-A0,C0-A0);tn[k]=tn[k]*(1/len(tn[k]));
      tlo[k]=V{std::min(A0.x,std::min(B0.x,C0.x)),std::min(A0.y,std::min(B0.y,C0.y)),std::min(A0.z,std::min(B0.z,C0.z))};
      thi[k]=V{std::max(A0.x,std::max(B0.x,C0.x)),std::max(A0.y,std::max(B0.y,C0.y)),std::max(A0.z,std::max(B0.z,C0.z))};
      slo=V{std::min(slo.x,tlo[k].x),std::min(slo.y,tlo[k].y),std::min(slo.z,tlo[k].z)};shi=V{std::max(shi.x,thi[k].x),std::max(shi.y,thi[k].y),std::max(shi.z,thi[k].z)};}
    for(int i:S.ai){
      V x=S.x[i];F R=S.R[i];Slot*sl=&S.wl[(size_t)i*NW];
      auto hit=[&](int s,const Mat&m,F over,V nn,V vw){
        Slot&q=sl[s];if(!q.on){q.on=true;q.s=q.q=V{0,0,0};}
        V vr=S.v[i]-vw-cross(S.w[i]*R,nn);V fo,to;contact(S,m,over,nn,vr,S.w[i],R,q.s,q.q,fo,to,p.m);
        S.f[i]=S.f[i]+fo;S.t[i]=S.t[i]-cross(nn,fo)*R+to;};
      bool near=np&&x.x>slo.x-R&&x.x<shi.x+R&&x.y>slo.y-R&&x.y<shi.y+R&&x.z>slo.z-R&&x.z<shi.z+R;
      for(int k=0;k<S.nt;k++){
        if(near&&x.x>tlo[k].x-R&&x.x<thi[k].x+R&&x.y>tlo[k].y-R&&x.y<thi[k].y+R&&x.z>tlo[k].z-R&&x.z<thi[k].z+R){
          V a0=S.pt[S.tri[k][0]],b0=S.pt[S.tri[k][1]],c0=S.pt[S.tri[k][2]];
          if(fabsf(dot(x-a0,tn[k]))<R){V c=closestTri(x,a0,b0,c0);V d=x-c;F l=len(d);
            if(l<R&&l>1e-9f){
              // velocity of the scoop at c: barycentric
              V e0=b0-a0,e1=c0-a0,e2=c-a0;F d00=dot(e0,e0),d01=dot(e0,e1),d11=dot(e1,e1),d20=dot(e2,e0),d21=dot(e2,e1),dn=1/(d00*d11-d01*d01);
              F b1=(d11*d20-d01*d21)*dn,b2=(d00*d21-d01*d20)*dn;
              V vw=vel[S.tri[k][0]]*(1-b1-b2)+vel[S.tri[k][1]]*b1+vel[S.tri[k][2]]*b2;
              hit(k,p.scoop,R-l,d*(1/l),vw);continue;}}}
        sl[k].on=false;}
      V zv={0,0,0};
      for(int b=0;b<2;b++){Box&B0=S.bx[b];Slot*q=sl+NT+2*b;bool h0=false,h1=false;
        F dx=x.x-B0.cx,dy=x.y-B0.cy;F lx=dx*B0.c+dy*B0.s,ly=-dx*B0.s+dy*B0.c;
        if(fabsf(lx)<B0.hx1+0.02f&&fabsf(ly)<B0.hy1+0.02f&&x.z<B0.z1+R){
          F u=(std::min(x.z,B0.z1)-B0.z0)/(B0.z1-B0.z0);if(u<0)u=0;
          F hx=B0.hx0+(B0.hx1-B0.hx0)*u-B0.r,hy=B0.hy0+(B0.hy1-B0.hy0)*u-B0.r;
          F ax=fabsf(lx)-hx,ay=fabsf(ly)-hy,sd,nx,ny;
          if(ax>0&&ay>0){F l=sqrtf(ax*ax+ay*ay);sd=l-B0.r;nx=ax/l;ny=ay/l;}else if(ax>ay){sd=ax-B0.r;nx=1;ny=0;}else{sd=ay-B0.r;nx=0;ny=1;}
          if(lx<0)nx=-nx;if(ly<0)ny=-ny;
          F sl_=nx*nx*(B0.hx1-B0.hx0)+ny*ny*(B0.hy1-B0.hy0);sl_/=(B0.z1-B0.z0);F cs=1/sqrtf(1+sl_*sl_);
          V out={(nx*B0.c-ny*B0.s)*cs,(nx*B0.s+ny*B0.c)*cs,-sl_*cs};
          if(x.z>B0.z1){ // rim edge
            F s2=sd<0?std::min(sd+0.f,0.f):std::max(sd-B0.th,0.f),dz=x.z-B0.z1;F l=sqrtf(s2*s2+dz*dz);
            if(l<R){V o={(nx*B0.c-ny*B0.s)*s2,(nx*B0.s+ny*B0.c)*s2,dz};hit(NT+2*b+1,p.wall,R-l,o*(1/(l+1e-12f)),zv);h1=true;}
          }else if(sd<B0.th*0.5f){
            F g=-sd*cs;if(g<R){hit(NT+2*b+1,p.wall,R-g,out*(-1),zv);h1=true;}
            if(x.z-B0.z0<R){hit(NT+2*b,p.wall,R-(x.z-B0.z0),V{0,0,1},zv);h0=true;}
          }else{F g=(sd-B0.th)*cs;if(g<R&&x.z>B0.z0-0.004f){hit(NT+2*b+1,p.wall,R-g,out,zv);h1=true;}}
        }
        if(!h0)q[0].on=false;if(!h1)q[1].on=false;
      }
      if(x.z-S.ground<R)hit(NW-1,p.wall,R-(x.z-S.ground),V{0,0,1},zv);else sl[NW-1].on=false;
    }
    F im=dt/p.m;
    for(int i:S.ai){
      S.v[i]=S.v[i]+S.f[i]*im;F I=0.4f*p.m*S.R[i]*S.R[i];S.w[i]=S.w[i]*(1-0.5f*dt)+S.t[i]*(dt/I);
      F sp=dot(S.v[i],S.v[i]);if(sp>16){S.v[i]=S.v[i]*(4/sqrtf(sp));}
      S.x[i]=S.x[i]+S.v[i]*dt;}
  }
}
}
extern "C" int dem_active(Sim*S){int c=0;for(char a:S->act)c+=a;return c;}
extern "C" int dem_pairs(Sim*S){return (int)S->pr.size();}
