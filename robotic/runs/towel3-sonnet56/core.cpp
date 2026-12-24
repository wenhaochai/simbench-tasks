// Cloth (XPBD particles) with contact/friction against moving boxes, a table and itself; plus a z-buffer rasteriser.
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
struct V{float x,y,z;};
static inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(V a,float s){return {a.x*s,a.y*s,a.z*s};}
static inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
struct Con{int i,j;float L,k;};
// box pose: c(3), R(9, columns = local axes, row major), h(3)
struct Box{V c;V a[3];float h[3];};
static inline Box lerpbox(const float*p,const float*q,float s){
  Box b;float v[15];for(int i=0;i<15;i++)v[i]=p[i]+(q[i]-p[i])*s;
  b.c={v[0],v[1],v[2]};
  for(int k=0;k<3;k++){V a={v[3+k],v[6+k],v[9+k]};float n=sqrtf(dot(a,a))+1e-9f;b.a[k]=a*(1/n);b.h[k]=v[12+k];}
  return b;}
// par: 0 substeps,1 iters,2 mu_table,3 mu_finger,4 mu_self,5 stretch,6 shear,7 bend,8 radius,9 self_dist,10 air,11 table_z,12 damping
extern "C" int simulate(int nx,int ny,const float*x0,int T,int nb,const float*boxes,const float*par,float dtf,float*out){
  int N=nx*ny,sub=(int)par[0],iters=(int)par[1];
  float mut=par[2],muf=par[3],mus=par[4],ks=par[5],ksh=par[6],kb=par[7],r=par[8],ds=par[9],air=par[10],zt=par[11],damp=par[12];
  std::vector<V> x(N),p(N),v(N,{0,0,0});
  for(int i=0;i<N;i++){x[i]={x0[3*i],x0[3*i+1],x0[3*i+2]};}
  std::vector<Con> C;
  auto add=[&](int i,int j,float k){V d=x[i]-x[j];C.push_back({i,j,sqrtf(dot(d,d)),k});};
  for(int b=0;b<ny;b++)for(int a=0;a<nx;a++){int i=b*nx+a;
    if(a+1<nx)add(i,i+1,ks); if(b+1<ny)add(i,i+nx,ks);
    if(a+1<nx&&b+1<ny){add(i,i+nx+1,ksh);add(i+1,i+nx,ksh);}
    if(a+2<nx)add(i,i+2,kb); if(b+2<ny)add(i,i+2*nx,kb);}
  std::vector<std::pair<int,int>> pairs;std::vector<std::vector<int>> cp;std::vector<std::vector<std::pair<int,int>>> ce;
  std::vector<float> nt(N),nf(N*nb),ns;std::vector<int> face(N*nb,0);
  memcpy(out,x0,sizeof(float)*3*N);
  float dt=dtf/sub;
  std::vector<int> order(N);for(int i=0;i<N;i++)order[i]=i;
  for(int f=1;f<T;f++){
    for(int s=0;s<sub;s++){
      std::vector<Box> B(nb),Bp(nb);
      for(int k=0;k<nb;k++){const float*a=boxes+15*((f-1)*nb+k),*b=boxes+15*(f*nb+k);
        B[k]=lerpbox(a,b,float(s+1)/sub);Bp[k]=lerpbox(a,b,float(s)/sub);}
      for(int i=0;i<N;i++){v[i].z-=9.81f*dt;float fa=1-air*dt;v[i]=v[i]*fa;p[i]=x[i];x[i]=x[i]+v[i]*dt;}
      if(s%10==0){ // neighbour pairs (sweep along x)
        pairs.clear();float m=ds+0.006f;
        std::sort(order.begin(),order.end(),[&](int i,int j){return x[i].x<x[j].x||(x[i].x==x[j].x&&i<j);});
        for(int u=0;u<N;u++){int i=order[u];for(int w=u+1;w<N;w++){int j=order[w];if(x[j].x-x[i].x>m)break;
            V d=x[i]-x[j];if(dot(d,d)>m*m)continue;
            if(abs(i%nx-j%nx)<=1&&abs(i/nx-j/nx)<=1)continue;
            if(abs(i%nx-j%nx)+abs(i/nx-j/nx)<=2)continue;
            pairs.push_back({i,j});}}
        ns.assign(pairs.size(),0);
      }
      // colliders near the cloth
      std::vector<int> act;std::vector<V> lo(1,{1e9f,1e9f,1e9f}),hi(1,{-1e9f,-1e9f,-1e9f});
      for(int i=0;i<N;i++){lo[0].x=std::min(lo[0].x,x[i].x);lo[0].y=std::min(lo[0].y,x[i].y);lo[0].z=std::min(lo[0].z,x[i].z);
        hi[0].x=std::max(hi[0].x,x[i].x);hi[0].y=std::max(hi[0].y,x[i].y);hi[0].z=std::max(hi[0].z,x[i].z);}
      for(int k=0;k<nb;k++){Box&b=B[k];float R=sqrtf(b.h[0]*b.h[0]+b.h[1]*b.h[1]+b.h[2]*b.h[2])+r+0.01f;
        if(b.c.x>lo[0].x-R&&b.c.x<hi[0].x+R&&b.c.y>lo[0].y-R&&b.c.y<hi[0].y+R&&b.c.z>lo[0].z-R&&b.c.z<hi[0].z+R)act.push_back(k);}
      cp.resize(nb);ce.resize(nb);
      for(int k:act){Box&b=B[k];float R=sqrtf((b.h[0]+r)*(b.h[0]+r)+(b.h[1]+r)*(b.h[1]+r)+(b.h[2]+r)*(b.h[2]+r))+0.02f;
        cp[k].clear();ce[k].clear();
        for(int i=0;i<N;i++){V d=x[i]-b.c;if(dot(d,d)<R*R)cp[k].push_back(i);}
        for(int i:cp[k]){int a=i%nx,bb=i/nx;if(a+1<nx)ce[k].push_back({i,i+1});if(bb+1<ny)ce[k].push_back({i,i+nx});}}
      std::fill(nt.begin(),nt.end(),0);std::fill(nf.begin(),nf.end(),0);std::fill(ns.begin(),ns.end(),0);
      for(int it=0;it<iters;it++){
        int nc=C.size();
        for(int q=0;q<nc;q++){const Con&c=C[(it&1)?nc-1-q:q];V d=x[c.i]-x[c.j];float l=sqrtf(dot(d,d))+1e-9f;
          V g=d*(0.5f*c.k*(l-c.L)/l);x[c.i]=x[c.i]-g;x[c.j]=x[c.j]+g;}
        for(size_t q=0;q<pairs.size();q++){int i=pairs[q].first,j=pairs[q].second;V d=x[i]-x[j];float l2=dot(d,d);
          if(l2<ds*ds&&l2>1e-12f){float l=sqrtf(l2),pen=ds-l;V g=d*(0.5f*pen/l);x[i]=x[i]+g;x[j]=x[j]-g;ns[q]+=pen;}}
        for(int k:act){Box&b=B[k],&o=Bp[k];float h[3]={b.h[0]+r,b.h[1]+r,b.h[2]+r};
          for(int i:cp[k]){V d=x[i]-b.c;float u=dot(d,b.a[0]);if(fabsf(u)>=h[0])continue;float w=dot(d,b.a[1]);if(fabsf(w)>=h[1])continue;
            float z=dot(d,b.a[2]);if(fabsf(z)>=h[2])continue;
            float l[3]={u,w,z};
            // contact face = the side of the box the particle was on at the start of the substep
            V e=p[i]-o.c;int ax=0;float best=-1e9f,m[3];
            for(int q=0;q<3;q++){m[q]=dot(e,o.a[q]);float g=fabsf(m[q])-h[q];if(g>best){best=g;ax=q;}}
            float sg=m[ax]<0?-1.f:1.f,pen=h[ax]-sg*l[ax];if(pen<=0)continue;
            x[i]=x[i]+b.a[ax]*(sg*pen);nf[i*nb+k]+=pen;face[i*nb+k]=ax;}
          // cloth between grid points: test edge midpoints too, so fingers cannot slip through and hook the towel
          float R2=h[0]*h[0]+h[1]*h[1]+h[2]*h[2];
          for(const auto&ed:ce[k]){int i=ed.first,j=ed.second;V d=(x[i]+x[j])*0.5f-b.c;if(dot(d,d)>=R2)continue;
            float l[3]={dot(d,b.a[0]),dot(d,b.a[1]),dot(d,b.a[2])};if(fabsf(l[0])>=h[0]||fabsf(l[1])>=h[1]||fabsf(l[2])>=h[2])continue;
            V e=(p[i]+p[j])*0.5f-o.c;int ax=0;float best=-1e9f,m=0;
            for(int q=0;q<3;q++){float mq=dot(e,o.a[q]),g=fabsf(mq)-h[q];if(g>best){best=g;ax=q;m=mq;}}
            float sg=m<0?-1.f:1.f,pen=h[ax]-sg*l[ax];if(pen<=0)continue;
            V g=b.a[ax]*(sg*pen);x[i]=x[i]+g;x[j]=x[j]+g;
            nf[i*nb+k]+=pen*0.5f;face[i*nb+k]=ax;nf[j*nb+k]+=pen*0.5f;face[j*nb+k]=ax;}}
        for(int i=0;i<N;i++){float pen=zt+r-x[i].z;if(pen>0){x[i].z+=pen;nt[i]+=pen;}}
      }
      // friction (Coulomb, on the position change of this substep)
      for(int i=0;i<N;i++){
        if(nt[i]>0){float tx=x[i].x-p[i].x,ty=x[i].y-p[i].y,l=sqrtf(tx*tx+ty*ty);
          if(l>1e-12f){float s_=std::min(1.f,mut*nt[i]/l);x[i].x-=tx*s_;x[i].y-=ty*s_;}}
        for(int k:act){float pen=nf[i*nb+k];if(pen<=0)continue;Box&b=B[k],&o=Bp[k];
          V d=x[i]-b.c;V prev=o.c+o.a[0]*dot(d,b.a[0])+o.a[1]*dot(d,b.a[1])+o.a[2]*dot(d,b.a[2]);
          V rel=(x[i]-p[i])-(x[i]-prev);V n=b.a[face[i*nb+k]];
          V t=rel-n*dot(rel,n);float l=sqrtf(dot(t,t));if(l>1e-12f)x[i]=x[i]-t*std::min(1.f,muf*pen/l);}
      }
      for(size_t q=0;q<pairs.size();q++)if(ns[q]>0){int i=pairs[q].first,j=pairs[q].second;V rel=(x[i]-p[i])-(x[j]-p[j]);V d=x[i]-x[j];
          float l=sqrtf(dot(d,d))+1e-9f;V n=d*(1/l);V t=rel-n*dot(rel,n);float tl=sqrtf(dot(t,t));
          if(tl>1e-12f){V g=t*(0.5f*std::min(1.f,mus*ns[q]/tl));x[i]=x[i]-g;x[j]=x[j]+g;}}
      for(int i=0;i<N;i++){v[i]=(x[i]-p[i])*(1/dt);}
      // internal damping along springs
      if(damp>0)for(const Con&c:C){V d=x[c.i]-x[c.j];float l=sqrtf(dot(d,d))+1e-9f;V n=d*(1/l);float rv=dot(v[c.i]-v[c.j],n);V g=n*(0.5f*damp*rv);v[c.i]=v[c.i]-g;v[c.j]=v[c.j]+g;}
    }
    for(int i=0;i<N;i++){if(!(fabsf(x[i].x)<100&&fabsf(x[i].z)<100))return f;out[3*(f*N+i)]=x[i].x;out[3*(f*N+i)+1]=x[i].y;out[3*(f*N+i)+2]=x[i].z;}
  }
  return T;
}
// triangles: camera-space vertices (nt*9), uv (nt*6), colour (nt*3), id (nt). tex<0 uv means flat colour.
extern "C" void raster(int W,int H,float f,int nt,const float*P,const float*UV,const float*col,const uint8_t*id,
    const uint8_t*tex,int tw,int th,uint8_t*img,float*zbuf,uint8_t*ids){
  for(int t=0;t<nt;t++){
    const float*p=P+9*t;float sx[3],sy[3],iz[3];bool bad=false;
    for(int k=0;k<3;k++){float z=p[3*k+2];if(z<0.03f){bad=true;break;}iz[k]=1/z;sx[k]=f*p[3*k]*iz[k]+W*0.5f;sy[k]=f*p[3*k+1]*iz[k]+H*0.5f;}
    if(bad)continue;
    float area=(sx[1]-sx[0])*(sy[2]-sy[0])-(sx[2]-sx[0])*(sy[1]-sy[0]);if(fabsf(area)<1e-6f)continue;
    int x0=std::max(0,(int)floorf(std::min({sx[0],sx[1],sx[2]}))),x1=std::min(W-1,(int)ceilf(std::max({sx[0],sx[1],sx[2]})));
    int y0=std::max(0,(int)floorf(std::min({sy[0],sy[1],sy[2]}))),y1=std::min(H-1,(int)ceilf(std::max({sy[0],sy[1],sy[2]})));
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      float b0=((sx[1]-x)*(sy[2]-y)-(sx[2]-x)*(sy[1]-y))/area,b1=((sx[2]-x)*(sy[0]-y)-(sx[0]-x)*(sy[2]-y))/area,b2=1-b0-b1;
      if(b0<-1e-4f||b1<-1e-4f||b2<-1e-4f)continue;
      float w=b0*iz[0]+b1*iz[1]+b2*iz[2],z=1/w;int o=y*W+x;if(z>=zbuf[o])continue;zbuf[o]=z;ids[o]=id[t];
      if(!img)continue;
      const float*c=col+3*t;
      if(tex&&UV[6*t]>=0){const float*u=UV+6*t;
        float tu=(b0*iz[0]*u[0]+b1*iz[1]*u[2]+b2*iz[2]*u[4])*z,tv=(b0*iz[0]*u[1]+b1*iz[1]*u[3]+b2*iz[2]*u[5])*z;
        int a=std::min(tw-1,std::max(0,(int)(tu+0.5f))),b=std::min(th-1,std::max(0,(int)(tv+0.5f)));
        for(int k=0;k<3;k++)img[3*o+k]=(uint8_t)std::min(255.f,tex[3*(b*tw+a)+k]*c[k]);
      }else for(int k=0;k<3;k++)img[3*o+k]=(uint8_t)c[k];
    }
  }
}
