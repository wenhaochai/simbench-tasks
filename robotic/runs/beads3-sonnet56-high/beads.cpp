// Granular simulator: red beads (spheres) on a table, swept by two brushes of compliant bristles.
// Position-based dynamics with Coulomb friction. The beads are moved ONLY by gravity, contact and friction
// (bead-bead, bead-table, bead-brush). The brushes follow the recorded robot motion; their bristles bend
// under the table and yield to the beads they push.
//   build: g++ -O3 -ffast-math -march=x86-64-v3 -fno-exceptions -fno-rtti -shared -fPIC -static-libgcc beads.cpp -o beads.so
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

struct V3 { float x, y, z; };
static inline V3 operator+(V3 a, V3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V3 operator-(V3 a, V3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V3 operator*(V3 a, float s){return {a.x*s,a.y*s,a.z*s};}
static inline float dot(V3 a, V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline float len(V3 a){return std::sqrt(dot(a,a));}

struct Par {
  float radius;      // bead radius (m)
  float ztable;      // table height (m)
  float mu_table;    // bead-table friction
  float mu_bead;     // bead-bead friction
  float mu_brush;    // bead-bristle friction
  float stiff;       // bristle restoring rate towards its straight rest shape (1/s)
  float yield;       // share of a bead-bristle overlap taken by the bristle (0 rigid .. 1 no push)
  float rb;          // bristle layer half thickness (m)
  float drag;        // bristle tip friction on the table (m of slip resisted per substep)
  float damp;        // air / rolling damping (1/s)
  float substeps;    // per frame
  float iters;       // contact iterations per substep
  float dtframe;     // s
  float curve;       // how far the bent bristle bows towards the table (0 straight chord)
  float cohesion;    // share of a small gap between two beads closed per iteration (beads cling together)
  float creach;      // largest gap over which they cling, in bead radii
  float stick;       // load-independent shear grip between touching beads (m of slip resisted per contact)
  float down;        // share of the downward part of a bristle push that soft bristles keep
};

extern "C" void simulate(int n, const float* pos0, const float* rad, int nf, int ns, const float* roots, const float* tips,
                         const float* stiffmul, const float* par_, float* out_pos, float* out_tips, float* out_mid)
{
  Par P; std::memcpy(&P, par_, sizeof(Par));
  const int K = std::max(1,(int)P.substeps), IT = std::max(1,(int)P.iters);
  const float dt = P.dtframe / K, r = P.radius, zt = P.ztable;
  float rmax = r; for(int i=0;i<n;i++) rmax=std::max(rmax,rad[i]);
  const float d0 = 2*rmax;
  const float g = 9.81f;
  std::vector<V3> x(n), xp(n), v(n, V3{0,0,0});
  std::vector<uint8_t> awake(n, 0); std::vector<int> calm(n, 0);
  for (int i=0;i<n;i++) x[i] = {pos0[3*i],pos0[3*i+1],pos0[3*i+2]};
  xp = x;
  // grid over the table (xy)
  const float G0 = -0.7f, cell = d0*1.02f; const int GN = (int)(1.4f/cell)+2;
  std::vector<int> head(GN*GN, -1), nxt(n, -1), used; used.reserve(n);
  auto cidx=[&](float c){int k=(int)((c-G0)/cell); return k<1?1:(k>GN-2?GN-2:k);};
  // bristle strands
  std::vector<V3> tip(ns), F(ns), T(ns), mid(ns);
  auto get=[&](const float* a,int f,int s){const float* q=a+3*((size_t)f*ns+s); return V3{q[0],q[1],q[2]};};
  for (int s=0;s<ns;s++){ tip[s]=get(tips,0,s); F[s]=get(roots,0,s); if(tip[s].z<zt+P.rb) tip[s].z=zt+P.rb; mid[s]=(F[s]+tip[s])*0.5f; }
  const float sleep_eps = 0.03f*dt, wake_eps = 0.05f*dt;   // m per substep

  auto save=[&](int f){
    for(int i=0;i<n;i++){out_pos[3*((size_t)f*n+i)]=x[i].x; out_pos[3*((size_t)f*n+i)+1]=x[i].y; out_pos[3*((size_t)f*n+i)+2]=x[i].z;}
    for(int s=0;s<ns;s++){ std::memcpy(out_tips+3*((size_t)f*ns+s), &tip[s], 12); std::memcpy(out_mid+3*((size_t)f*ns+s), &mid[s], 12);}
  };
  save(0);
  std::vector<int> act; act.reserve(n);
  for (int f=1; f<nf; f++) {
    for (int k=1; k<=K; k++) {
      const float w = (float)k/K;
      // ---- bristles
      bool brush_low = false;
      for (int s=0;s<ns;s++){
        V3 Fn = get(roots,f-1,s)*(1-w) + get(roots,f,s)*w;
        V3 Tn = get(tips,f-1,s)*(1-w) + get(tips,f,s)*w;
        V3 old = tip[s];
        float L = len(Tn-Fn);
        // carried with the root's rigid motion while in the air, dragging on the table when touching
        bool touching = old.z <= zt+P.rb+0.0015f;
        V3 p = touching ? old : old + (Tn - T[s]);
        if (f==1 && k==1) p = old;
        float a = 1-std::exp(-P.stiff*stiffmul[s]*dt);
        p = p + (Tn-p)*a;
        if (touching && P.drag>0) { // stick-slip on the table
          float dx=p.x-old.x, dy=p.y-old.y, d=std::sqrt(dx*dx+dy*dy);
          float keep = d>P.drag ? (d-P.drag)/d : 0.f; p.x=old.x+dx*keep; p.y=old.y+dy*keep;
        }
        // inextensible, above the table
        V3 e = p-Fn; float le=len(e); if(le>1e-7f) p = Fn + e*(L/le);
        float zmin = zt+P.rb;
        if (p.z < zmin) {
          float h = Fn.z - zmin; if (h<0) h=0;
          float hx=p.x-Fn.x, hy=p.y-Fn.y, hl=std::sqrt(hx*hx+hy*hy);
          float want = L>h ? std::sqrt(L*L-h*h) : 0.f;
          if (hl>1e-6f){ p.x=Fn.x+hx*want/hl; p.y=Fn.y+hy*want/hl; }
          p.z = zmin;
        }
        F[s]=Fn; T[s]=Tn; tip[s]=p;
        V3 m = (Fn+p)*0.5f;
        if (P.curve>0 && Tn.z<zmin) { m.z -= P.curve*std::max(0.f, m.z-zmin); }
        mid[s]=m;
        if (p.z < zt + 2.5f*r + P.rb || Fn.z < zt + 2.5f*r + P.rb) brush_low = true;
      }
      // ---- a sleeping bead that is not lying on the table is re-examined every frame: if what carried it
      //      has moved away it falls, if it is still supported it goes back to sleep
      if (k==1) for(int i=0;i<n;i++) if(!awake[i] && x[i].z > zt+rad[i]+0.25f*r){ awake[i]=1; calm[i]=0; xp[i]=x[i]; v[i]={0,0,0}; }
      // ---- predict awake beads
      act.clear();
      for(int i=0;i<n;i++) if(awake[i]) act.push_back(i);
      if (act.empty() && !brush_low) continue;
      for (int i: act){ xp[i]=x[i]; v[i].z -= g*dt; x[i]=x[i]+v[i]*dt; }
      // ---- grid
      for(int c: used) head[c]=-1; used.clear();
      for(int i=0;i<n;i++){ int c=cidx(x[i].y)*GN+cidx(x[i].x); if(head[c]<0) used.push_back(c); nxt[i]=head[c]; head[c]=i; }
      auto wake=[&](int i){ if(!awake[i]){awake[i]=1; calm[i]=0; xp[i]=x[i]; v[i]={0,0,0}; act.push_back(i);} };
      for (int it=0; it<IT; it++) {
        // ---- brushes
        for (int s=0;s<ns;s++){
          if (tip[s].z > zt+2*r+P.rb && mid[s].z > zt+3*r+P.rb && F[s].z > zt+3*r+P.rb) continue;
          for (int seg=0; seg<2; seg++){
            V3 A = seg? mid[s]:F[s], B = seg? tip[s]:mid[s];
            V3 AB = B-A; float ab2=dot(AB,AB)+1e-12f; float R=rmax+P.rb;
            if (std::min(A.z,B.z) > zt+2*r+R) continue;
            int x0=cidx(std::min(A.x,B.x)-R), x1=cidx(std::max(A.x,B.x)+R);
            int y0=cidx(std::min(A.y,B.y)-R), y1=cidx(std::max(A.y,B.y)+R);
            for(int cy=y0;cy<=y1;cy++) for(int cx=x0;cx<=x1;cx++) for(int i=head[cy*GN+cx]; i>=0; i=nxt[i]){
              V3 q=x[i]-A; float t=dot(q,AB)/ab2; t = t<0?0:(t>1?1:t);
              V3 d = x[i]-(A+AB*t); float d2=dot(d,d);
              const float Ri=rad[i]+P.rb;
              if (d2>=Ri*Ri || d2<1e-12f) continue;
              float dist=std::sqrt(d2), pen=Ri-dist; V3 nrm=d*(1/dist);
              if (nrm.z<0) { nrm.z*=P.down; nrm=nrm*(1/std::max(len(nrm),1e-4f)); }
              wake(i);
              float push = pen*(1-P.yield);
              x[i] = x[i] + nrm*push;
              // friction: the bead is dragged along with the bristle
              float tpos = (seg? 0.5f+0.5f*t : 0.5f*t);
              V3 bv = (tip[s]-T[s])*0.f; (void)bv;
              V3 cur = A+AB*t;
              V3 prevpt = cur - (get(roots,f,s)-get(roots,f-1,s))*(1.f/K);
              V3 rel = (x[i]-xp[i]) - (cur-prevpt);
              V3 tang = rel - nrm*dot(rel,nrm); float tl=len(tang);
              if (tl>1e-9f){ float c = std::min(1.f, P.mu_brush*push/tl); x[i]=x[i]-tang*c; }
              // the bristle gives way
              float back = pen*P.yield*tpos;
              V3 p = tip[s] - nrm*back;
              V3 e=p-F[s]; float le=len(e), L=len(T[s]-F[s]); if(le>1e-7f) p=F[s]+e*(L/le);
              if (p.z<zt+P.rb) p.z=zt+P.rb;
              tip[s]=p;
            }
          }
        }
        // ---- bead-bead
        for (size_t a=0;a<act.size();a++){
          int i=act[a];
          int cx=cidx(x[i].x), cy=cidx(x[i].y);
          for(int oy=-1;oy<=1;oy++) for(int ox=-1;ox<=1;ox++) for(int j=head[(cy+oy)*GN+cx+ox]; j>=0; j=nxt[j]){
            if (j==i || (awake[j] && j<i)) continue;
            V3 d=x[i]-x[j]; float d2=dot(d,d);
            const float dij=rad[i]+rad[j];
            const float reach=dij+P.creach*r;
            if (d2>=reach*reach || d2<1e-12f) continue;
            if (d2>=dij*dij) {   // cohesion between two moving beads
              if (awake[j] && P.cohesion>0) { float dist=std::sqrt(d2), c=0.5f*P.cohesion*(dist-dij)/dist; x[i]=x[i]-d*c; x[j]=x[j]+d*c; }
              continue;
            }
            float dist=std::sqrt(d2), pen=dij-dist; V3 nrm=d*(1/dist);
            // lighter beads give way more
            const float mi=rad[i]*rad[i]*rad[i], mj=rad[j]*rad[j]*rad[j];
            float wi=mj/(mi+mj), wj=1-wi;
            if(!awake[j]){
              V3 m=x[i]-xp[i];
              if (dot(m,m) > wake_eps*wake_eps && pen > 0.02f*r) { wake(j); }
              else { wi=1.f; wj=0.f; }
            }
            x[i]=x[i]+nrm*(pen*wi); if(wj>0) x[j]=x[j]-nrm*(pen*wj);
            V3 rel=(x[i]-xp[i]) - (awake[j]? x[j]-xp[j] : V3{0,0,0});
            V3 tang=rel-nrm*dot(rel,nrm); float tl=len(tang);
            if(tl>1e-9f){ float c=std::min(1.f, (P.mu_bead*pen+P.stick)/tl); x[i]=x[i]-tang*(c*wi); if(wj>0) x[j]=x[j]+tang*(c*wj); }
          }
        }
        // ---- table
        for (int i: act){
          float pen = zt+rad[i] - x[i].z;
          if (pen>0){
            x[i].z = zt+rad[i];
            float dx=x[i].x-xp[i].x, dy=x[i].y-xp[i].y, d=std::sqrt(dx*dx+dy*dy);
            if(d>1e-9f){ float c=std::min(1.f, P.mu_table*pen/d); x[i].x-=dx*c; x[i].y-=dy*c; }
          }
        }
      }
      // ---- velocities and sleeping
      const float damp = std::exp(-P.damp*dt), vmax=1.2f;
      for (int i: act){
        V3 m=x[i]-xp[i];
        v[i]=m*(damp/dt);
        float sp=len(v[i]); if(sp>vmax) v[i]=v[i]*(vmax/sp);
        if (v[i].z>0.15f) v[i].z=0.15f;   // no popcorn from resolved overlaps
        if (dot(m,m) < sleep_eps*sleep_eps) { if(++calm[i]>4){awake[i]=0; v[i]={0,0,0};} } else calm[i]=0;
      }
    }
    save(f);
  }
}

// coverage of each pixel by the beads (spheres seen by the pinhole camera with one radial distortion term)
extern "C" void render_beads(int n, const float* pos, const float* cam /* R9 t3 f2 c2 k1 */, const float* rvis, float* cov)
{
  const int W=224, S=3;
  static uint16_t bits[W*W]; std::memset(bits,0,sizeof(bits));
  const float *R=cam, *t=cam+9; float fx=cam[12], fy=cam[13], cx=cam[14], cy=cam[15], k1=cam[16];
  for(int i=0;i<n;i++){
    const float* p=pos+3*i;
    float X=R[0]*p[0]+R[1]*p[1]+R[2]*p[2]+t[0], Y=R[3]*p[0]+R[4]*p[1]+R[5]*p[2]+t[1], Z=R[6]*p[0]+R[7]*p[1]+R[8]*p[2]+t[2];
    if(Z<0.05f) continue;
    float a=X/Z,b=Y/Z, r2=std::min(a*a+b*b,3.f), s=1+k1*r2;
    float u=fx*a*s+cx, v=fy*b*s+cy, rx=rvis[i]*fx/Z, ry=rvis[i]*fy/Z;
    if(u<-5||v<-5||u>W+5||v>W+5) continue;
    int u0=std::max(0,(int)std::floor(u-rx-0.5f)), u1=std::min(W-1,(int)std::ceil(u+rx+0.5f));
    int v0=std::max(0,(int)std::floor(v-ry-0.5f)), v1=std::min(W-1,(int)std::ceil(v+ry+0.5f));
    for(int y=v0;y<=v1;y++) for(int x=u0;x<=u1;x++){
      uint16_t m=0;
      for(int sy=0;sy<S;sy++){ float dy=(y-0.5f+(sy+0.5f)/S - v)/ry;
        for(int sx=0;sx<S;sx++){ float dx=(x-0.5f+(sx+0.5f)/S - u)/rx; if(dx*dx+dy*dy<=1) m|=1u<<(sy*S+sx); } }
      bits[y*W+x]|=m;
    }
  }
  for(int i=0;i<W*W;i++) cov[i]=__builtin_popcount(bits[i])/(float)(S*S);
}
