// Band simulator (position based dynamics with contact and friction) and a small z-buffer rasterizer.
#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>
struct V{double x,y,z;};
static inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static inline V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
static inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static inline double len(V a){return std::sqrt(dot(a,a));}
struct Con{int a,b;double rest,k,kc;};
struct Smp{int a,b;double wa,wb;};   // collision sample: a particle or a point on an edge
// P: parameters; see simulate() for the order
extern "C" void simulate(const double*P,int nf,const double*t,int nc,const double*caps,const double*rad,
        const double*pil,int rows,int N,const double*init,const double*rest_len_pos,double*out){
    const double zf=P[0],xw=P[1],rb=P[2],mur=P[3],mup=P[4],muf=P[5],ks=P[6],kcomp=P[7],kb=P[8],damp=P[9],h=P[10],Ls=P[11],kl=P[12],kd=P[13],kfar=P[14];
    int np=rows*N; std::vector<V> x(np),prev(np);
    for(int i=0;i<np;i++){x[i]={init[3*i],init[3*i+1],init[3*i+2]};prev[i]=x[i];}
    auto R=[&](int i){return V{rest_len_pos[3*i],rest_len_pos[3*i+1],rest_len_pos[3*i+2]};};
    std::vector<Con> C; std::vector<Smp> S;
    auto add=[&](int a,int b,double s,double k,double kc){C.push_back({a,b,len(R(a)-R(b))*s,k,kc});};
    for(int r=0;r<rows;r++)for(int i=0;i<N;i++){
        int a=r*N+i,b=r*N+(i+1)%N,c=r*N+(i+2)%N,d=r*N+(i+4)%N;
        add(a,b,Ls,ks,ks*kcomp); add(a,c,Ls,kb,kb); add(a,d,Ls,kb*kl,kb*kl);
        if(kfar>0){ add(a,r*N+(i+8)%N,Ls,0,kfar); add(a,r*N+(i+16)%N,Ls,0,kfar); }
        S.push_back({a,a,1,0}); S.push_back({a,b,0.5,0.5});
        if(r+1<rows){int e=a+N,f=b+N; add(a,e,1,0.5,0.5); add(a,f,std::sqrt(Ls),kd,kd*0.33); add(b,e,std::sqrt(Ls),kd,kd*0.33); S.push_back({a,e,0.5,0.5});}
        if(r==0&&rows==3) add(a,a+2*N,1,kd*0.67,kd*0.67);
    }
    std::vector<V> cp0(nc*2),cp1(nc*2); std::vector<double> lo(nc*3),hi(nc*3);
    auto store=[&](int f){for(int i=0;i<np;i++){out[(f*np+i)*3]=x[i].x;out[(f*np+i)*3+1]=x[i].y;out[(f*np+i)*3+2]=x[i].z;}};
    store(0);
    for(int f=1;f<nf;f++){
        double T=std::min(std::max(t[f]-t[f-1],0.01),0.5); int ns=std::max(1,(int)std::lround(T/h)); double dt=T/ns;
        const double*c0=caps+(size_t)(f-1)*nc*6,*c1=caps+(size_t)f*nc*6;
        bool still=true; for(int k=0;k<nc*6;k++) if(std::fabs(c1[k]-c0[k])>2e-5){still=false;break;}
        for(int s=1;s<=ns;s++){
            if(still&&s>20){ double mv=0; for(int i=0;i<np;i++){V d=x[i]-prev[i];mv=std::max(mv,dot(d,d));} if(mv<4e-12) break; }
            double u=double(s)/ns,u0=double(s-1)/ns;
            for(int k=0;k<nc*2;k++){V a={c0[3*k],c0[3*k+1],c0[3*k+2]},b={c1[3*k],c1[3*k+1],c1[3*k+2]};cp0[k]=a+(b-a)*u0;cp1[k]=a+(b-a)*u;}
            for(int k=0;k<nc;k++){double r=std::max(rad[2*k],rad[2*k+1])+rb;V a=cp1[2*k],b=cp1[2*k+1];
                lo[3*k]=std::min(a.x,b.x)-r;hi[3*k]=std::max(a.x,b.x)+r;lo[3*k+1]=std::min(a.y,b.y)-r;hi[3*k+1]=std::max(a.y,b.y)+r;lo[3*k+2]=std::min(a.z,b.z)-r;hi[3*k+2]=std::max(a.z,b.z)+r;}
            double dm=std::max(0.0,1-damp*dt);
            for(int i=0;i<np;i++){V v=(x[i]-prev[i])*dm;double l=len(v);if(l>0.004)v=v*(0.004/l);prev[i]=x[i];x[i]=x[i]+v;x[i].z-=9.81*dt*dt;}
            for(int it=0;it<2;it++){
                int m=C.size();
                for(int j=0;j<m;j++){const Con&c=C[(it&1)?m-1-j:j];V d=x[c.b]-x[c.a];double l=len(d);if(l<1e-9)continue;
                    double e=l-c.rest; V q=d*(0.5*(e>0?c.k:c.kc)*e/l); x[c.a]=x[c.a]+q; x[c.b]=x[c.b]-q;}
            }
            // contacts
            auto apply=[&](const Smp&sm,V p,V q,V nrm,double depth,V cdisp,double mu){
                // q: corrected position of the sample; friction acts on motion relative to the collider
                V pp=prev[sm.a]*sm.wa+prev[sm.b]*sm.wb;
                V d=(q-pp)-cdisp; V tg=d-nrm*dot(d,nrm); double l=len(tg);
                if(l>1e-12){double cut=(l<=mu*depth)?1.0:std::min(1.0,0.8*mu*depth/l); q=q-tg*cut;}
                V dp=q-p; double nw=sm.wa*sm.wa+sm.wb*sm.wb;
                x[sm.a]=x[sm.a]+dp*(sm.wa/nw); if(sm.b!=sm.a) x[sm.b]=x[sm.b]+dp*(sm.wb/nw);
            };
            for(const Smp&sm:S){
                auto pos=[&](){return sm.a==sm.b?x[sm.a]:x[sm.a]*sm.wa+x[sm.b]*sm.wb;};
                V p=pos();
                // table
                if(p.z<zf+rb){V q=p;q.z=zf+rb;apply(sm,p,q,{0,0,1},q.z-p.z,{0,0,0},muf);p=pos();}
                // back wall
                if(p.x>xw-rb){V q=p;q.x=xw-rb;apply(sm,p,q,{-1,0,0},p.x-q.x,{0,0,0},mup);p=pos();}
                // pillars: horizontal stem along x with a wider cap at its free end
                for(int k=0;k<3;k++){
                    const double*g=pil+7*k; double y=g[0],z=g[1],xc=g[2],tc=g[3],rs=g[4],rc=g[5];
                    double dy=p.y-y,dz=p.z-z,rr=dy*dy+dz*dz,R1=rc+rb;
                    if(rr>R1*R1||p.x<xc-rb) continue;
                    double r=std::sqrt(rr); if(r<1e-9) continue; V nr={0,dy/r,dz/r};
                    if(p.x<xc+tc+rb){
                        double pr=R1-r,pfront=p.x-(xc-rb),pback=(xc+tc+rb)-p.x;
                        if(r<rs+rb && p.x>xc+tc) {V q=p+nr*(rs+rb-r);apply(sm,p,q,nr,rs+rb-r,{0,0,0},mup);}
                        else if(pr<=pfront&&pr<=pback){V q=p+nr*pr;apply(sm,p,q,nr,pr,{0,0,0},mup);}
                        else if(pfront<=pback){V q=p;q.x-=pfront;apply(sm,p,q,{-1,0,0},pfront,{0,0,0},mup);}
                        else {V q=p;q.x+=pback;apply(sm,p,q,{1,0,0},pback,{0,0,0},mup);}
                        p=pos();
                    } else if(r<rs+rb){V q=p+nr*(rs+rb-r);apply(sm,p,q,nr,rs+rb-r,{0,0,0},mup);p=pos();}
                }
                // robot: tapered capsules moving with the recorded joints
                for(int k=0;k<nc;k++){
                    if(p.x<lo[3*k]||p.x>hi[3*k]||p.y<lo[3*k+1]||p.y>hi[3*k+1]||p.z<lo[3*k+2]||p.z>hi[3*k+2])continue;
                    V a=cp1[2*k],b=cp1[2*k+1],ab=b-a; double s0=dot(p-a,ab)/std::max(dot(ab,ab),1e-12); s0=std::min(1.0,std::max(0.0,s0));
                    V c=a+ab*s0; V d=p-c; double l=len(d),r=rad[2*k]+(rad[2*k+1]-rad[2*k])*s0+rb;
                    if(l>=r||l<1e-9)continue;
                    V n=d*(1/l); V q=c+n*r; V cd=(cp1[2*k]-cp0[2*k])*(1-s0)+(cp1[2*k+1]-cp0[2*k+1])*s0;
                    apply(sm,p,q,n,r-l,cd,mur); p=pos();
                }
            }
        }
        store(f);
    }
}
// triangles given as screen x,y and camera depth per vertex; keeps the nearest id per pixel
extern "C" void raster(const double*v,int nt,const int*ids,const double*shade,int W,int H,float*zb,int*idb,float*sh){
    for(int t=0;t<nt;t++){
        const double*a=v+9*t,*b=a+3,*c=a+6;
        if(a[2]<0.02||b[2]<0.02||c[2]<0.02)continue;
        double area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); if(std::fabs(area)<1e-9)continue;
        int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]}))),x1=std::min(W-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
        int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]}))),y1=std::min(H-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            double px=x,py=y;
            double w0=((b[0]-px)*(c[1]-py)-(b[1]-py)*(c[0]-px))/area,w1=((c[0]-px)*(a[1]-py)-(c[1]-py)*(a[0]-px))/area,w2=1-w0-w1;
            if(w0<-1e-9||w1<-1e-9||w2<-1e-9)continue;
            float z=(float)(1/(w0/a[2]+w1/b[2]+w2/c[2]));
            int i=y*W+x; if(z<zb[i]){zb[i]=z;idb[i]=ids[t];if(sh)sh[i]=(float)shade[t];}
        }
    }
}
