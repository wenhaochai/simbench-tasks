// CPU triangle renderer: pinhole camera, z buffer, soft directional shadows
// and short-range screen space occlusion. RGB values are in display space.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
using namespace std;
struct P {
    float x,y,z;
    P operator+(P q)const{return {x+q.x,y+q.y,z+q.z};}
    P operator-(P q)const{return {x-q.x,y-q.y,z-q.z};}
    P operator*(float a)const{return {x*a,y*a,z*a};}
    float dot(P q)const{return x*q.x+y*q.y+z*q.z;}
    P cross(P b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    P unit()const{return *this*(1.f/sqrtf(dot(*this)+1e-15f));}
};
struct Vertex {P p,n;};
struct Tri {int a,b,c,r,g,bl,id;};
struct View {
    P pos,I,J,K;float f,cx,cy;
    P dir(float u,float v)const{return I*((u-cx)/f)+J*((v-cy)/f)+K;}
    P project(P p,bool shadow=false)const{
        p=p-pos;float z=p.dot(K);float w=shadow?f:f/z;
        return {p.dot(I)*w+cx,p.dot(J)*w+cy,z};
    }
};
struct Sample {P normal;int triangle;};
const int M=1024;
void raster(const View&cam,int w,int h,int nv,const Vertex*V,int nt,const Tri*T,
            float*depth,Sample*G,uint8_t*ids,bool light,bool mask){
    fill(depth,depth+h*w,1000000.f);
    vector<P> pts(nv);
    for(int i=0;i<nv;i++)pts[i]=cam.project(V[i].p,light);
    for(int i=0;i<nt;i++){
        const Tri&t=T[i];if(light&&t.id>=5)continue;
        P a=pts[t.a],b=pts[t.b],c=pts[t.c];
        if(min({a.z,b.z,c.z})<=1)continue;
        int x0=max(0,(int)ceilf(min({a.x,b.x,c.x}))),x1=min(w-1,(int)max({a.x,b.x,c.x}));
        if(x1<x0) continue;
        int y0=max(0,(int)ceilf(min({a.y,b.y,c.y}))),y1=min(h-1,(int)max({a.y,b.y,c.y}));
        if(y1<y0)continue;
        float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        float det=bx*cy-by*cx;if(abs(det)<1e-7f)continue;
        float ux=cy/det,uy=-cx/det,vx=-by/det,vy=bx/det;
        if(!light){a.z=1/a.z;b.z=1/b.z;c.z=1/c.z;}
        for(int y=y0;y<=y1;y++){
            float u0=(y-a.y)*uy,v0=(y-a.y)*vy;
            int k=y*w+x0;
            for(int x=x0;x<=x1;x++,k++){
                float u=u0+(x-a.x)*ux,v=v0+(x-a.x)*vx,s=1-u-v;
                if(u<-.00001f||v<-.00001f||s<-.00001f)continue;
                float z=a.z*s+b.z*u+c.z*v;
                if(!light)z=1.f/z;
                if(z>=depth[k])continue;
                depth[k]=z;
                if(light)continue;
                ids[k]=t.id;
                if(mask)continue;
                G[k]={V[t.a].n*(s*a.z*z)+V[t.b].n*(u*b.z*z)+V[t.c].n*(v*c.z*z),i};
            }
        }
    }
}
// Percentage-closer filter with radius determined by blocker distance
struct Light {
    View eye;vector<float> depth;
    P L;P disk[24];
    Light(P dir,int nv,const Vertex*V,int nt,const Tri*T):depth(M*M){
        L=dir.unit();P I=L.cross({0,0,1}).unit();
        eye={P{400,0,135}+L*1250.f,I,I.cross(L),L*(-1),.83,M*.5,M*.5};
        raster(eye,M,M,nv,V,nt,T,depth.data(),nullptr,nullptr,true,false);
        for(int k=0;k<24;k++){
            float r=sqrtf((k+.5f)/24.f);
            disk[k]={r*cosf(k*2.4f),r*sinf(k*2.4f),0};
        }
    }
    float shade(P p,float ndl)const{
        P q=eye.project(p,true);int x=q.x+.5f,y=q.y+.5f;
        if(x<50||y<50||x>=M-50||y>=M-50)return 0;
        int pos=x+y*M;
        float sum=0;int count=0;float bias=2.1f+3.f*(1-ndl);
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            float gap=q.z-depth[pos+i*5+j*5*M];
            if(gap>bias+5){count++;sum+=gap;}
        }
        if(count==0&&q.z-depth[pos]<bias)return 0;
        float r=clamp(sum*.18f/max(1,count),2.f,45.f);
        float occ=0;
        for(auto d:disk){
            float gap=q.z-depth[int(q.x+d.x*r+.5f)+M*int(q.y+d.y*r+.5f)];
            occ+=gap>bias+r*.48f;
        }
        return occ/24;
    }
};
inline float saturate(float a){return min(1.f,max(0.f,a));}
extern "C" void render(int w,int h,const View&cam,int nv,const Vertex*V,int nt,const Tri*T,
                       float*D,uint8_t*ids,uint8_t*image,bool mask){
    vector<Sample> G(mask?0:h*w);
    raster(cam,w,h,nv,V,nt,T,D,G.data(),ids,false,mask);
    if(mask)return;
    Light key({.4f,.52f,1.f},nv,V,nt,T),fill({-.35f,-.65f,1.f},nv,V,nt,T);
    for(int y=0,k=0;y<h;y++)for(int x=0;x<w;x++,k++){
        // For fixed scenery already present in the photograph, retain
        // the source colour but use the reconstructed geometry for depth.
        if(!ids[k] || (ids[k]==6 && cam.pos.y<100.f))continue;
        P ray=cam.dir(x,y);P world=cam.pos+ray*D[k];P view=ray.unit()*(-1);
        P n=G[k].normal.unit();if(n.dot(view)<0)n=n*(-1);
        auto t=T[G[k].triangle];
        float ao=0;
        if(ids[k]<=5){
            for(int j=0;j<12;j++){
                auto delta=key.disk[(j*7)%24];float r=cam.f/D[k]*(j%2?34:13);
                int u=roundf(x+r*delta.x),v=roundf(y+r*delta.y);
                if(u>=w||u<0||v>=h||v<0)continue;
                float d=D[v*w+u];if(d>=D[k]+55.f||d<D[k]-55.f)continue;
                P b=cam.dir(u,v)*d-ray*D[k];
                ao+=max(0.f,n.dot(b)-.9f)*max(0.f,1.f-b.dot(b)*.00032f)/sqrtf(b.dot(b)+4.f);
            }
            ao*=.065f;
        }
        float nl=n.dot(key.L),nf=n.dot(fill.L);
        float sk=nl>0?key.shade(world,nl):0,sf=nf>0?fill.shade(world,nf):0;
        if(ids[k]==5){ // seamless table or source photograph
            float a=1-.014f*sk-.008f*sf-ao*.71f;
            for(int ch=0;ch<3;ch++)image[3*k+ch]=clamp(image[3*k+ch]*a+.5f,0.f,255.f);
            continue;
        }
        float f=.72f+.075f*n.z+.25f*max(0.f,nl)*(1-.91f*sk)+.18f*max(0.f,nf)*(1-.8f*sf);
        float highlight=0, rim=0;
        if(t.id==1){
            f=.883f+.08f*n.z+.13f*nl*(1-sk)+.07f*nf*(1-sf)-.092f*sk-.041f*sf;
        }else{
            P reflect=n*(2*n.dot(view))-view;
            float h1=saturate(reflect.dot(key.L)),h2=saturate(reflect.dot(fill.L));
            float shiny=t.id==4?1.f:t.id==3?.66f:.52f;
            highlight=shiny*((1-sk)*powf(h1,16)*71+(1-sf)*powf(h2,22)*98);
            if(t.id==4 || (t.id==6 && t.r>70 && t.bl>70))highlight+=8*sinf(7.f*reflect.y+3.f*reflect.x)+11*sinf(5.f*reflect.x-2.f);
            rim=powf(1.f-saturate(n.dot(view)),3)*35.f;
            f+=t.id==2?.095f:.04f;
        }
        f*=max(.35f,1-ao);
        float cool=n.y<0?-n.y:0;
        float warm=max(0.f,n.y);
        float s=(rim+highlight)*(1-ao);
        image[3*k+2]=clamp(t.r*f*(1+.05f*warm-.10f*cool)+s,0.f,255.f);
        image[3*k+1]=clamp(t.g*f*(1+.03f*warm-.05f*cool)+s,0.f,255.f);
        image[3*k]=clamp(t.bl*f*(1-.026f*warm+.09f*cool)+s*1.11f,0.f,255.f);
    }
}
