// Small perspective correct z buffer and material shader. RGB floats in [0,255].
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
using std::min; using std::max; using std::vector;
struct V{
    float x,y,z;
    V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(float f)const{return {x*f,y*f,z*f};}
    float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V unit()const{return *this*(1/sqrtf(max(dot(*this),1e-12f)));}
};
struct Vert {V p,n;float u,v;};
struct Tri {int a,b,c,mat;};
struct Camera {
    V p,x,y,z;float f,cx,cy;
    V screen(V q)const{V d=q-p;float w=d.dot(z);float k=f/max(w,1.f);return {cx+d.dot(x)*k,cy+d.dot(y)*k,w};}
    V ray(float i,float j)const{return x*((i-cx)/f)+y*((j-cy)/f)+z;}
};
struct Sample {int id;float a,b;};
struct Color {uint8_t b,g,r;};
float sat(float x){return std::clamp(x,0.f,1.f);}
float square(float x){return x*x;}
void raster(int W,int H, const Camera& cam,const Vert *v,int nv,const Tri *tri,int nt,float *z,Sample *out){
    vector<V> uv(nv);
    for(int k=0;k<nv;k++)uv[k]=cam.screen(v[k].p);
    for(int t=0;t<nt;t++){
        Tri f=tri[t];V a=uv[f.a],b=uv[f.b],c=uv[f.c];
        if(min({a.z,b.z,c.z})<3)continue;
        int x0=max(0,int(ceilf(min({a.x,b.x,c.x}))));int x1=min(W-1,int(floorf(max({a.x,b.x,c.x}))));
        int y0=max(0,int(ceilf(min({a.y,b.y,c.y}))));int y1=min(H-1,int(floorf(max({a.y,b.y,c.y}))));
        if(x1<x0||y1<y0)continue;
        float ax=a.x-c.x,bx=b.x-c.x,ay=a.y-c.y,by=b.y-c.y;
        float den=ax*by-bx*ay;
        if(fabsf(den)<1e-6f)continue;
        float ux=by/den,uy=-bx/den,vx=-ay/den,vy=ax/den;
        float ia=1/a.z,ib=1/b.z,ic=1/c.z;
        for(int y=y0;y<=y1;y++){
            for(int x=x0;x<=x1;x++){
                float u=(x-c.x)*ux+(y-c.y)*uy,v=(x-c.x)*vx+(y-c.y)*vy,w=1-u-v;
                if(min({u,v,w})<-.00002f)continue;
                int k=y*W+x;
                float depth=1/(u*ia+v*ib+w*ic);
                if(depth>=z[k])continue;
                z[k]=depth;
                if(out)out[k]={t+1,u*ia*depth,v*ib*depth};
            }
        }
    }
}
constexpr int S=1024;
struct Material{V color;float shine,power;};
struct Offset{float x,y;};
constexpr int samples=24;
extern "C" void render(int W,int H,Camera *cam,Vert *v,int nv,Tri *tri,int nt,Material *mats,uint8_t *ids,Color *rgb,Color *tex){
    vector<float> z(W*H,1e6f);
    vector<Sample> out(W*H);
    raster(W,H,*cam,v,nv,tri,nt,z.data(),out.data());
    if(!rgb){
        for(int k=0;k<W*H;k++)ids[k]=out[k].id?tri[out[k].id-1].mat:0;
        return;
    }
    Camera light={{48,1100,1625},{1,0,0},{0,-1,0},{0,0,-1},990,553,81};
    vector<float> depth(S*S,1e6f);
    raster(S,S,light,v,nv,tri,nt,depth.data(),nullptr);
    Offset disk[samples];
    for(int i=0;i<samples;i++){
        float r=sqrtf((i+.5f)/samples);disk[i]={r*cosf(i*2.4f),r*sinf(i*2.4f)};
    }
    for(int y=0,k=0;y<H;y++)for(int x=0;x<W;x++,k++){
        Sample s=out[k];V ray=cam->ray(x,y),n={0,0,1};float d=z[k];int id=0; V color;
        if(s.id){
            Tri t=tri[s.id-1];id=t.mat;
            Vert a=v[t.a],b=v[t.b],c=v[t.c];float w=1-s.a-s.b;
            n=(a.n*s.a+b.n*s.b+c.n*w).unit();if(n.dot(ray)>0)n=n*(-1);
            if(id==1){
                float u=std::clamp(a.u*s.a+b.u*s.b+c.u*w,0.f,638.99f),v0=std::clamp(a.v*s.a+b.v*s.b+c.v*w,0.f,478.99f);
                int tu=int(u),tv=int(v0);float fx=u-tu,fy=v0-tv;
                auto sample=[&](int i){Color c=tex[tv*640+tu+i];return V{float(c.r),float(c.g),float(c.b)};};
                color=(sample(0)*(1-fx)+sample(1)*fx)*(1-fy)+(sample(640)*(1-fx)+sample(641)*fx)*fy;
            }else color=mats[id].color;
        }else{
            d=-cam->p.z/ray.z;Color c=rgb[k];color={float(c.r),float(c.g),float(c.b)};
        }
        ids[k]=id;
        V p=cam->p+ray*d,view=ray.unit()*(-1),l=(light.p-p).unit();
        V sh=light.screen(p+n*2.f);
        float shadow=0,ao=0;
        if(sh.x>1&&sh.x<S-2&&sh.y>1&&sh.y<S-2){
            float theta=6.283185f*fmodf(52.982f*fmodf(.06711f*x+.00584f*y,1.f),1.f);
            float co=cosf(theta),si=sinf(theta);
            auto blocker=[&](int i,float r){
                int a=int(sh.x+.5f+(disk[i].x*co-disk[i].y*si)*r),b=int(sh.y+.5f+(disk[i].y*co+disk[i].x*si)*r);
                return (unsigned(a)<S && unsigned(b)<S)?max(0.f,sh.z-depth[b*S+a]-2):0.f;
            };
            float sum=0,count=0;
            for(int i=0;i<12;i++){
                float h=blocker(i,29);
                if(h>0){sum+=h;count++;}
            }
            float penumbra=1.25f+.073f*sum/max(count,1.f);
            for(int i=0;i<samples;i++)shadow+=blocker(i,penumbra)>0;
            shadow/=samples;
        }
        // local occlusion from neighbours in screen space
        float scale=cam->f/d;
        for(int i=0;i<16;i++){
            int dx=int(32*scale*disk[i].x),dy=int(32*scale*disk[i].y);
            if(unsigned(x+dx)>=unsigned(W)||unsigned(y+dy)>=unsigned(H))continue;
            float q=z[k+dy*W+dx];if(fabsf(q-d)>50)continue;
            V dp=ray*(q-d)+(cam->x*float(dx)+cam->y*float(dy))*(q/cam->f);
            ao+=max(0.f,n.dot(dp.unit())-.07f)*sat(1-dp.dot(dp)/2500.f);
        }
        ao=1-min(.5f,ao*.083f);
        if(id==0) color=V{color.x*(1-.55f*shadow),color.y*(1-.58f*shadow),color.z*(1-.61f*shadow)}*ao;
        else if(id==1){
            float shade=.56f+.46f*n.dot(l)*(1-.56f*shadow)-.27f*shadow;
            shade=max(.28f,shade)*ao;
            color=color*shade+V{20,15,12}*square(1-sat(n.dot(view)));
        }else if(mats[id].power>0){
            float facing=sat(n.dot(view)),illum=sat(n.dot(l)),gloss=mats[id].shine;
            float spec=powf(sat((view+l).unit().dot(n)),mats[id].power)*(1-shadow);
            float rim=powf(1-facing,3)*.38f;
            V fill=V{-.65f,.25f,.72f};
            float strip=sat((view+fill).unit().dot(n));
            spec+=.54f*powf(strip,24.f)+rim;
            // A softer strip reflected from the overhead luminaire
            V refl=n*(2*facing)-view;
            float band=sat(1-1.5f*fabsf(refl.y-.42f));
            spec+=.4f*powf(band,10.f)*sat(refl.z);
            color=(color*(.5f+.62f*illum*(1-.78f*shadow)+.12f*n.z)+V{.8,.9,1}*(spec*gloss))*ao;
            // Warm diffuse bounce on the undersides of the wrists
            float bounce=sat((370-p.z)/270)*sat((430-fabsf(p.x))/190)*sat((p.y-160)/205)*sat(.52f-n.z);
            color=color+V{22,9,2}*bounce;
        }
        auto b=[](float v){return uint8_t(std::clamp(v+.5f,0.f,255.f));};
        rgb[k]={b(color.z),b(color.y),b(color.x)};
    }
}
