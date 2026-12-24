// Small CPU triangle renderer. Perspective-correct interpolation, z buffer,
// a directional shadow map, sampled ambient occlusion, material/instance IDs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
namespace {
struct V {
    float x,y,z;
    V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
    V operator*(float s)const{return {x*s,y*s,z*s};}
    V operator*(V a)const{return {x*a.x,y*a.y,z*a.z};}
    float dot(V a)const{return x*a.x+y*a.y+z*a.z;}
    V unit()const{return *this*(1.f/sqrtf(dot(*this)+1e-19f));}
};
struct Vertex {V p,n;};
struct Tri {Vertex v[3]; float material;};
struct Camera {V r[3],t,eye;float f,cx,cy,k1,k2;};
struct Pixel {V p,n;};
float sat(float x){return clamp(x,0.f,1.f);}
inline V proj(const Camera& c,V p,float ss){
    float z=c.r[2].dot(p)+c.t.z;
    float x=(c.r[0].dot(p)+c.t.x)/z, y=(c.r[1].dot(p)+c.t.y)/z, d=x*x+y*y;
    float f=c.f*(1+d*(c.k1+d*c.k2));
    return {(x*f+c.cx+.5f)*ss-.5f, (y*f+c.cy+.5f)*ss-.5f, 1.f/z};
}
const int sw=1440,sh=1130;
constexpr float sx=.39f,sy=.165f;
inline V light(V p){return {p.x+sw*.5f-sx*p.z, p.y+sh*.5f-sy*p.z, p.z};}
// Rasterize once from the eye, once from the light. In both frames a
// greater depth key corresponds to a point closer to the source.
template<bool shadow,bool full>
void draw(const Tri* triangles,int count, int w,int h, const Camera& c,float ss,
          float* depth,unsigned char* label, Pixel* surface){
    for(int k=0;k<count;k++){
        const Tri& t=triangles[k];
        V a,b,d;
        if(shadow){
            a=light(t.v[0].p);b=light(t.v[1].p);d=light(t.v[2].p);
        }else{
            a=proj(c,t.v[0].p,ss);b=proj(c,t.v[1].p,ss);d=proj(c,t.v[2].p,ss);
            if(a.z<=0||b.z<=0||d.z<=0)continue;
        }
        int xl=max(0,(int)ceilf(min(a.x,min(b.x,d.x)))), xr=min(w-1,(int)max(a.x,max(b.x,d.x)));
        int yt=max(0,(int)ceilf(min(a.y,min(b.y,d.y)))), yb=min(h-1,(int)max(a.y,max(b.y,d.y)));
        if(xr<xl||yb<yt)continue;
        V ab=b-a,ac=d-a;
        float den=ab.x*ac.y-ab.y*ac.x;
        if(fabsf(den)<.0001f)continue;
        float ux=ac.y/den,uy=-ac.x/den,vx=-ab.y/den,vy=ab.x/den;
        for(int y=yt;y<=yb;y++){
            int base=y*w;
            float dy=y-a.y;
            for(int x=xl;x<=xr;x++){
                float dx=x-a.x, u=ux*dx+uy*dy,v=vx*dx+vy*dy;
                if(u<-.00003f||v<-.00003f||u+v>1.00003f)continue;
                int idx=base+x;
                float key=a.z+u*ab.z+v*ac.z;
                if(key<=depth[idx])continue;
                depth[idx]=key;
                if(!shadow){
                    label[idx]=(unsigned char)t.material;
                    if(full){
                        float f=1.f/key;
                        u*=b.z*f;v*=d.z*f;float q=1.f-u-v;
                        const Vertex *vert=t.v;
                        surface[idx]={vert[0].p*q+vert[1].p*u+vert[2].p*v,
                                      vert[0].n*q+vert[1].n*u+vert[2].n*v};
                    }
                }
            }
        }
    }
}
const float disk[20][2]={
 {0,0},{.25f,-.51f},{-.3f,.1f},{-.34f,-.27f},{.84f,.32f},{-.91f,.24f},{.32f,.14f},{-.12f,-.88f},
 {.37f,.64f},{-.59f,.72f},{.52f,-.78f},{.21f,.33f},{-.31f,.51f},{-.81f,-.53f},{.74f,-.25f},{.04f,.96f},
 {-.06f,.4f},{.1f,-.23f},{.53f,-.11f},{-.62f,.03f}};
float shadow_term(V pos,V n,const float* z){
    V s=light(pos+n*2.8f);
    if(s.x<11||s.x>=sw-11||s.y<11||s.y>=sh-11)return 1.f;
    float h=s.z;
    int a=(int)roundf(s.y)*sw+(int)roundf(s.x);
    float dh=max(0.f,z[a]-h);
    float rad=min(9.6f,2.65f+.035f*dh);
    float total=0;
    // Compare against the tangent plane where possible to avoid shadow acne.
    float inv=1.f/max(.26f,(n.z+sx*n.x+sy*n.y));
    for(const auto& p:disk){
        float dx=rad*p[0],dy=rad*p[1];
        int idx=int(s.y+dy+.5f)*sw+int(s.x+dx+.5f);
        float slope=inv*(dx*n.x+dy*n.y);
        total+=sat((z[idx]-h+slope-.9f)*.5f);
    }
    return 1.f-total/20.f;
}
float ambient(int x,int y,V p,V n,const Pixel* surf,const unsigned char* mat,int w,int h,int ss){
    // Local horizon in twelve directions. Only nearby, occluding surfaces
    // contribute: the distant arms don't leave screen-space halos.
    float v=0.f;
    for(int j=0;j<12;j++){
        float r=ss*(j<4?6.f:(j<9?10.f:20.f));
        int xx=x+int(disk[j+1][0]*r),yy=y+int(disk[j+1][1]*r);
        if(xx<0||xx>=w||yy<0||yy>=h)continue;
        int i=yy*w+xx;
        if(!mat[i])continue;
        V d=surf[i].p-p;
        float d2=d.dot(d);
        if(d2>.2f && d2<6400.f)
            v+=sat((n.dot(d)-.7f)/sqrtf(d2))*(1.f-d2/6400.f);
    }
    return max(.53f,1-v*.104f);
}
inline unsigned char to_byte(float x){return (unsigned char)clamp(x,0.f,255.f);}
inline float power8(float x){x*=x;x*=x;return x*x;}
inline float noise(int x,int y){
    uint32_t n=uint32_t(x)*16777619u+uint32_t(y)*2246822519u;
    n^=n>>15;n*=2246822519u;n^=n>>16;return (n&255)/255.f-.5f;
}
struct Material {V base; float gloss;};
// Colors in RGB. A cool ambient fill and warm key model the work lights.
V shade(int id,V pos,V n, V eye,float occ,float lit,const Material* mats,const unsigned char* wood,bool novel){
    const V sun=V{sx,sy,1}.unit();
    V e=(eye-pos).unit(); n=n.unit();if(n.dot(e)<-.04f)n=n*(-1.f);
    float ndl=max(n.dot(sun),0.f),direct=ndl*lit;
    if(id==1){  // expanded polystyrene
        float up=sat(n.z), sky=.52f+.35f*up+.13f*max(0.f,-n.x);
        float bevel=.5f+.5f*sat(n.dot(e));
        float speckle=noise(int(pos.x*1.7f+pos.z*.65f),int(pos.y*1.65f+pos.z))*6.5f;
        V diff=V{87,127,158}*(.62f+.38f*sky)+V{39,55,65}*sky;
        // The broad fill light favours the faces pointing up. The foam has
        // a much larger diffuse return than the polished tabletop.
        float topLight=1.f-.16f*sat((90.f-pos.z)/110.f);
        V rgb=(diff+V{147,126,104}*(direct*topLight)+V{8,10,12}*bevel)*occ;
        if(novel)rgb=rgb*.932f+V{7,7,8};
        return rgb+V{speckle,speckle,speckle};
    }
    if(id==2){ // wooden worktop; procedural glued-block texture
        int x=clamp((int)(pos.x+660),0,1319),y=clamp((int)(425-pos.y),0,849);
        const unsigned char* tx=wood+3*(y*1320+x);
        V col={float(tx[2]),float(tx[1]),float(tx[0])};
        float ax=(pos.x-285.f)*.0041f,ay=(pos.y+108.f)*.0048f;
        float glare=1.f/(1.f+3.7f*(ax*ax+ay*ay));
        float b=sat(.54f+.00053f*pos.x-.00049f*pos.y);
        if (novel)glare*=.34f;
        V illum=V{.39f,.45f,.48f}+V{.63f,.58f,.55f}*((.61f+.55f*b)*direct);
        return (col*illum+V{107,128,164}*(glare*lit))*occ;
    }
    Material m=mats[id];
    if(m.gloss<0)return m.base;
    float hi=max(0.f,n.dot((e+sun).unit())),hi2=max(0.f,n.dot((e+V{-.55f,-.1f,.82f}).unit()));
    float spec=power8(hi);spec=spec*spec*spec;
    float spec2=power8(hi2);spec2*=spec2;
    float rim=1-sat(n.dot(e));rim*=rim;rim*=rim;
    float reflect=power8(sat(2*n.dot(e)*n.z-e.z));
    V fill=V{.24f,.32f,.37f}+V{.34f,.44f,.52f}*(.45f+.55f*n.z)+V{.73f,.78f,.84f}*direct;
    float k=novel?1.36f:.83f;
    V rgb=(m.base*fill+V{76,119,141}*((.87f*spec*lit+.46f*spec2+.32f*rim+.075f*reflect)*m.gloss))*occ*k;
    if(novel)rgb=rgb+V{6,10,13}*(.65f+rim);
    else rgb=rgb*V{.74f,1.02f,.98f};
    return rgb;
}
}
extern "C" void raster(const Tri* tris,int count,const Camera* camera,int ss,int full,int novel,
                       unsigned char* labels,unsigned char* image,const unsigned char* wood,const Material* mat){
    int w=640*ss,h=480*ss; vector<float> depth(w*h,0.f);
    if(!full){
        draw<false,false>(tris,count,w,h,*camera,ss,depth.data(),labels,nullptr);
        return;
    }
    vector<Pixel> buf(w*h);vector<float> z(sw*sh,-2.e4f);
    draw<true,false>(tris,count,sw,sh,*camera,ss,z.data(),nullptr,nullptr);
    draw<false,true>(tris,count,w,h,*camera,ss,depth.data(),labels,buf.data());
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int i=y*w+x; int id=labels[i];if(!id)continue;
        V p=buf[i].p,n=buf[i].n.unit();
        float ao=ambient(x,y,p,n,buf.data(),labels,w,h,ss);
        float lit=shadow_term(p,n,z.data());
        V col=shade(id,p,n,camera->eye,ao,lit,mat,wood,novel);
        image[3*i]=to_byte(col.z);image[3*i+1]=to_byte(col.y);image[3*i+2]=to_byte(col.x);
    }
}
