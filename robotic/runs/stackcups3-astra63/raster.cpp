// Minimal software rasterizer. Vertices have a world position, shading normal,
// BGR diffuse color, specular strength, surface type, and object id. Linear
// surface interpolation, reciprocal-z buffer. All ids are depth tested together.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
namespace {
struct V {
    float x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(float s)const{return {x*s,y*s,z*s};}
    float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V unit()const{return *this*(1.f/sqrtf(max(1.e-12f,dot(*this))));}
    float sq()const{return dot(*this);}
};
V read(const float* p){return {p[0],p[1],p[2]};}
struct Pix {float x,y,iz; V col;};
inline float sat(float x){return min(1.f,max(0.f,x));}
inline float pow4(float a){a*=a;return a*a;}
inline float pow16(float a){return pow4(pow4(a));}
inline uint8_t toByte(float v){return uint8_t(min(255.f,max(0.f,v+.5f)));}

// Broad studio lights and a rough Fresnel lobe. Very diffuse white plastic
// transmits light, so it has a different response from the metal arm.
V shade(V point,V n,V eye,const float* a,const float* items){
    V albedo=read(a+6);
    float gloss=a[9];int kind=int(a[10]);
    V view=(eye-point).unit();
    V key={.509f,.443f,.738f}, fill={-.463f,-.35f,.814f};
    float nc=sat(n.dot(view)), rim=pow4(1-nc), km=n.dot(key),fm=n.dot(fill);
    V halfv=(key+view).unit();
    float shine=pow16(sat(n.dot(halfv)));
    float secondary=pow16(sat(n.dot((fill+view).unit())));
    if(kind==1 || kind==2){
        int id=int(a[11]);
        float ambient=1;
        // Diffuse interreflections and the short, dark contact shadows between
        // a rim and the supporting surfaces. The broad light is above +x,+y.
        for(int k=0;k<3;k++){
            if(k+1==id)continue;
            V axis=read(items+6*k+3);
            V d=point-read(items+6*k);
            float level=d.dot(axis);
            V dir=axis*min(97.f,max(9.f,level))-d;
            float dis=dir.sq();
            float r=sqrtf(max(0.f,d.sq()-level*level));
            float edge=fabsf(r-42.f);
            ambient-=.21f*sat(1-dis/11500.f)*sat(.28f+n.dot(dir.unit()));
            ambient-=.25f*sat((15.f+level)/15.f)*sat(1-level/10.f)*sat(1-edge*.077f);
            ambient-=.09f*sat((124.f-level)/18.f)*sat((level-98.f)/12.f)*sat(1-r/46.f);
        }
        V dp=point-read(items+18),az=read(items+21);
        float dz=dp.dot(az),ds=(dp-az*dz).sq();
        ambient-=.28f*sat((252.f-dz)/146.f)*sat(1-ds/14200.f)*sat(.42f+n.z*.65f);
        // Darker lining of the shallow recess and shadows under each jaw.
        for(int side=-1;side<=1;side+=2){
            V q=dp-read(items+24)*-6.5f-read(items+27)*(-6.85f+side*items[30]);
            V v=az*min(137.f,max(61.f,dz))-q;
            ambient-=.16f*sat(1.f-v.sq()/1350.f)*sat(.74f+n.dot(v.unit()));
        }
        float f=.922f+.071f*km+.047f*fm+.025f*n.z+.075f*rim;
        if(kind==2)f=.984f+.033f*km+.05f*rim;
        float h=(9.f*shine+6.f*secondary+8.f*rim)*gloss;
        // A small amount of cool skylight, warmer reflected light from below.
        V balanced={f+.012f*n.z+.006f,f+.006f,f-.008f*n.z};
        V reflected={albedo.x*balanced.x,albedo.y*balanced.y,albedo.z*balanced.z};
        return (reflected+V{h,h,h})*max(.46f,ambient);
    }
    if(kind==3)return albedo;
    // Softbox strips reflected in satin black aluminium. Slightly brighter
    // grazing edges than faces, a restrained highlight on rounded parts.
    V reflect=n*(2*nc)-view;
    float band=expf(-8*powf(reflect.x-.20f,2)-33*powf(reflect.y+.07f,2))*sat(reflect.z*2);
    float stripe=expf(-58*powf(reflect.z-.08f,2))*sat(.4f-reflect.y);
    float f=.57f+.40f*sat(km)+.19f*sat(fm)+.07f*n.z;
    float spec=gloss*(.79f*shine+.43f*secondary+.42f*rim+.22f*pow4(sat(km))+.47f*band+.3f*stripe);
    if(albedo.y>80.f){
        f=.39f+.37f*sat(km)+.24f*sat(fm)+.11f*n.z;
        spec=gloss*(.54f*shine+.34f*secondary+.31f*rim+.85f*band+.65f*stripe);
    }
    return albedo*f+V{spec*1.05f,spec,spec*.93f};
}
}

extern "C" void raster(int width,int height,int supersample,int nvert,const float* vbuf,int nface,const int32_t* faces,
                       const float* camera,const float* items,float* depth,uint8_t* ids,uint8_t* image,int rgb){
    const int stride=12;
    vector<Pix> vertices(nvert);
    V eye=read(camera),r=read(camera+3),s=read(camera+6),t=read(camera+9);
    float f=camera[12],cx=camera[13],cy=camera[14],k1=camera[15];
    for(int i=0;i<nvert;i++){
        const float* a=vbuf+i*stride; V point=read(a),q=point-eye;
        auto &v=vertices[i];float z=t.dot(q);
        if(z<6){v.iz=0;continue;}
        v.iz=1.f/z;
        float x=r.dot(q)*v.iz,y=s.dot(q)*v.iz;
        float ff=f*(1+k1*(x*x+y*y));
        v.x=(ff*x+cx+.5f)*supersample-.5f;
        v.y=(ff*y+cy+.5f)*supersample-.5f;
        if(rgb)v.col=shade(point,read(a+3),eye,a,items);
    }
    for(int k=0;k<nface;k++){
        int i=faces[3*k],j=faces[3*k+1],l=faces[3*k+2];
        auto &a=vertices[i],&b=vertices[j],&c=vertices[l];
        if(a.iz*b.iz*c.iz<=0)continue;
        float lx=min({a.x,b.x,c.x}),hx=max({a.x,b.x,c.x});
        float ly=min({a.y,b.y,c.y}),hy=max({a.y,b.y,c.y});
        if(hx<0 || lx>=width || hy<0 || ly>=height)continue;
        int x0=int(ceilf(max(lx,0.f))), x1=int(min(hx,float(width-1)));
        int y0=int(ceilf(max(ly,0.f))), y1=int(min(hy,float(height-1)));
        float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
        float area=bx*cy-by*cx;if(fabsf(area)<1e-5)continue;
        float inv=1.f/area,dux=cy*inv,duy=-cx*inv,dvx=-by*inv,dvy=bx*inv;
        auto id=static_cast<uint8_t>(vbuf[i*stride+11]);
        for(int y=y0;y<=y1;y++){
            int index=y*width+x0;
            float u=(x0-a.x)*dux+(y-a.y)*duy, vv=(x0-a.x)*dvx+(y-a.y)*dvy;
            for(int x=x0;x<=x1;x++,index++,u+=dux,vv+=dvx){
                if(u<-.00002f || vv<-.00002f || u+vv>1.00002f)continue;
                float z=a.iz+u*(b.iz-a.iz)+vv*(c.iz-a.iz);
                if(z<=depth[index])continue;
                depth[index]=z;ids[index]=id;
                if(rgb){
                    V col=a.col+(b.col-a.col)*u+(c.col-a.col)*vv;
                    image[3*index]=toByte(col.x);image[3*index+1]=toByte(col.y);image[3*index+2]=toByte(col.z);
                }
            }
        }
    }
}
