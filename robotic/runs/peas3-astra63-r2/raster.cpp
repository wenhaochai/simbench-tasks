// One-thread software renderer. Same z-buffer for the semantic camera and RGB.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>
using namespace std;
struct V {
    float x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(float s)const{return {x*s,y*s,z*s};}
    V operator*(V b)const{return {x*b.x,y*b.y,z*b.z};}
    float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    float sq()const{return dot(*this);}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    V unit()const{return *this*(1.f/sqrtf(max(1.e-18f,sq())));}
};
struct Camera { V eye,X,Y,Z; float f,cx,cy,k; };
// labels: 1 pea, 2..4 tool, 5 bin interior, 6 bin exterior, 7 red tray,
// 8 bench, 9 background fixtures, 10..13 robot, 14 white plastic edge
struct Tri { V a,b,c,color; float tag; };
struct Buf {V base;float ambient;};
constexpr int W=1380,H=1460;
constexpr float lx=-.242f,ly=.164f;
const V L=V{lx,ly,1}.unit();
constexpr float res=1.20f;
inline V lightPoint(V a){ return {(a.x-lx*a.z)*res+358,(a.y-ly*a.z)*res+570,a.z}; }
inline float sat(float a){return min(1.f,max(0.f,a));}
inline uint8_t toByte(float a){return uint8_t(max(0.f,min(255.f,a+.5f)));}
inline float pow16(float a){a=a*a; a=a*a; a=a*a; return a*a;}
inline float noise(int a,int b,int c){
    uint32_t n=(uint32_t)a*24769219u+(uint32_t)b*66731533u+(uint32_t)c*1274126177u;
    n=(n^(n>>13))*1540483477u;return (n>>16)*(1.f/65536.f)-.5f;
}
struct Shadow {
    vector<float> fixed,moving;
    Shadow():fixed(W*H,-1.e4f),moving(W*H,-1.e4f){}
    void triangle(Tri t,bool dynamic){
        V a=lightPoint(t.a),b=lightPoint(t.b),c=lightPoint(t.c);
        int left=max(0,int(min(a.x,min(b.x,c.x)))),right=min(W-1,int(max(a.x,max(b.x,c.x))));
        int top=max(0,int(min(a.y,min(b.y,c.y)))),bot=min(H-1,int(max(a.y,max(b.y,c.y))));
        if(left>right||top>bot)return;
        V e=b-a,g=c-a;float d=e.x*g.y-e.y*g.x;
        if(fabsf(d)<1.e-7f)return;
        float* buf=(dynamic?moving:fixed).data();
        float inv=1.f/d;
        for(int y=top;y<=bot;y++)for(int x=left;x<=right;x++){
            float u=((x-a.x)*g.y-(y-a.y)*g.x)*inv;
            float v=((y-a.y)*e.x-(x-a.x)*e.y)*inv;
            if(u>=0 && v>=0 && u+v<=1){
                float &z=buf[y*W+x];z=max(z,a.z+u*e.z+v*g.z);
            }
        }
    }
    void pea(V q,float r){
        q=lightPoint(q);
        float rr=r*res*1.04f;
        int left=max(0,int(q.x-rr)),right=min(W-1,int(q.x+rr));
        int top=max(0,int(q.y-rr)),bot=min(H-1,int(q.y+rr));
        for(int y=top;y<=bot;y++)for(int x=left;x<=right;x++){
            float a=(x-q.x)/rr,b=(y-q.y)/rr,w=1.f-a*a-b*b;
            if(w<=0)continue;
            float &z=moving[y*W+x];z=max(z,q.z+r*(.84f*sqrtf(w)-a*lx-b*ly));
        }
    }
    float sample(V p, bool movingOnly,bool pea)const{
        V l=lightPoint(p);int x=int(l.x+.5f),y=int(l.y+.5f);
        if(x<7||x>=W-7||y<7||y>=H-7)return 1;
        int i=y*W+x;
        float z=movingOnly?moving[i]:max(moving[i],fixed[i]);
        if(z<-9000 && !pea)return 1;
        // The static shadows are already baked into the recorded background.
        // Occluders inside those same shadows should not darken it again.
        if(movingOnly&&z<=p.z+.25f)return 1;
        int r=(z-p.z>65?3:(z-p.z>14?2:1));
        float bias=pea?1.4f:2.f;
        float t=0.f;
        for(int v=-1;v<=1;v++)for(int u=-1;u<=1;u++){
            int j=i+r*(v*W+u);
            float d=(movingOnly?moving[j]:max(moving[j],fixed[j]))-p.z;
            if(movingOnly&&fixed[j]>p.z+4.f)continue;
            t+=sat((d-bias)*.62f);
        }
        return 1.f-t*(1.f/9.f);
    }
};
struct Raster {
    int w,h,S;Camera camera;
    bool rgb,photo;
    uint8_t* id;
    uint8_t* img;
    vector<float> z;
    vector<Buf> buf;
    Raster(Camera cam,int s,bool real,uint8_t* labels,uint8_t *pic):w(640*s),h(480*s),S(s),camera(cam),rgb(pic!=nullptr),photo(real),id(labels),img(pic),z(w*h,1.e7f),buf(rgb?w*h:0){memset(id,0,w*h);}
    V cam(V p)const{
        V d=p-camera.eye;
        float depth=camera.Z.dot(d);float a=camera.X.dot(d)/depth,b=camera.Y.dot(d)/depth;
        float f=camera.f*(1.f+camera.k*(a*a+b*b));
        return {(a*f+camera.cx+.5f)*S-.5f,(b*f+camera.cy+.5f)*S-.5f,depth};
    }
    V point(int x,int y,float depth)const{
        float u=((x+.5f)/S-.5f-camera.cx)/camera.f,v=((y+.5f)/S-.5f-camera.cy)/camera.f;
        float r=1.f/(1.f+camera.k*(u*u+v*v));
        return camera.eye+(camera.Z+(camera.X*u+camera.Y*v)*r)*depth;
    }
    Buf material(Tri t,int tag)const{
        V n=(t.b-t.a).cross(t.c-t.a).unit();V p=(t.a+t.b+t.c)*(1.f/3);
        V view=(camera.eye-p).unit();if(n.dot(view)<0)n=n*(-1.f);
        float nl=n.dot(L),sky=n.z;
        float diff=.59f+.08f*sky+.39f*max(0.f,nl);
        float spec=pow16(max(0.f,n.dot((view+L).unit())));
        float f=.46f;
        V color=t.color;
        if(tag==2||tag==3){
            diff=.20f+.20f*sky+.72f*max(0.f,nl);
            color=color*diff+V{1,.94f,.91f}*(12*spec+1);
            if(tag==3)color=color+V{4,8,9};
            f=.49f;
        }else if(tag==4||tag==10||tag==11||tag==12||tag==13){
            color=color*diff+V{1,.97f,.92f}*((tag==11?95.f:(tag==10?20.f:30.f))*spec);
            f=photo?.57f:.71f;
            if(tag==10&&!photo)color=color+V{1,.96f,.86f}*(6+13*(1-sat(n.dot(view))));
        }else if(tag==5||tag==14){
            color=color*(.71f+.21f*nl+.06f*sky)+V{1,1,1}*(8*spec); f=.68f;
        }else if(tag==6){
            color=color*(.8f+.21f*nl+.06f*sky); f=.82f;
        }else if(tag==7){
            color=color*V{diff*diff,diff*diff,diff} +V{1,1,1}*(14*spec);f=.68f;
        }else color=color*diff+V{1,1,1}*(8*spec);
        return {color,f};
    }
    void triangle(Tri t){
        int tag=int(t.tag);
        V a=cam(t.a),b=cam(t.b),c=cam(t.c);
        if(min(a.z,min(b.z,c.z))<10)return;
        int left=max(0,int(min(a.x,min(b.x,c.x)))),right=min(w-1,int(max(a.x,max(b.x,c.x))));
        int top=max(0,int(min(a.y,min(b.y,c.y)))),bot=min(h-1,int(max(a.y,max(b.y,c.y))));
        if(left>right||top>bot)return;
        a.z=1.f/a.z;b.z=1.f/b.z;c.z=1.f/c.z;
        V e=b-a,g=c-a;float d=e.x*g.y-e.y*g.x;
        if(fabsf(d)<1.e-7f)return;
        float inv=1.f/d;
        Buf mat={};if(rgb)mat=material(t,tag);
        for(int y=top;y<=bot;y++)for(int x=left;x<=right;x++){
            float u=((x-a.x)*g.y-(y-a.y)*g.x)*inv;
            float v=((y-a.y)*e.x-(x-a.x)*e.y)*inv;
            if(u>=-1.e-5f && v>=-1.e-5f && u+v<=1.00001f){
                int index=y*w+x;float dep=1.f/(a.z+u*e.z+v*g.z);
                if(dep<z[index]){z[index]=dep;id[index]=tag;if(rgb)buf[index]=mat;}
            }
        }
    }
    void grain(int i,V p,float r,V col){
        V q=cam(p);if(q.z<15||p.z<-96)return;
        float f=camera.f*S/q.z;
        // Approximate the slightly flattened split peas with elliptical impostors.
        float vx=camera.X.dot(p-camera.eye)/q.z,vy=camera.Y.dot(p-camera.eye)/q.z;
        float a=1.012f+.22f*noise(i,82,10), b=.953f+.34f*noise(i,13,92);
        float rx=r*f*sqrtf(1.f+vx*vx)*a,ry=r*f*sqrtf(1.f+vy*vy)*b;
        int left=max(0,int(q.x-rx)),right=min(w-1,int(q.x+rx));
        int top=max(0,int(q.y-ry*1.18f)),bot=min(h-1,int(q.y+ry*1.18f));
        if(left>right||top>bot)return;
        float ax=1.f/rx,ay=1.f/ry;
        V eye=(camera.eye-p).unit(); V hor=(camera.Y.cross(eye))*(-1.f);hor=hor.unit();V ver=hor.cross(eye);
        V k={hor.dot(L),ver.dot(L),eye.dot(L)};
        float slope=.79f*noise(i,97,68);
        float tilt=.96f*noise(i,54,16);
        float split=noise(i,143,9)>.0f;
        for(int y=top;y<=bot;y++)for(int x=left;x<=right;x++){
            int j=y*w+x;if(q.z-r>z[j])continue;
            float u=(x-q.x)*ax,v=(y-q.y)*ay+slope*u,t=1-u*u-v*v;
            if(t<=0)continue;
            float thick=sqrtf(t);float dep=q.z-r*(thick*.9f+(u*vx+v*vy)*.75f);
            if(dep>=z[j])continue;
            z[j]=dep;id[j]=1;
            if(rgb){
                float n=u*k.x+v*k.y+thick*k.z;
                // Many of the peas have a pale flat facet and a more curved rim.
                float facet=sat((thick+tilt*u-slope*v-.44f)*7.f)*split;
                float light=.69f+.105f*thick+.19f*max(-.2f,n);
                light=light*(1.f-facet)+facet*(.95f+.1f*tilt);
                float edge=.84f+.16f*sat(2.5f*thick);
                float s=pow16(max(0.f,.51f*(n+thick)));
                buf[j]={col*(light*edge)+V{1.f,1.f,.90f}*(6*s),.64f};
            }
        }
    }
    // Attenuation at contact creases using a small screen-space ambient kernel.
    float ao(int x,int y,int j,float d)const{
        if(x<3*S||y<3*S||x>=w-3*S||y>=h-3*S)return .95f;
        float sum=0;
        int steps[4]={w,1,w+1,w-1};
        for(int dir:steps){
            int st=dir*(dir==1||dir==w?3:2)*S;
            for(int i : {j+st,j-st}){
                float g=d-z[i];
                sum+=sat(g*.31f)*sat((34.f-g)*.06f);
            }
        }
        return 1-.053f*sum;
    }
    void finish(const Shadow& shadow,const uint8_t *plate){
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int j=y*w+x,t=id[j]; V c;
            int k=3*((y/S)*640+x/S);
            bool back=photo&&(t==0||t==6||t==7||t==8||t==9);
            if(!t){
                if(photo)c={float(plate[k]),float(plate[k+1]),float(plate[k+2])};
                else c=V{77,70,65}*(1.f-.60f*y/h);
            }else{
                V p=point(x,y,z[j]);
                float shade=shadow.sample(p,back,t==1);
                if(back){
                    c={float(plate[k]),float(plate[k+1]),float(plate[k+2])};
                    float s=t==9?.31f:(t==7?.58f:(t==6?.42f:.55f));
                    if(t==8&&shade<1)c=c*V{1.f-.68f*(1-shade),1.f-.61f*(1-shade),1.f-s*(1-shade)};
                    else c=c*(1-s*(1-shade));
                    if(t==7)c=c*ao(x,y,j,z[j]);
                }else{
                    c=buf[j].base;float amb=buf[j].ambient;
                    if(t==8){
                        float u=p.x,v=p.y;
                        float a=.033f*sinf(.15f*v+.6f*sinf(.013f*u)+.5f*sinf(.02f*v))+.014f*sinf(.66f*v+.7f*sinf(.021f*u)+.04f*u);
                        c=c*(.965f+a+.035f*noise(int(p.x*1.2f),int(p.y*1.2f),80)+.058f*noise(int(u/37),int(v*1.3f),10));
                    }
                    if(t==5)c=c*(.93f+.085f*sat((p.z+40.f)/95.f));
                    if(t==2||t==3)c=c*(1.f+.085f*noise(int(p.x*.3f),int(p.y*.3f),int(p.z*.3f)));
                    c=c*(amb+shade*(1-amb));
                    if(t==1){
                        c=c*V{.77f+.23f*shade,.9f+.1f*shade,1};
                        c=c*(.51f+.49f*ao(x,y,j,z[j]));
                    }else if(t<10||t==14)c=c*ao(x,y,j,z[j]);
                }
            }
            img[3*j]=toByte(c.x);img[3*j+1]=toByte(c.y);img[3*j+2]=toByte(c.z);
        }
    }
};
extern "C" void raster(Camera *camera,int scale,int useplate, const uint8_t* plate, int nt,
                       const Tri *tri, int n,const V *peas, const float *radius,const V *color,
                       uint8_t *labels, uint8_t *out){
    Raster r(*camera,scale,useplate!=0,labels,out);
    for(int i=0;i<nt;i++)r.triangle(tri[i]);
    for(int i=0;i<n;i++)r.grain(i,peas[i],radius[i],color[i]);
    if(out){
        Shadow shadow;
        for(int i=0;i<nt;i++){
            int t=tri[i].tag;
            if(t!=8)shadow.triangle(tri[i],(t>=2&&t<=4)||(t>=10&&t<=13));
        }
        for(int i=0;i<n;i++)if(peas[i].z>-90)shadow.pea(peas[i],radius[i]);
        r.finish(shadow,plate);
    }
}
