// Triangle rasterizer with reciprocal depth interpolation and shadow mapping.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct P{
    float x,y,z;
    P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}
    P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}
    P operator*(float a)const{return {x*a,y*a,z*a};}
    P cross(P b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    float dot(P b)const{return x*b.x+y*b.y+z*b.z;}
    P unit()const{return *this*(1.f/sqrtf(dot(*this)+1e-18f));}
};
struct Triangle{P p[3];P color;float mat;};
struct Cam{P pos,x,y,z;float f,cx,cy,k;
    P uv(P a)const{
        a=a-pos;float d=1/z.dot(a),u=x.dot(a)*d,v=y.dot(a)*d,w=f*(1+k*(u*u+v*v));
        return {u*w+cx,v*w+cy,d};
    }
};
struct Buffer{
    int w,h;vector<float>depth;vector<int>idx;
    Buffer(int x,int y):w(x),h(y),depth(x*y),idx(x*y,-1){}
    void render(int count,Triangle*t,const Cam&cam){
        for(int j=0;j<count;j++){
            auto a=cam.uv(t[j].p[0]),b=cam.uv(t[j].p[1]),c=cam.uv(t[j].p[2]);
            if(min(a.z,min(b.z,c.z))<=0)continue;
            int x0=max(0,(int)ceilf(min(a.x,min(b.x,c.x)))),x1=min(w-1,(int)max(a.x,max(b.x,c.x)));
            int y0=max(0,(int)ceilf(min(a.y,min(b.y,c.y)))),y1=min(h-1,(int)max(a.y,max(b.y,c.y)));
            if(x1<x0||y1<y0)continue;
            b=b-a;c=c-a;float det=b.x*c.y-c.x*b.y;if(fabsf(det)<1e-7)continue;
            float s=1.f/det;
            for(int y=y0;y<=y1;y++){
                float yy=y-a.y;
                for(int x=x0;x<=x1;x++){
                    float xx=x-a.x;
                    float u=(xx*c.y-yy*c.x)*s,v=(yy*b.x-xx*b.y)*s;
                    if(u<-.000001f||v<-.000001f||u+v>1.000001f)continue;
                    int i=y*w+x;float r=a.z+u*b.z+v*c.z;
                    if(r>depth[i]){idx[i]=j;depth[i]=r;}
                }
            }
        }
    }
};
extern "C" void mask(int count,int moving,Triangle*t,Cam*cam,unsigned char*out){
    Buffer b(640,480);b.render(count,t,*cam);
    for(int i=0; i<640*480; i++) {
        int j=b.idx[i];
        out[i] = (j<0 || j>=moving) ? 0 : (t[j].mat==1 ? 1 : 2);
    }
}
inline float saturate(float x){return min(1.f,max(0.f,x));}
extern "C" void draw(int w,int h,int count,Triangle*t,Cam*c,unsigned char*out,unsigned char*wood){
    Cam cam=c[0],light=c[1];
    Buffer b(w,h),shadow(1280,1280);b.render(count,t,cam);shadow.render(count,t,light);
    vector<P> normals(count);
    for(int j=0;j<count;j++){
        P *q=t[j].p;
        P n=(q[1]-q[0]).cross(q[2]-q[0]).unit();
        if(n.dot(q[0]-cam.pos)>0)n=n*(-1);
        normals[j]=n;
    }
    for(int i=0;i<w*h;i++){
        int index=b.idx[i]; if(index<0)continue;
        int x=i%w,y=i/w;
        float u=(x-cam.cx)/cam.f,v=(y-cam.cy)/cam.f,k=1/(1+cam.k*(u*u+v*v));
        P ray=(cam.z+cam.x*(k*u)+cam.y*(k*v));
        float d=1/b.depth[i];P p=cam.pos+ray*d;
        P n=normals[index],eye=ray.unit()*(-1),l=(light.pos-p).unit(),r=(eye+l).unit();
        P st=light.uv(p+n*.0022f);
        float diffuse=saturate(l.dot(n));float sun=0;
        int sx=int(st.x+.5f),sy=int(st.y+.5f);
        if (sx>18 && sx<1262 && sy>18 && sy<1262) {
            int z=sy*1280+sx;
            // Wider penumbra for casters higher off the surface
            float dz=0;
            for (int j=-1;j<=1;j++) for(int a=-1;a<=1;a++)
                dz=max(dz,shadow.depth[z+(j*1280+a)*6]-st.z);
            if (dz>.041f) {
                int step=1+int(saturate(dz*4)*4);
                for(int j=-3;j<=3;j++)for(int a=-3;a<=3;a++)
                    sun+=shadow.depth[z+(j*1280+a)*step]<(st.z+.008f)?1/49.f:0;
            } else {
                for(int j=-1;j<=1;j++)for(int a=-1;a<=1;a++)
                    sun+=shadow.depth[z+j*1280+a]<(st.z+.001f)?1/9.f:0;
            }
        } else sun=1;
        float ao=0;
        // Local shading at depth discontinuities
        if(x>18&&x<w-18&&y>18&&y<h-18){
            for(int r0=4;r0<=16;r0*=2){
                for(int step:{1,-1,w,-w}){
                    float s=b.depth[i+step*r0];if(s<=0)continue;
                    float dz=d-1/s;
                    ao+=saturate((dz-r0*.0015f)*100)*saturate(1.05f-6*dz);
                }
            }
        }
        float ambient=(1-.051f*ao);
        int mat=int(t[index].mat);P color=t[index].color;
        float glitter=saturate(r.dot(n));float rim=1-saturate(n.dot(eye));
        float direct=diffuse*sun;
        float spotlight=saturate(1.04f-.95f*(p.x-.33f)*(p.x-.33f)-.78f*p.y*p.y);
        if(mat==1){ // expanded foam, cool fill and clipped highlights
            float f=(.75f+.112f*n.z+.055f*n.x-.025f*n.y)*ambient;
            color=P{255,232,184}*f+P{76,94,111}*direct+P{18,8,1};
        }else if(mat==2){
            int tx=int((p.x+.6f)*1000),ty=int((.4f-p.y)*1000);
            auto a=wood+3*(max(0,min(799,ty))*1200+max(0,min(1199,tx)));
            P grain={(float)a[0],(float)a[1],(float)a[2]};
            color=grain*((.61f+.49f*direct)*ambient)+P{12,11,1}*(1-sun);
            color=color+P{172,172,165}*(sun*powf(glitter,71));
            color=color*(.53f+.5f*spotlight);
        }else if(mat!=3){
            float g=mat==4?95:43;
            float refl=powf(glitter,g)*sun;
            float side=fabs(n.x*.28f+n.y*.62f+n.z*.73f);
            float edge=powf(side,14)*(.25f+.75f*n.z*n.z);
            color=color*((.58f+.165f*n.z+.68f*direct)*ambient)+P{1.23f,1,.75f}*((mat==4?175:98)*refl+30*rim*rim+41*edge);
            color.z*=.82f; color.y+=3;             color=color+P{9,6,4}*saturate(.96f-.82f*n.z);
        }
        out[3*i]=(unsigned char)min(color.x,255.f);out[3*i+1]=(unsigned char)min(color.y,255.f);out[3*i+2]=(unsigned char)min(color.z,255.f);
    }
}
