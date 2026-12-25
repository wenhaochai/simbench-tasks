#include <algorithm>
#include <cmath>
#include <cstdint>

// Inputs per vertex: image x/y, camera depth, and material attributes. A shared
// depth buffer resolves both cloth layers and occlusion by the robot links.
extern "C" void draw(int w,int h,int nt,const int* tri,const float* xyz,const float* attr,const uint8_t* tex,int tw,int th,int mode,int object,float* depth,uint8_t* id,uint8_t* image) {
    for(int j=0;j<nt;j++) {
        int ia=tri[3*j],ib=tri[3*j+1],ic=tri[3*j+2];
        const float *a=xyz+3*ia,*b=xyz+3*ib,*c=xyz+3*ic;
        if(a[2]<.025f||b[2]<.025f||c[2]<.025f)continue;
        int xmin=std::max(0,(int)std::ceil(std::min({a[0],b[0],c[0]})-.5f)),xmax=std::min(w-1,(int)std::floor(std::max({a[0],b[0],c[0]})-.5f));
        int ymin=std::max(0,(int)std::ceil(std::min({a[1],b[1],c[1]})-.5f)),ymax=std::min(h-1,(int)std::floor(std::max({a[1],b[1],c[1]})-.5f));
        if(xmin>xmax||ymin>ymax)continue;
        float bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1],det=bx*cy-by*cx;
        if(std::abs(det)<1e-9f)continue;
        float gx=cy/det,gy=-cx/det,hx=-by/det,hy=bx/det;
        const float *A=attr+3*ia,*B=attr+3*ib,*C=attr+3*ic;
        float z0=1/a[2],z1=1/b[2],z2=1/c[2];
        for(int y=ymin;y<=ymax;y++) {
            float dy=y+.5f-a[1],dx=xmin+.5f-a[0],u=dx*gx+dy*gy,v=dx*hx+dy*hy;
            for(int x=xmin;x<=xmax;x++,u+=gx,v+=hx) {
                float t=1-u-v;
                if(std::min({t,u,v})<-.0001f)continue;
                int idx=y*w+x;
                float inv=t*z0+u*z1+v*z2;
                if(inv<=depth[idx])continue;
                depth[idx]=inv;
                id[idx]=object;
                if(!mode)continue;
                float s=t*z0/inv,p=u*z1/inv,q=v*z2/inv;
                float col[3];
                for(int k=0;k<3;k++)col[k]=s*A[k]+p*B[k]+q*C[k];
                if(mode==2) {
                    float tx=std::clamp(col[0],0.f,tw-1.001f),ty=std::clamp(col[1],0.f,th-1.001f);
                    int xx=(int)tx,yy=(int)ty;
                    float wx=tx-xx,wy=ty-yy,light=col[2];
                    const uint8_t* top=tex+(yy*tw+xx)*3,*bottom=top+tw*3;
                    for(int k=0;k<3;k++)col[k]=light*((1-wy)*((1-wx)*top[k]+wx*top[k+3])+wy*((1-wx)*bottom[k]+wx*bottom[k+3]));
                }
                for(int k=0;k<3;k++)image[3*idx+k]=(uint8_t)std::clamp(col[k]+.5f,0.f,255.f);
            }
        }
    }
}

// Percentage-closer filtering from an area light. The filter grows with the
// distance between the blocker and the receiving surface.
extern "C" void shade(int n,const float* rays,const float* floorDepth,const float* objectDepth,const uint8_t* ids,
const float* lightOrigin,const float* map,int w,int h,float focal,float* attenuation) {
    static const float kernel[][2]={{0,0},{-.286f,.183f},{.128f,-.44f},{.471f,.293f},{-.57f,-.156f},{.007f,.648f},
    {.451f,-.524f},{-.678f,.346f},{.806f,.130f},{-.371f,-.782f},{-.346f,.83f},{.855f,-.374f},{.433f,.829f},{-.966f,-.18f},{.13f,-.955f},{-.731f,-.61f}};
    for(int i=0;i<n;i++) {
        float d=objectDepth[i]>0?1/objectDepth[i]:floorDepth[i];
        if(d<=0||d>5)continue;
        float x=lightOrigin[0]+d*rays[3*i],y=lightOrigin[1]+d*rays[3*i+1],z=lightOrigin[2]+d*rays[3*i+2];
        if(z<.1f)continue;
        float u=x*focal/z+w*.5f,v=y*focal/z+h*.5f;
        if(u<5||u>w-6||v<5||v>h-6)continue;
        float nearest=map[(int)v*w+(int)u];
        for(int a=1;a<9;a++) {
            int sx=std::clamp((int)(u+kernel[a][0]*8),0,w-1),sy=std::clamp((int)(v+kernel[a][1]*8),0,h-1);
            nearest=std::max(nearest,map[sy*w+sx]);
        }
        float bias=ids[i]==2?.012f:(ids[i]==1?.006f:.0035f);
        if(nearest<=1/(z-bias))continue;
        float radius=std::clamp(.12f*focal*(nearest-1/z),1.4f,19.f),occ=0;
        for(int a=0;a<16;a++) {
            static const float cs[]={1,.924f,.707f,.383f,0,-.383f,-.707f,-.924f};
            static const float sn[]={0,.383f,.707f,.924f,1,.924f,.707f,.383f};
            unsigned phase=(unsigned(i)*2654435761u)>>29;
            float kx=cs[phase]*kernel[a][0]-sn[phase]*kernel[a][1],ky=sn[phase]*kernel[a][0]+cs[phase]*kernel[a][1];
            float sx=std::clamp(u+kx*radius-.5f,0.f,w-1.01f),sy=std::clamp(v+ky*radius-.5f,0.f,h-1.01f);
            int ix=int(sx),iy=int(sy);
            float fx=sx-ix,fy=sy-iy;
            const float *p=map+iy*w+ix;
            float test=1/(z-bias-.0012f*radius);
            float a0=(p[0]>test),a1=(p[1]>test),a2=(p[w]>test),a3=(p[w+1]>test);
            occ+=(1-fy)*((1-fx)*a0+fx*a1)+fy*((1-fx)*a2+fx*a3);
        }
        float power=(ids[i]==2?.21f:.50f)*occ/16;
        attenuation[i]=power;
    }
}
