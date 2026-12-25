#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
static int clip(int x, int m) {
    return std::min(std::max(x, 0), m);
}
// Screen-space triangles with perspective-correct world-to-texture projection.
extern "C" void triangles(int W, int H, float*z, uint8_t*img, uint8_t*ids, int N, const float*pts, const float*src, const uint8_t*color, const int*tex, const uint8_t*texture, const uint8_t*wood) {
    for (int it=0;it<N;it++) {
        const float* a=pts+9*it, *b=a+3, *c=b+3, *s=src+9*it;
        const uint8_t*rgb=color+it*3;
        int mode=tex[it];
        if (std::min({a[2], b[2], c[2]})<=.004f)continue;
        int x0=clip(floorf(std::min({a[0], b[0], c[0]})), W-1), x1=clip(ceilf(std::max({a[0], b[0], c[0]})), W-1);
        int y0=clip(floorf(std::min({a[1], b[1], c[1]})), H-1), y1=clip(ceilf(std::max({a[1], b[1], c[1]})), H-1);
        float det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        if (fabsf(det)<1e-8f)continue;
        float ux=(c[1]-a[1])/det, uy=(a[0]-c[0])/det, vx=(a[1]-b[1])/det, vy=(b[0]-a[0])/det;
        const float iz0=1/a[2], iz1=1/b[2], iz2=1/c[2];
        for (int y=y0;y<=y1;y++)for (int x=x0;x<=x1;x++) {
            float u=(x-a[0])*ux+(y-a[1])*uy, v=(x-a[0])*vx+(y-a[1])*vy, w=1-u-v;
            if (std::min({u, v, w})<-.0002f)continue;
            float i0=w*iz0, i1=u*iz1, i2=v*iz2, zz=1/(i0+i1+i2);
            int k=y*W+x;
            if (zz>=z[k])continue;
            z[k]=zz;
            ids[k]=mode>=3?2:0;
            auto target=img+3*k;
            if (mode==-1) {
                memcpy(target, texture+3*k, 3);
                continue;
            }
            if (mode==1||mode==2) {
                float sz=s[2]*i0+s[5]*i1+s[8]*i2;
                float px=(s[0]*i0+s[3]*i1+s[6]*i2)/sz, py=(s[1]*i0+s[4]*i1+s[7]*i2)/sz;
                const uint8_t*im=mode==1?texture:wood;
                if (px>=0&&py>=0&&px<639&&py<479) {
                    int xx=int(px), yy=int(py);
                    float dx=px-xx, dy=py-yy;
                    const auto p=im+3*(yy*640+xx);
                    for (int j=0;j<3;j++)target[j]=uint8_t((1-dy)*(p[j]+dx*(p[j+3]-p[j]))+dy*(p[1920+j]+dx*(p[1923+j]-p[1920+j])));
                    continue;
                }
                if (mode==2) {
                    int xx=290+(int(fabsf(px))%134), yy=300+(int(fabsf(py))%85);
                    memcpy(target, wood+3*(yy*640+xx), 3);
                    continue;
                }
            }
            if (mode==3) {
                // Small-scale reflectance variation on the molded metal faces.
                unsigned int h=(int(u*170)*701u+int(v*170)*3571u+it*5233u)*2654435761u;
                float shade=.85f+.19f*(1-v)+.055f*u+float((h>>24)&255)*.00023f;
                for (int j=0;j<3;j++)target[j]=std::min(255, int(rgb[j]*shade));
                continue;
            }
            memcpy(target, rgb, 3);
        }
    }
}
extern "C" void spheres(int W, int H, float*z, uint8_t*img, uint8_t*ids, int N, const float*pos, const float*radius, const uint8_t*colors, const uint8_t*atlas, const float*light, float f, int detailed) {
    for (int i=0;i<N;i++) {
        auto p=pos+i*3;
        float zz=p[2];
        if (zz<.015f)continue;
        float rr=radius[i], r=std::max(.6f, rr*f/zz), ir=1/r;
        float cx=p[0], cy=p[1];
        int x0=clip(ceilf(cx-r), W-1), x1=clip(floorf(cx+r), W-1), y0=clip(ceilf(cy-r), H-1), y1=clip(floorf(cy+r), H-1);
        for (int y=y0;y<=y1;y++)for (int x=x0;x<=x1;x++) {
            float nx=(x-cx)*ir, ny=(y-cy)*ir, n2=1-nx*nx-ny*ny;
            if (n2<0)continue;
            int k=y*W+x;
            if (z[k]<zz-rr)continue;
            float nz=sqrtf(n2);
            float depth=zz-nz*rr;
            if (depth>=z[k])continue;
            z[k]=depth;
            ids[k]=1;
            if (detailed) {
                float diffuse=nx*light[0]+ny*light[1]-nz*light[2];
                float shade=.70f+.28f*std::max(-.15f, diffuse)+.08f*nz;
                // Flattened facets catch the light on the cut faces of split peas.
                shade+=((i%5==0&&nx*.45f+ny*.33f+nz>.82f)?.076f:0.f);
                auto target=img+3*k;
                float tx=4+nx*3.8f, ty=4+ny*3.8f;
                int ix=int(tx), iy=int(ty);
                float dx=tx-ix, dy=ty-iy;
                const uint8_t* tile=atlas+3*((i%128)*81+iy*9+ix);
                for (int j=0;j<3;j++) {
                    float patch=(1-dy)*(tile[j]+dx*(tile[3+j]-tile[j]))+dy*(tile[27+j]+dx*(tile[30+j]-tile[27+j]));
                    target[j]=std::min(255, int((.80f*patch+.20f*colors[i*3+j])*(.57f+.45f*shade)));
                }
            }
        }
    }
}
// Directional shadow map. Store the highest occluder along each light ray.
extern "C" void shadowtris(float*map, const float*P, int n) {
    for (int i=0;i<n;i++) {
        float x[3], y[3], z[3];
        for (int j=0;j<3;j++) {
            auto p=P+9*i+3*j;
            x[j]=(p[0]+.28f*p[2]+.4f)*600;
            y[j]=(p[1]-.21f*p[2]+.45f)*600;
            z[j]=p[2];
        }
        float det=(x[1]-x[0])*(y[2]-y[0])-(y[1]-y[0])*(x[2]-x[0]);
        if (fabsf(det)<1e-5f)continue;
        int lo=clip(floorf(std::min({x[0], x[1], x[2]})), 799), hi=clip(ceilf(std::max({x[0], x[1], x[2]})), 799);
        int bot=clip(floorf(std::min({y[0], y[1], y[2]})), 639), top=clip(ceilf(std::max({y[0], y[1], y[2]})), 639);
        for (int b=bot;b<=top;b++)for (int a=lo;a<=hi;a++) {
            float u=((a-x[0])*(y[2]-y[0])-(b-y[0])*(x[2]-x[0]))/det, v=((b-y[0])*(x[1]-x[0])-(a-x[0])*(y[1]-y[0]))/det;
            if (u<0||v<0||u+v>1)continue;
            float h=z[0]+u*(z[1]-z[0])+v*(z[2]-z[0]);
            map[b*800+a]=std::max(h, map[b*800+a]);
        }
    }
}
extern "C" void shadowspheres(float*map, const float*p, const float*r, int n) {
    for (int i=0;i<n;i++, p+=3) {
        float cx=(p[0]+.28f*p[2]+.4f)*600, cy=(p[1]-.21f*p[2]+.45f)*600, rr=r[i]*600;
        for (int y=clip(ceilf(cy-rr), 639);y<=clip(floorf(cy+rr), 639);y++)for (int x=clip(ceilf(cx-rr), 799);x<=clip(floorf(cx+rr), 799);x++) {
            float d=rr*rr-(x-cx)*(x-cx)-(y-cy)*(y-cy);
            if (d<=0)continue;
            int k=y*800+x;
            map[k]=std::max(map[k], p[2]+sqrtf(d)/600);
        }
    }
}
extern "C" void shade(int n, uint8_t*im, const float*depth, const float*ray, const float*org, const float*map, const float*grains, const uint8_t*ids) {
    for (int i=0;i<n;i++, ray+=3, im+=3) {
        float d=depth[i];
        if (d>5||ids[i]==2)continue;
        float h=org[2]+d*ray[2];
        float a=(org[0]+d*ray[0]+.28f*h+.4f)*600, b=(org[1]+d*ray[1]-.21f*h+.45f)*600;
        int x=int(a), y=int(b);
        if (x<4||y<4||x>795||y>635)continue;
        const float* m=map+800*y+x;
        float bias=ids[i]? .0028f:.002f;
        int stride=std::max(1, std::min(3, int((m[0]-h)*15)));
        int s=800*stride;
        float occl=0;
        for (int dy=-s;dy<=s;dy+=s)for (int dx=-stride;dx<=stride;dx+=stride) {
            float gh=grains[(y*800+x)+dy+dx];
            bool grainShadow=gh>h+bias && gh<h+.014f;
            occl+=(m[dy+dx]>h+bias)||grainShadow;
        }
        float intensity=1-occl*.054f;
        for (int j=0;j<3;j++)im[j]=intensity*im[j];
    }
}
