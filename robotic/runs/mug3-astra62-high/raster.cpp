// CPU triangle rasterization with perspective-correct color interpolation.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct V {float x,y,z,b,g,r;};
extern "C" void draw(const V* v, const int* faces, int count, uint8_t id, int w, int h,
                     float* depth, uint8_t* ids, uint8_t* rgb) {
    for (int t=0;t<count;t++, faces+=3) {
        const V &a=v[faces[0]], &b=v[faces[1]], &c=v[faces[2]];
        if (std::min({a.z,b.z,c.z})<.015f) continue;
        float den=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
        if(std::abs(den)<1e-6f) continue;
        int xl=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x})));
        int xh=std::min(w-1,(int)std::floor(std::max({a.x,b.x,c.x})));
        int yl=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y})));
        int yh=std::min(h-1,(int)std::floor(std::max({a.y,b.y,c.y})));
        float dz0=1/a.z, dz1=1/b.z, dz2=1/c.z;
        for(int y=yl;y<=yh;y++) for(int x=xl;x<=xh;x++) {
            float l=((b.y-c.y)*(x-c.x)+(c.x-b.x)*(y-c.y))/den;
            float m=((c.y-a.y)*(x-c.x)+(a.x-c.x)*(y-c.y))/den;
            float n=1-l-m;
            if(std::min({l,m,n})<-.00001f)continue;
            l*=dz0; m*=dz1; n*=dz2; float z=1/(l+m+n);
            int p=y*w+x; if(z>=depth[p])continue;
            depth[p]=z; ids[p]=id;
            if(rgb){auto px=rgb+p*3;
                px[0]=std::min(255.f,std::max(0.f,(l*a.b+m*b.b+n*c.b)*z));
                px[1]=std::min(255.f,std::max(0.f,(l*a.g+m*b.g+n*c.g)*z));
                px[2]=std::min(255.f,std::max(0.f,(l*a.r+m*b.r+n*c.r)*z));
            }
        }
    }
}
