// Small CPU rasterizer, textured solids and articulated tool geometry.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
namespace {
constexpr float pi=3.14159265f;
struct V {
    float x=0,y=0,z=0;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator-()const{return {-x,-y,-z};}
    V operator*(float f)const{return {x*f,y*f,z*f};}
    V mul(V b)const{return {x*b.x,y*b.y,z*b.z};}
    float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    float norm()const{return sqrtf(dot(*this));}
    V unit()const{return *this*(1/max(norm(),1e-9f));}
};
V load(float*a){return {a[0],a[1],a[2]};}
constexpr V X{1,0,0},Y{0,1,0},Z{0,0,1},white{1,1,1};
struct Frame {
    V o={}, x=X,y=Y,z=Z;
    V rot(V p)const{return x*p.x+y*p.y+z*p.z;}
    V operator()(V p)const{return o+rot(p);}
    V inv(V p)const{p=p-o;return {x.dot(p),y.dot(p),z.dot(p)};}
};
Frame turn(V o,float q){float c=cosf(q),s=sinf(q);return {o,{c,s,0},{-s,c,0},Z};}
struct Camera {
    Frame axes;
    float f,cx,cy,k;
    V proj(V p)const{
        V a=axes.inv(p);float z=max(.01f,a.z);float x=a.x/z,y=a.y/z;
        float l=f*(1+k*(x*x+y*y));return {cx+x*l,cy+y*l,a.z};
    }
};
Camera refCamera(){
    float p=0.6912f,r=0.00446f;V u{0,-sinf(p),-cosf(p)},v{0,cosf(p),-sinf(p)};
    return {{{0,0,485.20464f},X*cosf(r)-u*sinf(r),u*cosf(r)+X*sinf(r),v},507.3516f,337.46607f,237.6287f,0.039f};
}
Frame look(V eye,V target){V z=(target-eye).unit(),x=z.cross(Z).unit();return {eye,x,z.cross(x),z};}
Camera novelCamera(){return {look({402,-82,627},{19,389,110}),577,320,240,0};}
enum {MATTE,STEEL,GLOSS,LAMP,GRIP,DOOR,TOP,KEYS,INNER,GLASS,BUTTON};
struct Mat {V col; int kind=MATTE;};
struct Vert {V p,n;};
struct Tri {Vert v[3];Mat m;int id;};
struct Mesh {
    vector<Tri> tris;
    Frame co;
    int id=0;
    void triangle(V a,V b,V c,V na,V nb,V nc,Mat m){
        tris.push_back({{{co(a),co.rot(na)},{co(b),co.rot(nb)},{co(c),co.rot(nc)}},m,id});
    }
    void quad(V a,V b,V c,V d,V n,Mat m){triangle(a,b,c,n,n,n,m);triangle(a,c,d,n,n,n,m);}
    void rect(V center,V u,V v,V n,Mat m){quad(center-u-v,center+u-v,center+u+v,center-u+v,n,m);}
    void box(V center,V size,Mat m){
        V u=X*(size.x*.5f),v=Y*(size.y*.5f),w=Z*(size.z*.5f);
        for(float t:{-1.f,1.f}){
            rect(center+u*t,v,w,X*t,m);rect(center+v*t,w,u,Y*t,m);rect(center+w*t,u,v,Z*t,m);
        }
    }
    void roundbox(V center,V size,float r,Mat m){
        // subdivide the six faces of a rounded cuboid
        V h=size*.5f-white*r;
        for(int j=0;j<3;j++){
            V a=j==0?X:j==1?Y:Z,b=j==0?Y:j==1?Z:X,c=a.cross(b);
            for(float s:{-1.f,1.f}){
                Vert v[4][4];
                for(int k=0;k<4;k++)for(int l=0;l<4;l++){
                    V n=(c*s+a*float((k==3)-(k==0))+b*float((l==3)-(l==0))).unit();
                    V pos=(c*s+a*(k<2?-1.f:1.f)+b*(l<2?-1.f:1.f)).mul(h)+n*r;
                    v[k][l]={center+pos,n};
                }
                for(int k=0;k<3;k++)for(int l=0;l<3;l++){
                    Vert a0=v[k][l],b0=v[k+1][l],c0=v[k+1][l+1],d0=v[k][l+1];
                    triangle(a0.p,b0.p,c0.p,a0.n,b0.n,c0.n,m);triangle(a0.p,c0.p,d0.p,a0.n,c0.n,d0.n,m);
                }
            }
        }
    }
    void tube(V a,V b,float r,Mat m,int cnt=24,float endr=-1,bool caps=true){
        if(endr<0)endr=r;
        V z=(b-a).unit(),x=z.cross(fabs(z.z)<.8f?Z:Y).unit(),y=z.cross(x),u=x;
        float grad=(r-endr)/max(.001f,(b-a).norm());
        for(int j=1;j<=cnt;j++){
            float t=2*pi*j/cnt;V v=x*cosf(t)+y*sinf(t);
            V n1=(u+z*grad).unit(),n2=(v+z*grad).unit();
            triangle(a+u*r,a+v*r,b+v*endr,n1,n2,n2,m);
            triangle(a+u*r,b+v*endr,b+u*endr,n1,n2,n1,m);
            if(caps){triangle(a,a+u*r,a+v*r,-z,-z,-z,m);triangle(b,b+v*endr,b+u*endr,z,z,z,m);}
            u=v;
        }
    }
    void bar(V a,V b,V across,float w,float d,Mat m){
        V z=(b-a).unit(),x=across.unit(),y=z.cross(x).unit();Frame was=co;
        co={was((a+b)*.5f),was.rot(x),was.rot(y),was.rot(z)};
        box({}, {w,d,(b-a).norm()},m);co=was;
    }
    void cable(V a,V b,V c,float r,Mat m,int n=12){
        V last=a;
        for(int i=1;i<=n;i++){
            float t=float(i)/n;V next=a*((1-t)*(1-t))+b*(2*t*(1-t))+c*(t*t);
            tube(last,next,r,m,8);last=next;
        }
    }
};
constexpr Mat silver{{161,166,171},STEEL}, darkMetal{{74,78,85},STEEL},
 black{{13,19,22},GRIP},rubber{{11,14,18}}, graphite{{31,36,41},GRIP},
 bronze{{52,24,19},GLOSS},brass{{153,115,70},STEEL},aluminum{{186,190,194},STEEL};
void robot(Mesh &g,float* p,int side){
    g.id=2;
    V tip=load(p),x=load(p+3),y=load(p+6),z=load(p+9);
    float open=p[12],j7=p[14],sign=side?-1:1;
    // local Z along hand, X left across jaws, Y up
    float offset=32*open-19;
    float L=(side?132.f:129.f)+sqrtf(39*39-offset*offset)-sqrtf(39*39-19*19);
    V wrist=tip-z*L;
    g.co={wrist,x,y,z};
    g.tube(Z*(-82),Z*(-3),30.4,silver,36);
    for(float h:{-76.f,-61.f,-16.f,-9.f})g.tube(Z*h,Z*(h+1),30.65,h==-16?darkMetal:silver,32);
    g.tube(-Z*4,Z,29,aluminum,32);g.tube(Z,Z*7,25,graphite);
    g.roundbox({0,0,38},{45,37,70},9,black);
    g.tube({0,-17,75},{0,17,75},21,black);
    g.roundbox({-1,0,76},{69,34,29},8,black);
    for(float s:{-1.f,1.f}) {
        float f=s*(5+32*open);
        V end={f,0,L},pivot={s*30-1,0,78},root={f+s*6,0,L-18};
        g.roundbox(end,{10.4,18,20},2.4,rubber);
        g.roundbox(root+Z*3,{9,16,21},2,black);
        g.bar(root,end,Y,14,8,black);
        for(float y:{-10.f,10.f}){
            V a=pivot+Y*y,b=root+Y*y;
            g.bar(a,b,Y,6,9,black);g.bar(a-X*(s*10),b-X*(s*6),Y,5,5,graphite);
        }
        for(V q:{pivot,root,pivot-X*(s*10)}){
            float w=q.z==pivot.z?19.f:14.f;
            g.tube(q-Y*w,q+Y*w,5.9,black,14);
            g.tube(q+Y*w,q+Y*(w+1.1f),3,darkMetal,12);
            g.tube(q-Y*w,q-Y*(w+1.1f),2.6,darkMetal,12);
        }
    }
    // Camera bracket on top and signal connector on inner side
    V a={0,26,-59},b={0,53,-48},c={0,66,-24},d={0,115,-15};
    g.tube(a-X*11,a+X*11,11,silver);
    g.bar(a,b,X,29,12,silver);g.bar(b,c,X,26,9,aluminum);g.bar(c,d-Y*20,X,24,10,aluminum);
    g.tube(c-X*14,c+X*14,6,silver,16);
    for(float s:{-1.f,1.f}){
        g.tube(a+X*(11*s),a+X*(13*s),4,darkMetal,12);
        g.tube(c+V{s*10,-6,-6},c+V{s*10,-6,-8},2.5,darkMetal,12);
    }
    float headZ=side?-11:-2;
    V head={sign*1.5f,114,headZ};
    g.roundbox(head,{36,50,29},5,aluminum);
    g.roundbox(head-Z*16,{23,51,6},2,silver);
    g.roundbox(head+Z*15,{37,49,6},2,rubber);
    for(float yy:{-12.f,12.f}){
        g.tube(head+Y*yy-Z*19,head+Y*yy-Z*20,3,darkMetal,16);
        g.tube(head+Y*yy-Z*20,head+Y*yy-Z*20.5f,1.5,rubber,12);
        g.tube(head+Y*yy+Z*18,head+Y*yy+Z*19,7,darkMetal);
        g.tube(head+Y*yy+Z*19,head+Y*yy+Z*19.5,4,{{15,32,51},GLOSS});
    }
    g.bar(c,head-Z*13-Y*19,X,23,8,silver);
    g.tube(c-X*14,c-X*15,3.5,darkMetal,12);
    for(float s:{-1.f,1.f}){
        V f={10*s,94,-16};
        g.tube(f-Z*4,f-Z*6,2.35,darkMetal,12);
    }
    V in=X*(-sign);
    V cc=in*29-Z*44;
    g.tube(cc,cc+in*2,10,darkMetal);g.tube(cc+in*2,cc+in*3,7,{{24,255,232},LAMP});
    g.tube(cc+in*3,cc+in*3.5,4.6,{{27,90,93},GLOSS});
    g.tube(cc-Z*9,cc-Z*9+in*14,3,silver,12);
    g.tube(cc-Z*11+in*14,cc+Z*2+in*14,4,silver,14);
    g.tube(cc+Z*2+in*14,cc+Z*32+in*14,3,black,10);
    g.cable(cc+Z*32+in*14,in*41+Z*16,in*22+Z*19,1.45,black);
    for(float h:{-64.f,-22.f})for(float s:{-1.f,1.f}){
        V t=Y*.8+X*(.6f*s);g.tube(t*30+Z*h,t*31+Z*h,2.25,darkMetal,10);
    }
    g.tube(-Z*82,-Z*94,30,bronze,32);
    V center=-Z*119;
    g.tube(center-Y*44,center+Y*44,32,bronze,40);
    g.tube(center+Y*44,center+Y*46,31,brass,40,30);
    g.tube(center+Y*43,center+Y*44,32,{{82,50,30},STEEL},40,31);
    for(float s:{-1.f,1.f})g.tube(center+Y*46+X*(25*s),center+Y*46.5+X*(25*s),1.6,darkMetal,10);
    V fore={sinf(j7),0,-cosf(j7)};
    V u=center+fore*62;
    g.bar(center-Y*8,u-Y*8,Y,48,46,bronze);
    V axis=Y.cross(fore);
    g.tube(u-axis*37,u+axis*37,35,bronze,36);
    g.tube(u-axis*38,u-axis*37,29,bronze,32);
    for(float s:{-1.f,1.f}){
        g.tube(u+axis*(37*s),u+axis*(38*s),33,{{47,25,24},GLOSS},36);
        g.tube(u+axis*(38*s),u+axis*(39*s),31,bronze,36,30);
    }
    V shoulder=g.co.inv(load(p+15)),elbow=g.co.inv(load(p+18)); V v=(elbow-u).unit();
    g.tube(u+v*17,u+v*255,36,bronze,32,46);
    g.tube(u+v*55,u+v*63,39,bronze,32,39.5);
    g.tube(u+v*63,u+v*64,39.5,{{37,22,18}},32);
    g.tube(u+v*166,u+v*171,43.5,{{42,24,22},GLOSS});
    g.tube(u+v*236-axis*50,u+v*236+axis*50,48,bronze,32);
    g.tube(elbow,shoulder,45,bronze,32,54);
    g.tube(shoulder-X*71,shoulder+X*71,61,bronze,32);
}
constexpr float hx=17.72015f,hy=14.92582f,H=241.81077f,W=360,D=23.8f;
constexpr Mat ivory{{181,174,163}},inside{{192,177,167},INNER},shell{{153,151,143}},dark{{34,30,29}};
void oven(Mesh &g,Frame main,Frame door,float press,bool masks){
    g.id=1; g.co=door;
    g.roundbox({W/2-hx,D/2-hy,H/2},{W,D,H},3.3,{{176,168,156},DOOR});
    if(masks)return;
    g.id=0;
    // Seal and trim around the viewing pane, inner grille, hook pair
    g.roundbox({161,8,120},{325,5,217},2,{{77,68,62}});
    g.roundbox({161,11,120},{307,3,202},1.4,{{159,152,143}});
    g.roundbox({161,13,120},{254,4,142},1.8,graphite);
    g.rect({161,15.1f,120},X*118,Z*63,Y,{{39,40,40},GLASS});
    for(float z:{76.f,168.f}){
        g.box({324,20,z},{8,30,9},rubber);
        g.bar({324,33,z+4},{324,38,z-9},X,8,8,black);
    }
    g.co=main;
    // chassis, flange, recess, control panel
    g.box({201,309,121},{440,91,238},shell);
    g.roundbox({-1,180,121},{34,348,239},4,shell);
    g.box({327,148,121},{33,286,239},{{137,129,122}});
    g.roundbox({158,148,18},{350,285,27},3,shell);
    g.box({158,148,225},{350,285,27},shell);
    g.roundbox({201,180,239},{440,352,7},3,{{153,151,146},TOP});
    Mat panel{{156,145,134},KEYS};
    g.box({382,180,121},{78,348,242},panel);
    g.box({382,-5,141},{78,22,202},panel);
    g.box({382,-5,6},{78,22,12},panel);
    g.box({350,-5,26},{14,22,28},panel);
    g.box({418,-5,26},{6,22,28},panel);
    g.box({386,5.5f,26},{58,1,28},dark);
    g.box({342.5f,1,120},{1.1f,20,237},shell);
    g.roundbox({386,-6+press,26},{56,20.2f,25},5,{{174,161,150},BUTTON});
    // moving plunger is seen through a recessed aperture
    // inner walls (the front surround consists of four strips)
    g.rect({0,3.6f,121},X*17,Z*116,-Y,shell);
    g.rect({326,3.6f,121},X*16,Z*116,-Y,shell);
    g.rect({149,3.6f,18},X*162,Z*14,-Y,{{148,141,141}});
    g.rect({149,3.6f,225},X*162,Z*14,-Y,shell);
    g.rect({164,261,121},X*150,Z*94,-Y,inside);
    g.rect({164,137,32},X*148,Y*133,Z,inside);
    g.rect({164,137,211},X*148,Y*133,-Z,inside);
    g.rect({16.8f,137,121},Y*133,Z*90,X,inside);
    g.rect({310,137,121},Y*133,Z*90,-X,inside);
    g.rect({309,137,154},Y*37,Z*38,-X,{{255,238,194},LAMP});
    for(int j=-3;j<=3;j++)g.box({308,137+j*10.f,154},{1,1.4f,78},inside);
    for(float z:{76.f,168.f})g.box({324,3,z},{11,2,25},rubber);
    for(float x:{1.f,329.f})for(float z:{14.f,228.f})g.tube({x,1,z},{x,4,z},4,silver,12);
    for(float x:{16.f,387.f})for(float y:{35.f,272.f})g.tube({x,y,-12},{x,y,6},16,dark);
    // turntable assembly
    V u={162,149,32.2f};
    g.tube(u,u+Z*2,123,{{177,151,133},INNER},72,121);
    g.tube(u+Z*2,u+Z*4,86,{{124,91,75},INNER},72,83);
    g.tube(u+Z*4,u+Z*7,79,{{201,164,142},INNER},72,76);
    g.tube(u+Z*7,u+Z*8,115,{{184,146,124},INNER},80,113,false);
    g.tube(u+Z*8,u+Z*10,114,{{242,206,168},INNER},80,112,false);
    g.tube(u+Z*7,u+Z*11,15,{{222,195,165},INNER},24,12);
    for(int j=0;j<3;j++){
        float a=2*pi*j/3;V v={cosf(a),sinf(a),0};
        g.tube(u+v*12+Z*11,u+v*12+Z*16,4,{{236,207,181},INNER},12);
        g.tube(u+v*83+Z*3,u+v*83+Z*6,6,{{226,204,170},INNER},12);
    }
    for(int j=0;j<15;j++){
        float y=96+j*10;g.box({421.1f,y,177},{1.5f,4,67},{{57,55,52}});
    }
    g.cable({-10,275,37},{-186,251,-36},{-335,296,-7},3.8,black);
    g.cable({-335,296,-7},{-440,327,2},{-447,303,21},3.8,black);
    g.roundbox({-460,302,0},{62,154,29},5,ivory);
    g.box({-451,308,17},{29,29,21},graphite);
    g.co={};
}
struct Pixel {float dist;int face;float v,w;};
struct Buffer {
    int w,h; vector<Pixel> pixels;
    Buffer(int w,int h):w(w),h(h),pixels(w*h,{1e10f,-1,0,0}){}
    // perspective-correct barycentric interpolation
    void triangle(V a,V b,V c,int idx,bool persp){
        float x1=b.x-a.x,x2=c.x-a.x,y1=b.y-a.y,y2=c.y-a.y;
        float det=x1*y2-x2*y1;
        if(fabs(det)<1.e-7f)return;
        int x0=max(0,int(ceilf(min({a.x,b.x,c.x})))),x3=min(w-1,int(floorf(max({a.x,b.x,c.x}))));
        int y0=max(0,int(ceilf(min({a.y,b.y,c.y})))),y3=min(h-1,int(floorf(max({a.y,b.y,c.y}))));
        if(x3<x0||y3<y0)return;
        float iv=1/det; y2*=iv;x2*=iv;x1*=iv;y1*=iv;
        float za=persp?1/a.z:a.z,zb=persp?1/b.z:b.z,zc=persp?1/c.z:c.z;
        for(int j=y0;j<=y3;j++){
            Pixel *row=pixels.data()+j*w;
            float dy=j-a.y;
            for(int i=x0;i<=x3;i++){
                float dx=i-a.x,v=dx*y2-dy*x2,t=dy*x1-dx*y1;
                if(v<-.00001f||t<-.00001f||v+t>1.00001f)continue;
                float z=(1-v-t)*za+v*zb+t*zc;
                if(persp){z=1/z;v*=z*zb;t*=z*zc;}
                if(z<row[i].dist) row[i]={z,idx,v,t};
            }
        }
    }
};
constexpr int S=1140;
struct Render {
    Mesh mesh;
    Camera ref=refCamera(),cam;
    Frame main,door;
    float angle,press;
    unsigned char *im;
    bool lit,novel;
    V light=V{-.48f,-.29f,1}.unit(),fill=V{.75f,-.4f,.54f}.unit();
    Frame sun=look(V{0,369,40}+light*1000,V{0,369,40});
    Buffer shadow=Buffer(0,0);
    V sunproj(V p){V u=sun.inv(p);return {u.x+S/2,u.y+S/2,u.z};}
    void shadowmap(){
        shadow=Buffer(S,S);
        for(auto &t:mesh.tris){

            shadow.triangle(sunproj(t.v[0].p),sunproj(t.v[1].p),sunproj(t.v[2].p),0,false);
        }
    }
    float occlusion(V p){
        V a=sunproj(p);int x=int(a.x),y=int(a.y);if(x<33||x>=S-33||y<33||y>=S-33)return 0;
        const auto* ptr=shadow.pixels.data()+x+y*S;
        float dz=a.z-ptr->dist;
        float r=clamp(dz*.15f,4.f,29.f);int hits=0;
        constexpr int samples=16;
        static const auto spiral=[](){vector<V> o;for(int i=0;i<samples;i++){
            float u=2.4f*i;o.push_back(V{cosf(u),sinf(u),0}*sqrtf(i/float(samples)));}return o;}();
        for(V t:spiral){int i=int(t.x*r),j=int(t.y*r);if(ptr[i+j*S].dist<a.z-2-r*.55f)hits++;}
        return hits*(1.f/samples);
    }
    V tex(V pt){
        V t=ref.proj(pt);float x=clamp(t.x,0.f,638.99f),y=clamp(t.y,0.f,478.99f);
        int i=int(x),j=int(y);auto* p=im+(i+640*j)*3;
        auto v=[](unsigned char* b){return V{float(b[2]),float(b[1]),float(b[0])};};
        return (v(p)*(1-x+i)+v(p+3)*(x-i))*(1-y+j)+(v(p+1920)*(1-x+i)+v(p+1923)*(x-i))*(y-j);
    }
    V shade(V p,V n,Mat mat){
        V v=(cam.axes.o-p).unit();n=n.unit();
        V a=main.inv(p);float nl=max(0.f,n.dot(light)),nf=max(0.f,n.dot(fill));
        float occ=occlusion(p+n*2),vis=1-occ;
        float bright=.69f+.105f*n.z+.23f*nl*vis+.14f*nf-.12f*occ;
        V reflection=n*(2*n.dot(v))-v;
        V col=mat.col*bright;
        switch(mat.kind){
        case LAMP:return mat.col;
        case STEEL:case GRIP:case GLOSS:{
            bool isSteel=mat.kind==STEEL;
            V t=reflection;
            float spec=powf(max(0.f,t.dot(light)),26)*vis+powf(max(0.f,t.dot(fill)),38)*.87f;
            float edge=powf(1.f-clamp(n.dot(v),0.f,1.f),4);
            float band=powf(max(0.f,1-abs(t.y+.36f)),11);
            float strip=powf(max(0.f,1-abs(t.x+.55f)),16)*max(0.f,t.z);
            spec+=.92f*strip+.7f*powf(max(0.f,t.dot(V{-.19f,.94f,.28f})),68);
            float shine=(.65f*spec+.42f*band+.26f*edge);
            col=col*(.87f+.12f*t.z+.075f*t.x)+V{.89f,.97f,1.05f}*(shine*(isSteel?111:mat.kind==GRIP?31:98));
            if(isSteel)col=col+V{-11,0,7}*max(0.f,-t.x);
            break;}
        case DOOR:{
            V l=door.inv(p); float x=l.x+hx,z=l.z;
            V nd={door.x.dot(n),door.y.dot(n),n.z};
            if(nd.y<-.65f || nd.z>.75f){
                V q=main(l);
                col=tex(q)*(1-.13f*occ)*(.995f+.04f*angle);
                if(nd.y<-.6f){
                    float glass=clamp((97-col.x)*.018f,0.f,1.f)*clamp(min(117-abs(x-180),72-abs(z-119))*.2f,0.f,1.f);
                    float reflection=clamp(angle*1.34f,0.f,1.f);
                    col=col+V{17,20,23}*(reflection*glass);
                    if(lit)col=col+V{28,9,3}*(glass*max(0.f,1-angle*1.8f));
                }
            }else col=col*(nd.y>.5?.92f:1.04f);
            break;}
        case TOP:case KEYS:case BUTTON:{
            if(mat.kind==KEYS&&a.z>11.99f&&a.z<40.01f&&a.x>356.99f&&a.x<415.01f&&a.y>-15.9f)return {103,91,80};
            if(n.z>.72f||n.dot(main.y)<-.78f){
                V uv=ref.proj(p);
                V sample=tex(mat.kind==BUTTON?p-main.y*press:p);
                float w=clamp((uv.y+12)*.063f,0.f,1.f);
                if(mat.kind==TOP)w*=clamp((361-a.y)*.09f,0.f,1.f);
                col=(sample*w+V{135,137,134}*(1-w))*(1-.16f*occ);
                if(mat.kind==KEYS&&a.x>358&&a.z>183&&a.z<220)col=col*1.025f;
            }
            break;}
        case GLASS:return col*(.9f+.17f*cosf(2*p.z));
        case INNER:{
            float dist=(a-V{299,118,150}).norm();
            float glow=lit?clamp(1.32f-dist*.003f,.32f,1.25f):.04f;
            V u=a-V{162,149,32};float rad=sqrtf(u.x*u.x+u.y*u.y);
            float ao=clamp(min({a.x-15,312-a.x,268-a.y})*.018f,.44f,1.f);
            if(a.z>49){
                ao=clamp((a.z-22)*.012f,.20f,.9f)*clamp((220-a.z)*.014f,.3f,1.f);
                if(a.y>258)ao*=.55f;
            }
            float hot=0;
            if(a.z<50&&a.z>32&&rad<110){
                hot=13*powf(max(0.f,reflection.dot(V{.27f,.48f,.84f})),36);
                if(rad<79)ao*=.63f+.4f*(1-rad/80.f);
                hot+=15*expf(-abs(rad-103.f)*.28f)+4*cosf(rad*.085f);
                hot+=18*expf(-abs(rad-16.f)*.65f);
            }
            return (mat.col.mul(V{.42f,.39f,.41f}+V{.52f,.29f,.20f}*glow)*(.63f+.37f*ao)+V{hot,hot*.7f,hot*.4f});}
        default: break;
        }
        if(lit && mat.kind!=DOOR && mat.kind!=TOP){
            V to=V{130,20,110}-a;
            float warm=max(0.f,1-to.norm()/400.f)*max(0.f,n.dot(main.rot(to.unit())));
            col=col+V{31,12,3}*warm;
        }
        return col;
    }
    V armPos[2];
    V environment(float x,float y,float &depth){
        float u=(x-cam.cx)/cam.f,v=(y-cam.cy)/cam.f;
        float k=1/(1+cam.k*(u*u+v*v));
        V ray=cam.axes.rot({u*k,v*k,1});
        V pos=cam.axes.o;
        float t=ray.z<0?(-12.1f-pos.z)/ray.z:5000;
        V p=pos+ray*t;depth=t;
        if(p.y>866 || p.x < -825 ||t>=5000){
            depth=2000.f;
            if(!novel){
                float sx=x;
                V c=tex(cam.axes({k*(sx-cam.cx)/cam.f,k*(y-cam.cy)/cam.f,1.f}));
                float a=clamp((y-134.f)/22,0.f,1.f);
                return c*(1-a)+V{170,170,168}*a;
            }
            float f=5*sinf(x*.041f+y*.019f)+2*sinf(x*.106f+y*.04f)+2*sinf(x*.18f+y*.031f);
            return V{178,176,174}+white*f;
        }
        V a=main.inv(p);
        float shade=occlusion(p)*.043f;
        float dx=max(abs(a.x-201)-216.f,0.f),dy=max(abs(a.y-148)-125.f,0.f);
        float ds=dx*dx+dy*dy;
        shade+=.17f*expf(-ds/780)+.08f*expf(-ds/13200);
        V dd=door.inv(p);float da=clamp(dd.x+hx,0.f,W);
        float de=dd.x+hx-da;shade+=.125f*expf(-de*de/2400-dd.y*dd.y/1800);
        shade+=.09f*expf(-de*de/4600-(dd.y-36)*(dd.y-36)/5700);
        for(V arm:armPos){V d=p-arm;
            shade+=.25f*expf(-d.x*d.x/8100-d.y*d.y/58000);
            V g=p-arm-V{36,116,0};
            shade+=.10f*expf(-g.x*g.x/5200-g.y*g.y/22000);}
        V col=V{171,170,166}*(1-shade);
        float falloff=clamp((500-p.y)*.00032f,.0f,.26f);
        col=col-V{100,82,48}*falloff;
        if(lit){V d=a-V{150,-94,-12};col=col+V{27,9,0}*expf(-d.dot(d)/12200);}
        return col;
    }
    void render(int scale,unsigned char* out,float* depth){
        int w=640*scale,h=480*scale;Buffer buf(w,h);
        for(int i=0;i<int(mesh.tris.size());i++){
            auto &t=mesh.tris[i];V a[3];
            for(int j=0;j<3;j++){
                a[j]=cam.proj(t.v[j].p);
                a[j].x=(a[j].x+.5f)*scale-.5f;a[j].y=(a[j].y+.5f)*scale-.5f;
            }
            if(min({a[0].z,a[1].z,a[2].z})<10)continue;
            buf.triangle(a[0],a[1],a[2],i,true);
        }
        for(int j=0;j<h;j++)for(int i=0;i<w;i++){
            int idx=j*w+i;
            Pixel pix=buf.pixels[idx];
            if(!im){out[idx]=pix.face<0?0:mesh.tris[pix.face].id;continue;}
            V col;
            if(pix.face<0){
                col=environment((i+.5f)/scale-.5f,(j+.5f)/scale-.5f,pix.dist);
            }else{
                auto &t=mesh.tris[pix.face];float v=pix.v,w=pix.w,u=1-v-w;
                V p=t.v[0].p*u+t.v[1].p*v+t.v[2].p*w;
                V n=t.v[0].n*u+t.v[1].n*v+t.v[2].n*w;
                col=shade(p,n,t.m);
            }
            depth[idx]=pix.dist;
            out[3*idx+0]=uint8_t(clamp(col.z,0.f,255.f));out[3*idx+1]=uint8_t(clamp(col.y,0.f,255.f));out[3*idx+2]=uint8_t(clamp(col.x,0.f,255.f));
        }
    }
};
}
extern "C" void draw(float *data,int scale,unsigned char* first,unsigned char* image,float* depth,unsigned char* second,float* depth2){
    Render r;
    r.im=first;
    r.angle=data[4];r.press=data[5];r.lit=data[6]<.5f || data[5]>4;
    r.main=turn(load(data),data[3]);r.door=turn(load(data),data[3]-data[4]);
    oven(r.mesh,r.main,r.door,r.press,first==nullptr);
    for(int k=0;k<2;k++){
        float *p=data+7+21*k;
        robot(r.mesh,p,k);r.armPos[k]=load(p)-load(p+9)*124;
    }
    if(first)r.shadowmap();
    r.novel=false;r.cam=r.ref;r.render(scale,image,depth);
    if(second){r.novel=true;r.cam=novelCamera();r.render(scale,second,depth2);}
}
