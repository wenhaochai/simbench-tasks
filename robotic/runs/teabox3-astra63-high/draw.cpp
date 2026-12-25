#include "math3.h"
#include <vector>
// Small CPU triangle renderer. Colors here are linear combinations of RGB values.
// Material ids 1-3 sample wood, fabric and paint. 4-6 shade the
// robot parts with specular highlights. 7 is the dark panel edge.
struct Paint { V rgb; int mat=0; };
Paint wood{{148,124,102},1},edge{{179,150,123},1},panel{{157,147,137},2},blue{{83,161,191},3},
    bin{{102,67,48},1},inner{{68,43,28},1},ribbon{{197,191,185}},
    plastic{{173,54,26},4},metal{{20,25,36},5},black{{8,9,14},5},steel{{121,136,155},6},
    bolt{{169,178,192},6},wire{{26,18,22}},redwire{{92,28,25}};
struct Tri { V a,b,c; Paint color; int label; };
struct Mesh{
    vector<Tri> tri;
    int label=0;

    void triangle(V a,V b,V c,Paint p){tri.push_back({a,b,c,p,label});}
    void quad(V a,V b,V c,V d,Paint p){triangle(a,b,c,p);triangle(c,d,a,p);}
    void box(V o,V x,V y,V z,Paint p){
        auto face=[&](V o,V a,V b){quad(o-a-b,o+a-b,o+a+b,o-a+b,p);};
        for(double s:{-1.,1.}){face(o+x*s,y,z);face(o+y*s,x,z);face(o+z*s,x,y);}
    }
    void tube(V a,V b,double ra,Paint p,int count=10,double rb=-1){
        if(rb<0)rb=ra;
        V d=(b-a).unit(),i=(abs(d.z)<.8?Z:X).cross(d).unit(),j=d.cross(i),k=i;
        for(int h=1;h<=count;h++){
            double w=h*(2*M_PI/count);V l=i*cos(w)+j*sin(w);
            quad(a+k*ra,b+k*rb,b+l*rb,a+l*ra,p);
            triangle(a,a+k*ra,a+l*ra,p);triangle(b,b+k*rb,b+l*rb,p);k=l;
        }
    }
    // Loft octagonal cross sections along an axis
    struct Slice{double t,offset,width,thick;};
    void loft(V o,V a,V b,V c,initializer_list<Slice> shape,Paint p){
        V prev[8];int idx=0;
        for(auto s:shape){
            V m=o+a*s.t+b*s.offset,x=b*s.width,y=c*s.thick;
            V pts[]={x+y*.68,x*.68+y,-x*.68+y,-x+y*.68,-x-y*.68,-x*.68-y,x*.68-y,x-y*.68};
            for(int i=0;i<8;i++){
                int j=(i+1)%8;
                if(idx==0||idx==int(shape.size())-1)triangle(m,m+pts[i],m+pts[j],p);
                if(idx)quad(prev[i],prev[j],m+pts[j],m+pts[i],p);
            }
            for(int i=0;i<8;i++)prev[i]=m+pts[i];
            idx++;
        }
    }
    void screw(V o,V a,double s){

        tube(o-a*.3,o+a*1.2,s,bolt,8,.85*s);
        tube(o+a*1.2,o+a*1.3,.45*s,black,6);
    }
    void cord(V a,V b,V c,V d,double size,Paint p){

        V last=a;
        for(int i=1;i<=14;i++){
            double t=i/14.,u=1-t;V v=a*(u*u*u)+b*(3*t*u*u)+c*(3*t*t*u)+d*(t*t*t);
            tube(last,v,size,p,6);last=v;
        }
    }
    void loop(V origin,V middle,V tail,Frame D){
        V prev[4],dir=(tail-middle).unit();
        V wide=(D.y-dir*dir.dot(D.y)).unit(),up=dir.cross(wide);
        // The rounded fold and two flat spans follow the simulated tab elements.
        for(int i=0;i<=24;i++){
            V x,y;double s=i<=12?1.:-1.;
            if(i<9||i>15){
                double t=min(i,24-i)/9.;
                x=origin*(1-t)+tail*t+(middle-(origin+tail)*.5)*(4*t*(1-t))+up*(s*(1+4*t+1.14*sin(t*M_PI)));
                y=up*s;
            }else{
                double a=(i-9)*M_PI/6;y=up*cos(a)+dir*sin(a);x=tail+y*5;
            }
            V v=wide*6.5,z=y*1.37;V pts[]={x-v-z,x-v+z,x+v+z,x+v-z};
            if(i)for(int j=0;j<4;j++){int k=(j+1)%4;quad(prev[j],prev[k],pts[k],pts[j],ribbon);}
            for(int j=0;j<4;j++)prev[j]=pts[j];
        }
    }
    void cabinet(const Sample &s){
        V o=s.origin; Frame R=s.axes;
        auto plank=[&](V c,double x,double y,double z,Paint p){box(o+R*c,R.x*x,R.y*y,R.z*z,p);};
        label=2;
        for(double u:{-1.,1.}){
            plank({-55,115.5*u,122.835},55,3.5,122.835,wood);
            {
                tube(o+R*V{-4,118*u,137.6},o+R*V{-4,119.35*u,137.6},1.6,inner);
                tube(o+R*V{-5,118*u,17},o+R*V{-5,119.35*u,17},1.48,bin);
            }
        }
        plank({-55,0,241.67},55,112,4,wood);
        plank({-55,0,123},55,112,4,edge);
        plank({-55,0,5},55,112,5,wood);
        plank({-108,0,121},2,112,120,inner);
        plank({-4.,0,65},4.,111,53,blue);
        loop(o+R*V{0,0,116},o+R*V{14,0,116},o+R*V{27,0,116},R);
        V h=o+R*V{-4,0,137.6};Frame D=R.pitch(s.angle);
        {
            // Compartment, with circular sector sides and separators
            for(double y:{-105.,-35.,35.,105.}){
                V c=h+D.y*y;
                for(int j=0;j<22;j++){
                    auto arc=[&](int k){double a=k*1.055/22;return c+(D.z*cos(a)-D.x*sin(a))*91-D.x*3;};
                    V a=arc(j),b=arc(j+1),e=D.y*1.4;
                    triangle(c-e,a-e,b-e,bin);triangle(c+e,a+e,b+e,bin);
                    quad(a-e,b-e,b+e,a+e,edge);
                }
            }
            Frame back=D.pitch(-1.055);
            box(h+back.z*45-D.x*3,back.x*2,back.y*106,back.z*45,inner);
        }
        label=1;
        box(h+D.z*45,D.x*4,D.y*110.8,D.z*53.4,Paint{{94,63,46},7});
        box(h+D.z*45+D.x*4.38,D.x*.44,D.y*110.8,D.z*53.4,panel);
        label=3;
        loop(h+D*V{4.8,0,98.4},s.tab[0],s.tab[1],D);
    }
    void finger(V p,V d,V v,V w){
        loft(p,-d,v,w,{{-5.7,0,2.4,3.7},{-3.3,0,5.2,6.4},{2,.8,5.1,7.9},{20,4.7,8.7,9.4},{51,12.2,10,11.3},{73,19.2,11.,12.6}},plastic);

        for(double s:{-1.,1.})for(int i=0;i<6;i++){
            double t=5+9*i;V a=p-d*t+v*(t*.23+2.)+w*((8.+.071*t)*s);
            tube(a-w*(.45*s),a+w*(.4*s),.97,inner,7);
        }
        for(int i=0;i<9;i++){
            V a=p-d*(3.*i)-v*(4.7-i*.13);box(a,d*.45,v*.9,w*5,plastic);
        }
    }
    void machine(const V* q,const double* par){
        V S=q[0],E=q[1],T=q[2],side=q[3],D=q[5],V1=q[6],W=q[7],J=q[8],P=q[9],K=q[10],D2=q[11],V2=q[12];
        V adjust{par[19],par[20],par[21]};J+=adjust;K+=adjust;P+=adjust;
        label=4;finger(J-V1*(5+par[14]),D,-V1,W);finger(K+V2*(par[14]-5),D2,V2,W);

        // Palm, servo and moving yoke
        V palm=J-D*83.-V1*22;
        loft(palm,V1,D,W,{{-24,0,17,15},{-19,0,21,22},{14,0,21,22},{19,0,18,21}},plastic);
        box(palm+D*12-V1*9,D*10,V1*11,W*18,plastic);
        // Fixed back plate and pivot bearing
        box(P-D*15-V1*18,D*11,V1*26,W*19,plastic);
        tube(P-W*25,P+W*25,10,metal,16);
        loft(P-D*4,V1,D,W,{{-23,1,17,18},{-20,0,20,22},{14,0,20,22},{17,0,18,19}},black);
        box(P-D*20-V1*3,D*6,V1*11,W*22,metal);
        box(palm-D*30,D*18,V1*15,W*16,metal);
        box(J-D*69-V1*25,D*13,V1*10,W*20,plastic);
        for(double s:{-1.,1.}){
            V n=W*s;
            box(P+n*24,D2*15,V2*11,W*3.3,plastic);
            box(P+n*23+D2*17-V2*1.7,D2*6,V2*11,W*4.3,plastic);
            tube(P+n*27,P+n*28,10.8,plastic,16);
            for(int i=0;i<4;i++){
                V a=P+D2*((i%2-.5)*9)+V2*((i/2-.5)*10);screw(a+n*28,n,2.25);
            }
            tube(palm+n*22+D*10,palm+n*22.5+D*10,1.8,inner);
            tube(palm+n*22-D*10,palm+n*22.5-D*10,1.8,inner);
        }
        box(P+D2*19,D2*6,V2*11,W*24,plastic);
        box(P-D2*12+V2*18,D2*5,V2*3,W*24,plastic);
        cord(P,P-D*69+V1*16+W*41,palm-D*71+W*39,palm-D*40,.65,wire);
        cord(palm-D*43+W*8,palm-D*63+W*26,T-side*32,T,1.2,wire);
        V hub=(palm-D*32);
        V link=hub-T,axis=link.unit();
        V perp=side.cross(axis).unit();
        box(T+link*.46,axis*(link.len()*.56),perp*12,side*14,black);
        tube(hub-D*17,hub+D*6,18,metal,16);
        cord(T+side*11,T+D*46,hub-D*5,hub,1.6,black);
        // Shoulder, elbow and wrist have matching caps and socket head screws.
        auto joint=[&](V a){
            tube(a-side*18,a+side*18,14,black,20);
            for(double s:{1.,-1.}){
                V n=side*s;V c=a+n*18;
                tube(c-n*.4,c+n*.8,10.8,metal,16);
                tube(c+n*.8,c+n*1.4,9.7,steel,16);
                tube(c+n*1.4,c+n*3,4,black);
                for(int i=0;i<3;i++)screw(c+n*1.5+(Z*cos(2*M_PI*i/3)+side.cross(Z)*sin(2*M_PI*i/3))*7.9,n,2.6);
            }
        };
        joint(S);joint(E);joint(T);
        auto beam=[&](V a,V b){
            V u=(b-a).unit(),n=(u.cross(side)).unit();double l=(b-a).len();
            box((a+b)*.5,u*(l*.5-1),n*12,side*13,black);
            for(int i:{-1,1}){
                V c=(a+b)*.5+u*(i*(l*.5-27));
                box(c,u*22,n*14.2,side*14,black);
                box(c+side*14,u*12,n*5.6,side*.4,metal);
                for(double h:{-1.,1.}){
                    screw(c+side*14+n*10*h+u*18,side,1.65);
                    screw(c+side*14+n*10*h-u*18,side,1.65);
                    box(c+n*h*13,u*21,side*14.6,n*1.2,black);
                }
                for(int j=0;j<5;j++)box(c+side*14.5-n*(j*1.9-4),u*(j==0?8:6),n*.53,side*.12,j==0?redwire:Paint{{132,116,71}});
                V mid=(a+b)*.5+u*i*13;
                loft(mid,u,n,side,{{-12.7,0,13.2,15.5},{-11.7,0,14.5,16},{11.7,0,14.5,16},{12.7,0,13.2,15.5}},metal);
                for(double h:{-1.,1.}){
                    tube(mid+n*(13*h),mid+n*(15*h),4,black);
                    screw(mid+n*(14.5*h),n*h,2.9);
                }
                for(double k:{-1.,1.}){
                    screw(mid+side*16+n*5.7*k,side,1.7);
                    screw(mid+side*16+u*6*k,side,1.65);
                    if(k>0)tube(mid+side*16,mid+side*18,4.,bolt,10,3.7);
                }
            }
        };
        beam(S,E);beam(E,T);
        V normal=(E-S).unit().cross(side).unit();
        V root=V{113,583,0},u=Z.cross(side);
        cord(S-Z*36,S-normal*41,E-normal*22,E,2.5,wire);
        cord(S-Z*36+side*2,S-normal*44+side*2,E-normal*25,E,1.15,redwire);
        cord(E,E+(T-E)*.42-normal*20,T-side*19,T,1.55,black);
        // Fixed sheet-metal stand, servo, spindle, folded end tabs and braces
        V foot=root-X*3;
        box(foot+Z*4,X*43,Y*32,Z*3,black);
        tube(foot+Z*7,foot+Z*50,17,black,20);
        box(foot+X*12+Z*27,X*15,Y*27,Z*19,black);
        box(foot+Z*49,X*36,Y*32,Z*2.1,metal);
        box(foot-Y*29+X*16+Z*28,X*14,Y*2,Z*19,metal);
        for(double h:{-1.,1.}){
            V a=foot-Y*32+X*17+Z*28;
            screw(a+X*h*7,-Y,2.4);screw(a+Z*h*7,-Y,2.2);
        }
        tube(foot-Y*31+X*17+Z*28,foot-Y*34+X*17+Z*28,4,black);
        for(double sideSign:{-1.,1.}){
            V c=foot+X*(34*sideSign);
            box(c+Z*26,X*2.1,Y*32,Z*23,metal);
            V end=c+X*(sideSign<0?-6:26);
            box(end+Z*15,X*2,Y*32,Z*13,metal);
            for(double k:{-1.,1.}){
                V t=end+Y*k*23+Z*28;
                tube(t-X*2,t+X*2,4.1,metal,12);screw(t+X*sideSign*2,X*sideSign,1.6);
                if(sideSign>0){
                    V b=c+Y*k*23+Z*4;
                    box((t+b)*.5,(t-b)*.5,Y*2.3,V{2.,0,-2.},black);
                }
            }
        }
        box(foot+X*50+Z*4,X*12,Y*32,Z*3,black);
        tube(root+Z*50,root+Z*54,19,metal,20);
        tube(root+Z*53,root+Z*57,17,black,20);
        box(S-Z*22,Z*23,u*15,side*14,black);
        box(S-Z*36+side*15,Z*9,u*5,side*.6,metal);
        for(double sign:{-1.,1.}){
            screw(S+side*14+u*10*sign-Z*38,side,1.9);
            box(S-Z*21+side*13*sign,Z*22,u*14,side*1.8,black);
        }
        cord(S-Z*37,S-u*42,S-u*33-Z*29,S,1.7,black);
    }
};
struct View{
    V eye,forward,right,down;double f,cx,cy,k;
    V project(V p)const{
        p-=eye;double d=p.dot(forward);double x=p.dot(right)/d,y=p.dot(down)/d;
        double s=f*(1+k*(x*x+y*y));return {cx+x*s,cy+y*s,d};
    }
};
using Byte=unsigned char;
const int sw=960;
struct Render{
    Mesh mesh;
    View view;
    int w,h;
    vector<float> depth,shadow;
    vector<int> id;
    Byte* image;
    float* textures;
    Frame R,D;
    V O,H;
    V light=V{.96,-.22,.76}.unit(),lateral=Z.cross(light).unit(),vertical=lateral.cross(light);
    V lightpos(V p){
        V d=p-V{-32,550,179};return {sw/2+1.32*d.dot(lateral),sw/2+1.32*d.dot(vertical),550.-d.dot(light)};
    }
    template<bool sh> void raster(V a,V b,V c,int index){
        if(min({a.z,b.z,c.z})<15)return;
        int width=sh?sw:w,height=sh?sw:h;
        int x0=max(0,(int)ceil(min({a.x,b.x,c.x}))),x1=min(width-1,(int)floor(max({a.x,b.x,c.x})));
        int y0=max(0,(int)ceil(min({a.y,b.y,c.y}))),y1=min(height-1,(int)floor(max({a.y,b.y,c.y})));
        if(x1<x0||y1<y0)return;
        if(!sh){a.z=1./a.z;b.z=1./b.z;c.z=1./c.z;}
        V u=b-a,v=c-a;double det=u.x*v.y-u.y*v.x;if(abs(det)<1e-8)return;
        double du=v.y/det,dv=-u.y/det;
        for(int y=y0;y<=y1;y++){
            double s=(x0-a.x)*du-(y-a.y)*v.x/det,t=(x0-a.x)*dv+(y-a.y)*u.x/det;
            int i=y*width+x0;
            for(int x=x0;x<=x1;x++,s+=du,t+=dv,i++){
                if(min(s,t)<-1.e-7||s+t>1.0000001)continue;
                float z=a.z+u.z*s+v.z*t;
                if(sh)shadow[i]=min(z,shadow[i]);
                else if(z>depth[i]){depth[i]=z;id[i]=index;}
            }
        }
    }
    float tex(int i,double x,double y){return textures[i*512*512+(int(y)&511)*512+(int(x)&511)];}
    double shade(V p){
        V l=lightpos(p);int x=l.x,y=l.y;
        if(x<6||y<6||x>=sw-6||y>=sw-6)return 1.;
        auto z=&shadow[y*sw+x];double r=0.;
        for(int j:{-4,-2,0,2,4})for(int i:{-4,-2,0,2,4})r+=z[j*sw+i]<l.z-6;
        return 1-r/25;
    }
    V color(const Tri&t,V n,V p,int i){
        V e=(view.eye-p).unit();double lam=max(0.,n.dot(light));
        double direct=shade(p);
        // Diffuse light from the room softens the shadow of the robot.
        if(t.color.mat==3)direct=.29+.71*direct;
        double lit=.708+.108*n.z+.312*lam*direct+.063*direct;
        V rgb=t.color.rgb;int mat=t.color.mat;
        if(mat==1){
            V b=R.local(p-O);double u=b.x+.7*b.y;
            lit*=tex(0,1.55*u,46+.92*b.z+.28*b.x);
            if(abs(b.y)>118.5)lit*=1.+.003*min(30.,abs(b.x+64.));
        }
        if(mat==2){
            V b=D.local(p-H);lit*=tex(1,b.z*3,b.y*1.6)*(.91-.054*D.z.x);
            lit*=1.-.036*exp(-.2*abs(b.z-98));
        }
        if(mat==3){
            V b=R.local(p-O);double a=tex(2,256+2.28*b.y,256-2.28*(b.z-65));
            a*=.12+.65*abs(R.x.dot(e)); rgb=rgb*(1-a)+V{220,220,221}*a;
            lit*=.922+.00087*b.z+.045*cos(b.y*.035);
        }
        double spec=0;
        if(mat==7)lit*=.62;
        if(mat==1 && rgb.x<120){
            V b=D.local(p-H);
            lit*=.85+.14*clamp((b.z-30.)/60.,0.,1.);
        }
        if(mat==0&&rgb.x>190)lit*=.92;
        if(mat>=4&&mat<=6){
            double s=max(0.,n.dot((e+light).unit()));double m=max(0.,n.dot((e+V{-.4,-.7,.6}).unit()));
            spec=direct*pow(s,28)*74+pow(m,40)*39;
            spec+=pow(1.-abs(n.dot(e)),4)*20;
            if(mat==4){spec*=.44;lit*=.82;}
            if(mat==5){lit*=.71;spec*=1.18;
                spec+=pow(max(0.,n.dot((e+V{.15,-.93,.32}).unit())),54)*25;}
            if(mat==6)spec*=2.4;
        }
        // short range screen-space occlusion
        int x=i%w,y=i/w;double occ=0;
        if(x>=14&&x<w-14&&y>=14&&y<h-14){
            for(int s:{4,12})for(int j:{-1,1,-w,w}){
                double dz=depth[i+j*s]-depth[i]; if(dz>0.000025&&dz<.00036)occ+=.027;
            }
        }
        rgb=rgb*(lit*(1.-occ)*(1.-.21*exp(-max(0.,p.z)*.065)));return rgb+V{.94,1,1.12}*spec+V{0,1.2,4.};
    }
    void draw(bool mask){
        depth.resize(w*h);id.assign(w*h,-1);
        vector<V> normals;
        if(!mask)shadow.assign(sw*sw,2000);
        int j=0;
        for(const auto&t:mesh.tri){
            raster<false>(view.project(t.a),view.project(t.b),view.project(t.c),j++);
            if(mask)continue;
            raster<true>(lightpos(t.a),lightpos(t.b),lightpos(t.c),0);
            V n=(t.b-t.a).cross(t.c-t.a).unit();
            normals.push_back(n.dot(view.eye-t.a)<0?-n:n);
        }
        for(int i=0;i<w*h;i++){
            int k=id[i];if(k<0)continue;auto &t=mesh.tri[k];
            // Only visible wood of the opening front panel belongs to the mask.
            if(mask){image[i]=t.label==1;continue;}
            double x=(i%w-view.cx)/view.f,y=(i/w-view.cy)/view.f;
            double s=1./(1.+view.k*(x*x+y*y));
            V p=view.eye+(view.forward+(view.right*x+view.down*y)*s)*(1./depth[i]);
            V c=color(t,normals[k],p,i);
            auto out=image+i*4;out[0]=clamp(c.z,0.,255.);out[1]=clamp(c.y,0.,255.);out[2]=clamp(c.x,0.,255.);out[3]=255;
        }
    }
};
extern "C" void render(const Sample* s,const V* arm,const double* par,const View* view,int aa,int mask,Byte* out,float* tex){
    Render r;r.w=640*aa;r.h=480*aa;r.image=out;r.textures=tex;r.view=*view;
    r.R=s->axes;r.D=r.R.pitch(s->angle);r.O=s->origin;r.H=r.O+r.R*V{-4,0,137.6};
    r.mesh.cabinet(*s);r.mesh.machine(arm,par);
    r.draw(mask);
}
