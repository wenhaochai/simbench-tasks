#include "vector.h"
#include <vector>
#include <array>
#include <initializer_list>
#include <cstdint>
using std::vector;
constexpr double PI=3.141592653589793;
constexpr V X{1,0,0},Y{0,1,0},Z{0,0,1};
struct Frame {V p;Axes axes;V at(V a)const{return p+axes.global(a);}};
struct State {
 Frame cups[3],hand;
 V elbow,wrist,shoulderAxis,wristAxis;
 double gap,offsetX,offsetY,tip,height,rim,top,com,mount,width,lining;
};
struct View {V pos;Axes axes;double fx,fy,cx,cy,k;};
// Colors in BGR order. spec is the strength of the overhead reflection.
struct Finish {V albedo;double spec,gloss;};
constexpr Finish black{{21,19,15},24,17}, coal{{15,14,11},12,18}, rubber{{17,16,15},4,9}, caseMat{{26,24,21},20,22},rimMat{{34,31,28},25,55},
 steel{{147,140,139},110,32},alloy{{161,152,147},50,32},boltMat{{145,143,142},115,38},cord{{32,31,29},14,25},sticker{{202,198,189},20,6},led{{45,228,74},30,10};
constexpr Finish plastic{{170,169,164},7,12},edge{{209,207,201},9,17},inner{{195,194,189},7,14},base{{216,213,208},7,13};
struct Screen {double x,y,z;V rgb;};

struct Render {
 const State &s;const View &cam;int W,H,ss;
 uint8_t *mask,*rgb;float *depth;
 bool draw,novel;int id=0;int row0=0,row1;
 Frame f{};
 V light=V{.25,.32,.92}.unit();
 Render(const State& state,const View& view,int factor,uint8_t *m,uint8_t *col,float* d,bool other):s(state),cam(view),W(640*factor),H(480*factor),ss(factor),mask(m),rgb(col),depth(d),draw(col),novel(other),row1(H){}
 V shade(V p,V n,Finish mat){
  V v=(cam.pos-p).unit();double up=n.z,diff=n.dot(light);
  double shiny=pow(max(0.,n.dot((light+v).unit())),mat.gloss);
  if(id){
   // Broad reflections along the translucent sides. Local occlusion from
   // neighboring plastic, the table and the wrist dims the diffuse light.
   V q=s.hand.axes.local(p-s.hand.p);
   double h=(p-s.cups[id-1].p).dot(s.cups[id-1].axes.z)+s.com;
   double wall=std::clamp((s.height-h)/12.,0.,1.);
   double lum=.922+.047*diff+.070*n.y-.051*n.x;
   if(novel)lum+=.028+.034*diff;
   double ambientOcclusion=exp(-.000060*((q.x+18)*(q.x+18)+q.y*q.y)-.000030*(q.z-109)*(q.z-109));
   lum-=(.060+.074*max(0.,up))*ambientOcclusion;
   lum+=.038*wall+.024*sin(h*.069);
   lum-=.048*exp(-max(0.,p.z+14)/15);
   lum-=(.233+.025*max(0.,up))*exp(-.00052*((q.x+7)*(q.x+7)+q.y*q.y)-.00020*(q.z-103)*(q.z-103));
   for(int k=0;k<3;k++)if(k+1!=id){
    V delta=s.cups[k].p-p;
    double towards=max(0.,n.dot(delta));
    lum-=.16*min(1.,towards/40)*exp(-delta.norm2()*.00017);
    V toRim=delta-s.cups[k].axes.z*(s.com-3.);
    lum-=.074*exp(-toRim.norm2()*.00038)*max(0.,up);
   }
   double rim=pow(1-std::clamp(n.dot(v),0.,1.),3);
   V warm=V{-11,0,13}*max(0.,-n.y)*std::clamp((p.y-30.)/150.,0.,1.);
   if(mat.albedo.x==plastic.albedo.x){
    // Soft transmission along the wall and reflection off the dark tape.
    double backdrop=std::clamp((p.x-355.)/95.,0.,1.)*exp(-p.y*p.y*.000022);
    lum+=.038+.062*ambientOcclusion-.113*backdrop;
    if(p.z>95)lum+=.034*std::clamp((p.z-95.)/40.,0.,1.);
   }
   return mat.albedo*lum+warm+V{1,1,1}*(mat.spec*shiny+12*rim);
  }
  double lum=.83+.14*up+.25*max(0.,diff)+.08*n.x-.05*n.y;
  V reflection=n*(2*n.dot(v))-v;
  double edgeLight=pow(1-std::clamp(n.dot(v),0.,1.),4);
  double shine=.85*shiny+.46*pow(max(0.,n.dot((V{-.54,-.7,.45}+v).unit())),mat.gloss);
  shine+=.33*edgeLight+.56*pow(max(0.,reflection.dot(V{-.33,.87,.36}.unit())),8);
  if(mat.albedo.x>80){
   lum-=.11;
   shine+=.43*pow(max(.0,reflection.z),16);
   if(mat.albedo.x==alloy.albedo.x){
    double z=s.hand.axes.z.dot(p-s.hand.p)-s.mount;
    lum*=1.-.19*tanh((z-23)*.2);
   }
  }else if(novel){
   lum+=.14;
   shine+=.83*max(0.,reflection.z)+.15*max(0.,-reflection.x);
  }
  return mat.albedo*lum+V{1.07,1.04,1}*(shine*mat.spec);
 }
 Screen vertex(V pos,V normal,Finish mat){
  V p=f.at(pos),t=cam.axes.local(p-cam.pos);
  double d=1/max(t.z,30.),u=t.x*d,v=t.y*d,r=1+cam.k*min(3.,u*u+v*v);
  return {ss*(cam.cx+.5+cam.fx*u*r)-.5,ss*(cam.cy+.5+cam.fy*v*r)-.5,d,draw?shade(p,f.axes.global(normal),mat):V{}};
 }
 void tri(Screen a,Screen b,Screen c){
  int l=max(0,(int)ceil(min(a.x,min(b.x,c.x)))),r=min(W-1,(int)floor(max(a.x,max(b.x,c.x))));
  if(l>r)return;
  int t=max(row0,(int)ceil(min(a.y,min(b.y,c.y)))),bt=min(row1-1,(int)floor(max(a.y,max(b.y,c.y))));
  if(t>bt)return;
  double bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y,den=bx*cy-by*cx;
  if(fabs(den)<1e-8)return;
  double dx=cy/den,dy=-cx/den,ex=-by/den,ey=bx/den;
  for(int j=t;j<=bt;j++){
   double u=(l-a.x)*dx+(j-a.y)*dy,v=(l-a.x)*ex+(j-a.y)*ey;
   for(int i=j*W+l;i<=j*W+r;i++,u+=dx,v+=ex){
    if(u<-.000001||v<-.000001||u+v>1.000001)continue;
    double z=a.z+(b.z-a.z)*u+(c.z-a.z)*v;
    if(z<=depth[i])continue;
    depth[i]=z;mask[i]=id;
    if(draw){V col=a.rgb+(b.rgb-a.rgb)*u+(c.rgb-a.rgb)*v;
      rgb[i*3]=(uint8_t)min(255.,col.x);rgb[i*3+1]=(uint8_t)min(255.,col.y);rgb[i*3+2]=(uint8_t)min(255.,col.z);}
   }
  }
 }
 void quad(Screen a,Screen b,Screen c,Screen d){tri(a,b,c);tri(c,d,a);}
 void face(V a,V b,V c,V d,V n,Finish m){quad(vertex(a,n,m),vertex(b,n,m),vertex(c,n,m),vertex(d,n,m));}
 void box(V p,V a,V b,V c,Finish mat){
  for(int k=0;k<3;k++){
   for(double h:{1.,-1.}){V q=p+a*h;face(q-b-c,q+b-c,q+b+c,q-b+c,a.unit()*h,mat);}
   V v=a;a=b;b=c;c=v;
  }
 }
 void block(V p,double w,double d,double h,Finish mat=black){box(p,X*(w*.5),Y*(d*.5),Z*(h*.5),mat);}
 // Surface between two coaxial circles. A reversed profile gives the inside wall.
 void taper(V a,V axis,double h,double ra,double rb,Finish mat,int n=32){
  V u=axis.cross(fabs(axis.x)>.95?Y:X).unit(),v=axis.cross(u);
  double len=sqrt(h*h+(ra-rb)*(ra-rb));
  if(len<1.e-6)return;
  V normal=axis*((ra-rb)/len);Screen x{},y{};
  for(int k=0;k<=n;k++){
   double t=k*(2*PI/n);V dir=u*cos(t)+v*sin(t),nm=dir*(h/len)+normal;
   Screen w=vertex(a+dir*ra,nm,mat),z=vertex(a+axis*h+dir*rb,nm,mat);
   if(k)quad(x,y,z,w);
   x=w;y=z;
  }
 }
 void cyl(V a,V b,double r,Finish mat=black,double bevel=0,int n=28){
  V d=b-a;double h=d.norm();d=d.unit();bevel=min(bevel,h*.45);
  taper(a,d,0,0,r-bevel,mat,n);
  if(bevel)taper(a,d,bevel,r-bevel,r,mat,n);
  taper(a+d*bevel,d,h-2*bevel,r,r,mat,n);
  if(bevel)taper(b-d*bevel,d,bevel,r,r-bevel,mat,n);
  taper(b,d,0,r-bevel,0,mat,n);
 }
 void cable(std::initializer_list<V> points,double r,Finish mat){
  vector<V> path(points);path.insert(path.begin(),path.front());path.push_back(path.back());
  const int n=9;Screen prev[n];V perp{};
  for(int k=1;k+2<(int)path.size();k++){
   V a=path[k-1],b=path[k],c=path[k+1],d=path[k+2];
   V m=(c-a)*.5,l=(d-b)*.5;
   for(int i=k==1?0:1;i<=6;i++){
    double t=i/6.; V p=b+(m+((c-b)*3-m*2-l+((b-c)*2+m+l)*t)*t)*t;
    V axis=(m+((c-b)*6-m*4-l*2+((b-c)*6+m*3+l*3)*t)*t).unit();
    bool start=k==1&&i==0;
    perp=start?axis.cross(X).unit():(perp-axis*axis.dot(perp)).unit();
    V v=axis.cross(perp);Screen cur[n];
    for(int j=0;j<n;j++){V norm=perp*cos(j*2*PI/n)+v*sin(j*2*PI/n);cur[j]=vertex(p+norm*r,norm,mat);}
    if(!start)for(int j=0;j<n;j++)quad(cur[j],prev[j],prev[(j+1)%n],cur[(j+1)%n]);
    for(int j=0;j<n;j++)prev[j]=cur[j];
   }
  }
 }
 void cup(int index){
  id=index+1;f=s.cups[index];f.p=f.p-f.axes.z*s.com;
  double h=s.height,r=s.rim,w=s.top;int n=88;
  auto ring=[&](double a,double b,double x,double y,Finish m){taper(Z*a,Z,b-a,x,y,m,n);};
  ring(0,.65,r-1.4,r-.25,edge);ring(.65,1.8,r-.25,r,edge);
  ring(1.8,2.9,r,r-.5,edge);ring(2.9,3.5,r-.5,r-2.45,edge);
  int levels=draw?9:1;
  for(int k=0;k<levels;k++){
   double dh= (h-4.15)/levels,dr=(w-r+2.45)/levels;
   ring(3.5+k*dh,3.5+(k+1)*dh,r-2.45+k*dr,r-2.45+(k+1)*dr,plastic);
  }
  ring(h-.65,h,w,w-.35,edge);ring(h,h,w-.35,w-1.04,edge);
  ring(h,h-5.4,w-1.04,w-1.77,inner);
  ring(h-5.4,h-6.35,w-1.77,w-2.45,edge);
  ring(h-6.35,h-6.95,w-2.45,w-5.25,base);
  int rings=draw?6:1;
  for(int i=0;i<rings;i++)ring(h-6.95,h-6.95,(w-5.25)*(rings-i)/rings,(w-5.25)*(rings-1-i)/rings,base);
  ring(h-7.6,h-7.6,0,w-1.,inner);
  ring(h-7.6,0,w-1.,r-3.4,inner);ring(0,0,r-3.4,r-1.4,edge);
  id=0;f={};
 }
 void finger(int sign){
  double y=s.offsetY+sign*max(0.,s.gap*.5-s.lining),x=s.offsetX;
  double tip=s.tip;
  auto point=[&](double h,double off){return V{x,y+off*sign,h};};
  block(point(72,10),21,18,23,black);
  block(point(81,10),24,20,8,coal);
  V top=point(85,0);double a=s.width;
  V prev=top;
  for(auto p:{point(85,22),point(92,22),point(98,17),point(106,12),point(117,8.7),point(tip-3,6.5),point(tip,5.6),point(tip,.3),point(85,0)}){
   V n=(p-prev).cross(X).unit()*sign;
   face(prev-X*a,p-X*a,p+X*a,prev+X*a,n,black);
   for(double dir:{-1.,1.}){V shift=X*(dir*a);face(prev+shift,p+shift,top+shift,top+shift,X*dir,black);}
   prev=p;
  }
  block(point((tip+96)*.5,.4),2*a-.5,.8,tip-96,rubber);
  if(draw)for(int i:{-1,1}){
   V p=point(77,10)+X*(10.*i);cyl(p,p+X*i*1.4,3.5,boltMat,.6,16);cyl(p+X*i*1.4,p+X*i*1.5,1.8,black,0,6);
  }
 }
 void sensor(){
  // Wrist bracket and depth camera
  for(double side:{-1.,1.})block({-49,-6+side*21,20},61,3,18,black);
  block({-50,-6,13},61,44,4,caseMat);
  block({-78,-27,12.5},26,80,4,caseMat);
  block({-86,-31,12.5},17,65,4,caseMat);
  for(double y:{-60.,3.})cyl({-84,y,10.5},{-84,y,14.5},10.5,caseMat,.8);
  // silver housing with semicircular ends
  V center{-80,-30,23};
  block(center,19,66,17,alloy);
  for(double side:{-1.,1.}){
   V a=center+Y*(33*side);cyl(a-Z*8.5,a+Z*8.5,9.5,alloy,2.3);
   block(center+X*(9.25*side),1.4,66,12,alloy);
  }
  block(center+Z*8.5,16,69,1,coal);
  for(double y:{-58.,-26.,-5.}){
   cyl({-80,y,32},{-80,y,33},5.3,rimMat,.5);
   cyl({-80,y,33},{-80,y,33.2},4.,coal);
  }
  for(double y:{-59.5,-14.6}){
   V p{-84.2,y,10.4};cyl(p+Z,p-Z,7.1,boltMat,.55);
   if(draw){cyl(p-Z,p-Z*1.42,5.95,steel,.2);cyl(p-Z*1.42,p-Z*2.25,3.25,alloy,.3);cyl(p-Z*2.25,p-Z*2.4,1.62,boltMat,0,6);}
  }
  if(draw)for(int i=0;i<19;i++)cyl({-90.0,-60+i*3.3,27},{-90.25,-60+i*3.3,27},.95,caseMat,0,8);
  block({-78,-82,22},8,20,9,cord);cyl({-78,-88,22},{-78,-98,22},4,cord,1);
 }
 void gripper(){
  f=s.hand;f.p=f.p+f.axes.z*s.mount;V o{0,-6,0};
  auto tube=[&](double a,double b,double r,Finish m){cyl(o+Z*a,o+Z*b,r,m,1.3,40);};
  tube(-86,-28,29.,black);tube(-40,-2,27.5,coal);tube(-24,-2,28.,black);
  tube(-24,-8,28.3,sticker);tube(-9,6,28.5,black);tube(6,14,26.5,coal);
  if(draw){
   for(int j=0;j<31;j++){
    double t=j*2.4;V radial{cos(t),sin(t),0};V a=o+radial*28.4-Z*(10+(j*47)%10);
    cyl(a,a+radial*.14,.55+(j%3)*.2,rimMat,0,6);
   }
   V p=o+V{-28,5,-33};cyl(p,p-X*2,1.1,led);
   cyl(o-X*26-Z*52,o-X*29-Z*52,4,rimMat,1);cyl(o-X*29-Z*52,o-X*29.3-Z*52,2.8,coal);
  }
  block(o+Z*33,46,59,40,black);block(o+Z*51,32,68,30,coal);
  block(o+Z*57,18,161,12,black);
  for(double side:{-1.,1.}){
   block(o+Y*(79*side)+Z*54,21,5,21,black);
   V a1=o+Y*(27*side)+Z*31,b1=o+Y*(80*side)+Z*45;
   face(a1,b1,b1+Z*14,a1+Z*26,X,black);
   face(a1-X*9,b1-X*9,b1+Z*13-X*9,a1+Z*26-X*9,-X,coal);
   cyl(o+Y*(31*side)+Z*49-X*10,o+Y*(78*side)+Z*49-X*10,3.3,caseMat);
   for(double b:{-1.,1.}){
    V a=o+Y*(27*side)+Z*31+X*b*10,end=o+Y*(81*side)+Z*45+X*b*10;
    V normal=X.cross(end-a).unit();box((a+end)*.5,(end-a)*.5,X*1.7,normal*2.,black);
   }
  }
  Frame mount=f;f=s.hand;for(int sign:{-1,1})finger(sign);f=mount;
  sensor();
  cable({{0,-29,9},{7,-47,-7},{24,-67,5},{23,-85,-8},{21,-83,-25},{13,-70,-40},{5,-49,-38},{3,-29,-41}},2.7,cord);
  V lead=f.axes.local(s.wrist+(s.elbow-s.wrist)*.53-f.p);
  cable({{-78,-96,22},{-71,-115,14},{-45,-138,-9},{-9,-150,-35},{21,-128,-78},{45,-86,-116},lead+V{9,-37,-9},lead},2.2,cord);
  f={};
 }
 void robot(){
  V e=s.elbow,w=s.wrist,sh{0,0,123},a=s.shoulderAxis,b=s.wristAxis;
  V upper=(e-sh).unit(),lower=(w-e).unit();
  if(novel){
   block({-55,0,-10},193,267,19,black);
   for(double x:{-141.,32.})for(double y:{-121.,-71.,71.,121.}){
    cyl({x,y,-.6},{x,y,0},5,coal);cyl({x,y,0},{x,y,2},3.4,steel,.8);
   }
   cyl({0,0,0},{0,0,16},58,coal,2);cyl({0,0,16},{0,0,60},50,black,5);
   cyl({0,0,60},{0,0,63},48,rimMat);cyl({0,0,63},sh,43,black,6);
  }
  auto joint=[&](V p,V axis,double r,double h){
    cyl(p-axis*h,p+axis*h,r,black,3,40);
    for(double t:{-1.,1.}){
     V q=axis*t;cyl(p+q*h,p+q*(h+2),r*.91,coal,1);
     cyl(p+q*(h+2),p+q*(h+4),r*.81,caseMat,1);
     if(draw){cyl(p+q*(h+4),p+q*(h+4.6),r*.7,black,.3);
      V u=q.cross(Z).unit(),v=q.cross(u);
      for(int j=0;j<6;j++){V d=p+q*(h+4)+(u*cos(j*PI/3)+v*sin(j*PI/3))*(r*.759);cyl(d,d+q*.3,1.25,steel,0,9);}
     }
    }
  };
  joint(sh,a,46,48);joint(e,a,38,41);
  cyl(sh+a*29,e+a*29,30,black,6);
  cyl(sh+a*29+upper*48,e+a*29-upper*40,31,caseMat,5);
  cyl(sh+a*29+upper*66,e+a*29-upper*56,31.3,black,1.6);
  for(double h:{58.,223.}){
   V c=sh+a*29+upper*h;
   cyl(c,c+upper*2,31.35,rimMat,.6);
  }
  cyl(e-lower*2,w-lower*28,30,black,7);
  cyl(e+lower*31,e+lower*55,36,black,3);
  cyl(e+lower*55,e+lower*58,33,rimMat);
  cyl(e+lower*58,e+lower*136,34,black,3);
  cyl(e+lower*136,e+lower*145,31,coal,2);
  if(draw){
   cyl(e+lower*68,e+lower*70,34.25,rimMat,.6);
   cyl(e+lower*142,e+lower*145,32,caseMat,.8);
   cyl(w-lower*46,w-lower*40,31,caseMat,1.2);
   V stripe=lower.cross(a).unit();
   for(double side:{-1.,1.}){
    V norm=a*side,location=e+lower*92+norm*33.7;
    box(location,lower*17,stripe*6,norm*.42,coal);
    box(location+norm*.5,lower*14,stripe*4,norm*.2,rimMat);
    for(int j=0;j<6;j++)box(location+norm*.8+lower*(j*4-10),lower*.6,stripe*3,norm*.1,caseMat);
   }
  }
  joint(w,b,30.5,32);
  if(draw){
   V o=w-lower*52; V normal=lower.cross(b).unit();if(normal.z<0)normal=-normal;
   box(o+normal*27,normal*5,b*25,lower*8,coal);
   for(double side:{-1.,1.}){
    V t=o+normal*31+b*(12*side);cyl(t,t+normal*2,2.6,boltMat,.5);cyl(t+normal*2,t+normal*2.5,1.3,coal,0,6);
   }
   V mark=w+normal*30.6+b*17;cyl(mark,mark+normal,1.45,led);
  }
  gripper();
 }
};
// A rolling shutter exposes each strip at a slightly different instant.
extern "C" void render(State *state,View *view,int scale,uint8_t* mask,uint8_t* color,float* depth,int novel,int strips){
 for(int k=0;k<strips;k++){
  Render renderer(state[k],*view,scale,mask,color,depth,novel);
  renderer.row0=k*renderer.H/strips;
  renderer.row1=(k+1)*renderer.H/strips;
  for(int i=0;i<3;i++)renderer.cup(i);
  renderer.robot();
 }
}
