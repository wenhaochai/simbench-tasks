// Flexible cord, sliding bead and prescribed rigid fingers. Units g, mm, s.
#include <algorithm>
#include <cmath>
using namespace std;
struct V {
    double x,y,z;
    V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double b) const{return {x*b,y*b,z*b};}
    V& operator+=(V b){return *this=*this+b;}
    V& operator-=(V b){return *this=*this-b;}
    double dot(V b) const{return x*b.x+y*b.y+z*b.z;}
    double sq() const{return dot(*this);}
    V limit(double d)const{double r=sq();return r>d*d ? *this*(d/sqrt(r)) : *this;}
};
struct Frame {
    V o,x,y,z;
    V local(V p)const{p-=o;return {x.dot(p),y.dot(p),z.dot(p)};}
    V rot(V u)const{return x*u.x+y*u.y+z*u.z;}
    V global(V u)const{return o+rot(u);}
};
// Implicit spring-dashpot in impulse form. For signed displacement g,
// implicit Euler gives 0 = v_new + beta*g + compliance*impulse,
// with damping coefficient k*relax. The normal impulse is unilateral.
struct Soft {
    double beta,compliance;
    Soft(double k,double relax,double dt){beta=1/(dt+relax);compliance=beta/(dt*k);}
};
struct Contact {
    int i;
    V normal,vel;
    double gap,mu;
    double load=0;
    V friction={};
    bool mid=false;
    int side=0;
    V rolling={};
    void solve(V& v, double inv, Soft law){
        V dv=v-vel;
        double vn=dv.dot(normal);
        double dl=max(-load,-(vn+gap*law.beta+load*law.compliance)/(inv+law.compliance));
        load+=dl;
        // Project the accumulated tangential impulse onto the Coulomb disk.
        V f=(friction-(dv-normal*vn)*(1/inv)).limit(load*mu);
        v+=(normal*dl+(f-friction))*inv;
        friction=f;
    }
};
// Finger in its own coordinates. Origin is the end of the gripping face,
// x points out from wrist, y towards inside, z across the pad.
bool collide(Frame f,Frame next, V p,double r,double width,double dt,Contact& c){
    V u=f.local(p);
    if(u.x>=r || u.x<-58-r || fabs(u.z)>=width+r || u.y>=r || u.y< -21-r)return false;
    double gx=u.x,gy=u.y,gz=fabs(u.z)-width,back=(-u.y+.30*u.x-4)*.957826;
    V normal={0,1,0};double gap=gy;
    if(back>gap) {gap=back;normal={.287348,-.957826,0};}
    if(gx>gap){gap=gx;normal={1,0,0};}
    if(gz>gap){gap=gz;normal={0,0,u.z>0?1.:-1.};}
    if(gap>0){
        V d={max(0.,gx),max(0.,gy),copysign(max(0.,gz),u.z)};
        if(back>0) d+=V{.287348,-.957826,0}*back;
        gap=sqrt(d.sq()); if(gap>=r)return false;
        normal=d*(1/gap);
    }
    c={0,f.rot(normal),(next.global(u)-p)*(1/dt),gap-r,0};return true;
}
constexpr int M=27,B=M,N=M+1;
struct Stretch {V dir; double bias,scale,load;};
extern "C" void run(int frames,int steps,int iterations, double* a, const Frame* finger, V* state, double* slider,int stride){
    const double dt=.1/steps;
    // The same parameter vector applies to the entire scene.
    const double ds=a[0], mk=a[1], mb=a[2], bend=a[3], damping=a[4], stretch=a[5];
    const double fric=a[6], beadmu=a[7], slide_mu=a[8], drag=a[9], gripmu=a[10];
    const double pad=a[11], width=a[12], radius=a[13];
    Soft ax(stretch,.001,dt), flex(bend,damping,dt), floor(3000000,.002,dt),fingerlaw(pad,.0015,dt),hole(1800000,.002,dt);
    double mass[N],inv[N],r[N],kb[M],cb[M],s=slider[0];
    V p[N],v[N]={};
    for(int i=0;i<N;i++){
        bool knot=i==2||i==6||i==20||i==24;
        mass[i]= i==B?mb:knot?mk:(i<=1 || i>=25?.095:.117);
        inv[i]=1/mass[i];r[i]=i==B?10.7:knot?radius:(i<=1||i>=25?5.6:3.55);
        p[i]=state[i];
    }
    for(int i=1;i<M-1;i++){
        cb[i]=flex.compliance*((i==6||i==20||i==7||i==19)?1/a[15]:1);
        kb[i]=1/(inv[i-1]+4*inv[i]+inv[i+1]+cb[i]);
    }
    Soft self(400000,.0015,dt);
    Contact repel[N*N/2];
    for(int t=0;t<(frames-1)*steps;t++,finger+=2){
        Stretch constraint[M-1];V torque[M]={},curve[M];
        Contact contacts[5*N];int n=0,ground=0;
        for(int i=0;i<N;i++){
            // Gravity, air friction and table contact. The speed scale for
            // the transition from static to kinetic friction is 20 mm/s.
            v[i].z-=9810*dt;
            v[i]=v[i]*(1-drag*dt*(i==B?.25:1));
            if(p[i].z<r[i]){
                double speed2=v[i].x*v[i].x+v[i].y*v[i].y;
                double mu=(i==B?beadmu:fric)*(a[17]+(1-a[17])*(400/(speed2+400)));
                contacts[n++]={i,{0,0,1},{},p[i].z-r[i],mu};
            }
        }
        // Check both the node spheres and interpolated sections between them.
        // Inward facing surfaces have the high friction of the gripping pad.
        ground=n;
        for(int i=0;i<N;i++){
            if((p[i]-finger[0].o).sq()>140*140)continue;
            for(int j=0;j<2;j++) if(collide(finger[j],finger[j+2],p[i],r[i],width,dt,contacts[n])){
                contacts[n].i=i; contacts[n].side=j;
                double ny=finger[j].y.dot(contacts[n].normal);
                contacts[n].mu=gripmu*(.32+.68*max(0.,ny));n++;
            }
            if(i<M-1){
                V mid=(p[i]+p[i+1])*.5;
                for(int j=0;j<2;j++) if(collide(finger[j],finger[j+2],mid,(r[i]+r[i+1])*.46,width,dt,contacts[n])){
                    contacts[n].i=i; contacts[n].side=j;contacts[n].mid=true;
                    double ny=finger[j].y.dot(contacts[n].normal);
                    contacts[n].mu=gripmu*(.32+.68*max(0.,ny));n++;
                }
            }
        }
        // Non-neighbour contacts prevent crossing when the cord folds.
        // The bead can touch distant segments too, but has a through-hole.
        int count=0;
        for(int i=0;i<M;i++){
            for(int j=i+3;j<N;j++){
                V d=p[i]-p[j]; double radius=r[i]+r[j];
                if(d.sq()>=radius*radius)continue;
                if(j==B && fabs(i-s)<3)continue;
                double length=sqrt(d.sq()+1e-12);
                repel[count]={i,d*(1/length),{},length-radius,.35};
                repel[count++].side=j;
            }
        }
        for(int i=0;i<M-1;i++){
            V d=p[i+1]-p[i]; double len=sqrt(d.sq()+1e-14);
            constraint[i]={d*(1/len),ax.beta*(len-ds),1/(inv[i]+inv[i+1]+ax.compliance),0};
            if(i>0)curve[i]=(p[i-1]+p[i+1]-p[i]*2)*flex.beta;
        }
        // Locate the cord inside the hole. Normal reaction comes from the wall
        // of the bore. A knot supplies a unilateral stop in the axial direction.
        double best=1e30;int k=int(s),ib=k;
        for(int i=max(7,k-1);i<=min(18,k+1);i++){
            V d=p[i+1]-p[i];double f=clamp((p[B]-p[i]).dot(d)/(d.sq()+1e-15),i==7?.5:0.,i==18?.5:1.);
            double dist=(p[B]-p[i]-d*f).sq(); if(dist<best){best=dist;s=i+f;ib=i;}
        }
        double b=s-ib,c=1-b;
        V axis=p[ib+1]-p[ib];axis=axis*(1/sqrt(axis.sq()+1e-15));
        V off=(p[B]-p[ib]*c-p[ib+1]*b)*hole.beta, reaction={};
        double ie=inv[B]+c*c*inv[ib]+b*b*inv[ib+1];
        // Sequential impulses. Alternate sweep directions as tension propagates
        // along the string. All constraints act on velocities before integration.
        for(int it=0;it<iterations;it++){
            // Discrete bending energy proportional to |p[i-1]-2p[i]+p[i+1]|^2.
            for(int j=1;j<M-1;j++){
                int i=it%2?M-1-j:j;
                V dl=(v[i-1]+v[i+1]-v[i]*2+curve[i]+torque[i]*cb[i])*(-kb[i]);
                torque[i]+=dl;v[i-1]+=dl*inv[i-1];v[i]-=dl*(2*inv[i]);v[i+1]+=dl*inv[i+1];
            }
            // Axial energy proportional to the squared change in segment length.
            for(int j=0;j<M-1;j++){
                int i=it%2?j:M-2-j;
                auto &u=constraint[i];
                double dl=-u.scale*((v[i+1]-v[i]).dot(u.dir)+u.bias+ax.compliance*u.load);
                u.load+=dl; v[i]-=u.dir*(dl*inv[i]);v[i+1]+=u.dir*(dl*inv[i+1]);
            }
            V vel=v[B]-v[ib]*c-v[ib+1]*b;
            V load=reaction-(vel+off+reaction*hole.compliance)*(1/(ie+hole.compliance));
            double axial=load.dot(axis); V radial=load-axis*axial;
            // Effective normal preload from rope fibres compressed inside the bore.
            double limit=slide_mu*(sqrt(radial.sq())+a[16]*dt);
            double f=clamp(reaction.dot(axis)-vel.dot(axis)/ie,-limit,limit);
            if(s<=7.5) f=max(f,axial);
            if(s>=18.5) f=min(f,axial);
            load=radial+axis*f;
            V dl=load-reaction;reaction=load;
            v[B]+=dl*inv[B];v[ib]-=dl*(c*inv[ib]);v[ib+1]-=dl*(b*inv[ib+1]);
            for(int m=0;m<count;m++){
                auto &con=repel[m];int i=con.i,j=con.side;
                double w=inv[i]+inv[j];V d=v[i]-v[j],before=d;
                con.solve(d,w,self);
                V impulse=(d-before)*(1/w);
                v[i]+=impulse*inv[i];v[j]-=impulse*inv[j];
            }
            for(int j=0;j<n;j++){
                int i=contacts[j].i;
                if(!contacts[j].mid) contacts[j].solve(v[i],inv[i],j<ground?floor:fingerlaw);
                else {
                    V mid=(v[i]+v[i+1])*.5,vold=mid;double w=.25*(inv[i]+inv[i+1]);
                    contacts[j].solve(mid,w,fingerlaw);
                    V impulse=(mid-vold)*(.5/w);v[i]+=impulse*inv[i];v[i+1]+=impulse*inv[i+1];
                }
                // Distributed friction on a finite contact patch also resists rolling
                // and spin. Apply a force couple on the adjoining cord. Limit the
                // moment by patch radius times Coulomb force.
                if(j>=ground && i>0 && i<M-1 && !contacts[j].mid){
                    auto &con=contacts[j];int side=con.side;
                    V span=p[i+1]-p[i-1];
                    V local=finger[side].local(p[i+1])-finger[side].local(p[i-1]);
                    V slip=v[i+1]-v[i-1]-(finger[side+2].rot(local)-span)*(1/dt);
                    double d2=span.sq()+.0001;slip-=span*(slip.dot(span)/d2);
                    double maxroll=con.load*con.mu*r[i]*a[14]/sqrt(d2);
                    V roll=(con.rolling-slip*(1/(inv[i-1]+inv[i+1]))).limit(maxroll);
                    V delta=roll-con.rolling;con.rolling=roll;
                    v[i-1]-=delta*inv[i-1];v[i+1]+=delta*inv[i+1];
                }
            }
        }
        for(int i=0;i<N;i++)p[i]+=v[i]*dt;
        if((t+1)%stride==0){int frame=(t+1)/stride;copy(p,p+N,state+frame*N);slider[frame]=s;}
    }
}
