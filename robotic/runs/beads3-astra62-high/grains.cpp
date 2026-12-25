#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// All lengths in the contact solver are millimetres. With unit grain mass,
// force and acceleration have the same numerical value.
struct Vector {
    float x=0, y=0, z=0;
    Vector operator+(Vector b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vector operator-(Vector b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vector operator*(float k) const { return {x*k,y*k,z*k}; }
    Vector& operator+=(Vector b) { x+=b.x; y+=b.y; z+=b.z; return *this; }
    Vector& operator-=(Vector b) { x-=b.x; y-=b.y; z-=b.z; return *this; }
    float dot(Vector b) const { return x*b.x+y*b.y+z*b.z; }
    float norm() const { return std::sqrt(dot(*this)); }
};

struct Grain {
    Vector position,velocity,force;
    float radius,roughness;
    int next=-1;
};
struct Spring { int i,j; float rest,weight; };
struct Tuft { Vector offset,velocity,reaction; };
struct Material {
    float stiffness,damping,grainFriction,floorFriction,brushStiffness,brushFriction;
    float gravity,adhesion,normalStiffness,padFriction,bristleStiffness,inverseTuftMass;
    float bristleFriction,staticRatio,slopeX,slopeY,aggregateStiffness;
    float brushRadius[2];
    float lift,roughEdge,pressureFactor,flare,gap;
};

struct Bed {
    std::vector<Grain> grains;
    std::vector<Spring> springs;
    std::vector<int> head,used;
    std::array<std::array<Tuft,13>,2> tufts;
    float cell;
    int width;
    Material mat;

    Bed(const float *data,int count,float cellSize,const Material &material)
        : grains(count),cell(cellSize),width(int(2200/cellSize)+1),mat(material) {
        head.assign(width*width,-1);
        std::vector<std::vector<int>> groups;
        for(int i=0;i<count;i++) {
            const float *d=data+6*i;
            grains[i]={{d[0],d[1],d[2]},{},{},d[3],d[4]};
            int group=int(d[5]);
            if(group>=(int)groups.size()) groups.resize(group+1);
            groups[group].push_back(i);
        }
        for(const auto &group:groups) for(int i:group) for(int j:group) {
            if(j>=i) break;
            float rest=(grains[i].position-grains[j].position).norm();
            // Only bind neighbours within a small initial aggregate.
            if(rest < 1.85f*(grains[i].radius+grains[j].radius))
                springs.push_back({i,j,rest,2.f/group.size()});
        }
    }

    int bin(float x) const { return std::clamp(int((x+1100)/cell),1,width-2); }

    void collide(Grain &a,Grain &b,float dt) {
        Vector normal=a.position-b.position;
        float d2=normal.dot(normal),diameter=a.radius+b.radius;
        if(d2>=diameter*diameter || d2<1.e-12f) return;
        float d=std::sqrt(d2);
        normal=normal*(1/d);
        Vector velocity=a.velocity-b.velocity;
        float approach=velocity.dot(normal);
        float elastic=std::max(0.f,mat.stiffness*(diameter-d)-mat.damping*approach);
        Vector tangent=velocity-normal*approach;
        float shear=std::min(.5f/dt,mat.grainFriction*(elastic+mat.adhesion)/(tangent.norm()+1.e-7f));
        Vector force=normal*(elastic-mat.adhesion)-tangent*shear;
        a.force+=force;
        b.force-=force;
    }

    void internalForces(float dt) {
        for(int pos:used) head[pos]=-1;
        used.clear();
        for(int i=0;i<(int)grains.size();i++) {
            Grain &a=grains[i];
            a.force={mat.gravity*mat.slopeX,mat.gravity*mat.slopeY,-mat.gravity};
            int gx=bin(a.position.x),gy=bin(a.position.y);
            for(int y=gy-1;y<=gy+1;y++) for(int x=gx-1;x<=gx+1;x++)
                for(int j=head[y*width+x];j!=-1;j=grains[j].next) collide(a,grains[j],dt);
            int pos=gy*width+gx;
            if(head[pos]<0) used.push_back(pos);
            a.next=head[pos]; head[pos]=i;
        }
        for(const Spring &s:springs) {
            Grain &a=grains[s.i],&b=grains[s.j];
            Vector delta=b.position-a.position;
            float d=std::sqrt(delta.dot(delta)+1.e-8f);
            float rate=(b.velocity-a.velocity).dot(delta)/d;
            Vector force=delta*(s.weight*(mat.aggregateStiffness*(d-s.rest)+mat.damping*rate)/d);
            a.force+=force; b.force-=force;
        }
    }

    void brushContact(int arm,const Vector *brush,const Vector *rate,float dt) {
        auto &nodes=tufts[arm];
        if(std::min(brush[0].z,brush[1].z)>85) {
            nodes={};
            return;
        }
        for(auto &node:nodes) node.reaction={};
        Vector span=brush[1]-brush[0],vspan=rate[1]-rate[0];
        float span2=std::max(.01f,span.x*span.x+span.y*span.y);
        float radius=mat.brushRadius[arm];
        float xmin=brush[0].x,xmax=xmin,ymin=brush[0].y,ymax=ymin;
        for(int j=1;j<4;j++) {
            xmin=std::min(xmin,brush[j].x); xmax=std::max(xmax,brush[j].x);
            ymin=std::min(ymin,brush[j].y); ymax=std::max(ymax,brush[j].y);
        }
        for(Grain &a:grains) {
            Vector p=a.position;
            if(p.x<xmin-radius-30 || p.x>xmax+radius+30 || p.y<ymin-radius-30 || p.y>ymax+radius+30) continue;
            float u=std::clamp(((p.x-brush[0].x)*span.x+(p.y-brush[0].y)*span.y)/span2,0.f,1.f);
            float tip=brush[0].z+u*span.z,root=brush[2].z+u*(brush[3].z-brush[2].z);
            if(p.z+a.radius<tip || p.z-a.radius>root+25) continue;
            float supported=std::max(0.f,tip);
            float h=std::clamp((p.z-supported)/std::max(8.f,root-supported),0.f,1.f);
            Vector left=brush[0]+(brush[2]-brush[0])*h;
            Vector right=brush[1]+(brush[3]-brush[1])*h;
            Vector edge=right-left;
            u=std::clamp(((p.x-left.x)*edge.x+(p.y-left.y)*edge.y)/std::max(.01f,edge.x*edge.x+edge.y*edge.y),0.f,1.f);
            // The free edge consists of finite, rounded tufts. Material can
            // flow sideways between their ends. Above the tips they overlap.
            float phase=12*u, nearest=std::round(phase);
            float halfWidth=.5f-mat.gap*(1-h);
            u=(nearest+std::clamp(phase-nearest,-halfWidth,halfWidth))/12.f;
            int j=std::min(int(12*u),11);
            float frac=12*u-j,wa=(1-frac)*(1-h),wb=frac*(1-h);
            Vector contact=left+edge*u+nodes[j].offset*wa+nodes[j+1].offset*wb;
            Vector normal={p.x-contact.x,p.y-contact.y,0};
            float distance=normal.norm(),reach=radius+a.radius+mat.flare*std::clamp(-tip,0.f,32.f);
            if(distance>=reach) continue;
            normal=normal*(1/std::max(distance,1.e-6f));
            Vector relative=a.velocity-(rate[0]+vspan*u+nodes[j].velocity*wa+nodes[j+1].velocity*wb);
            relative.z=0;
            // Variation in local fibre length along the edge of the brush.
            float variation=mat.roughEdge*(.42f*std::sin(u*43.f+arm)+.33f*std::sin(u*117.f+1.f)+.25f*std::sin(u*232.f));
            float penetration=p.z+a.radius-tip-variation;
            if(penetration<=0) continue;
            float load=std::clamp(penetration/a.radius,0.f,1.f);
            float repulsion=std::max(0.f,mat.brushStiffness*(reach-distance)-mat.damping*relative.dot(normal))*load;
            Vector tangent={-normal.y,normal.x,0};
            float side=std::clamp(-mat.damping*relative.dot(tangent),-mat.brushFriction*repulsion,mat.brushFriction*repulsion);
            float pressure=mat.normalStiffness*std::clamp(penetration,0.f,20.f)*std::min(1.f,(reach-distance)/a.radius);
            float drag=std::min(.75f/dt,mat.padFriction*pressure/std::sqrt(relative.dot(relative)+.01f));
            Vector inclination=brush[2]+(brush[3]-brush[2])*u-(brush[0]+span*u);
            float slope=std::clamp(-inclination.dot(normal)/std::max(12.f,root-supported),-.9f,.9f);
            Vector force=normal*repulsion+tangent*side-relative*drag;
            force.z=mat.lift*repulsion*slope;
            a.force+=force; a.force.z-=pressure*mat.pressureFactor;
            force.z=0;
            nodes[j].reaction-=force*wa;
            nodes[j+1].reaction-=force*wb;
        }
        // Lateral compliance of cantilevers supported by the deck.
        for(int j=0;j<13;j++) {
            Tuft &a=nodes[j]; float u=j/12.f;
            float freeHeight=brush[0].z+u*span.z;
            Vector accel=a.reaction*mat.inverseTuftMass-a.offset*mat.bristleStiffness-a.velocity*(1.7f*std::sqrt(mat.bristleStiffness));
            a.velocity+=accel*dt;
            Vector slip=rate[0]+vspan*u+a.velocity; slip.z=0;
            float friction=dt*mat.bristleFriction*mat.bristleStiffness*std::max(0.f,-freeHeight);
            a.velocity-=slip*std::min(1.f,friction/(slip.norm()+1.e-8f));
            a.offset+=a.velocity*dt;
        }
    }

    void step(float dt,const Vector *brush,const Vector *velocity) {
        internalForces(dt);
        for(int arm=0;arm<2;arm++) brushContact(arm,brush+4*arm,velocity+4*arm,dt);
        for(Grain &a:grains) {
            float speed2=a.velocity.x*a.velocity.x+a.velocity.y*a.velocity.y;
            a.velocity+=a.force*dt;
            float support=std::max(0.f,(a.radius-a.position.z)/dt-a.velocity.z);
            a.velocity.z+=support;
            float mu=mat.floorFriction*a.roughness*(1+(mat.staticRatio-1)/(1+speed2/25));
            float slip=std::sqrt(a.velocity.x*a.velocity.x+a.velocity.y*a.velocity.y+1.e-12f);
            float keep=1-std::min(1.f,support*mu/slip);
            a.velocity.x*=keep; a.velocity.y*=keep;
            a.position+=a.velocity*dt;
        }
    }
};

extern "C" void* newpack(const float *data,int count,float cell,const Material *material) {
    return new Bed(data,count,cell,*material);
}
extern "C" void delpack(void *bed) { delete (Bed*)bed; }
extern "C" void runpack(void *handle,float time,int steps,const Vector *start,const Vector *end,Vector *xyz) {
    Bed &bed=*(Bed*)handle;
    Vector brush[8],rate[8];
    for(int j=0;j<8;j++) rate[j]=(end[j]-start[j])*(1/time);
    for(int k=0;k<steps;k++) {
        float t=float(k+1)/steps;
        for(int j=0;j<8;j++) brush[j]=start[j]+(end[j]-start[j])*t;
        bed.step(time/steps,brush,rate);
    }
    for(int i=0;i<(int)bed.grains.size();i++) xyz[i]=bed.grains[i].position;
}
extern "C" void bent_tips(void *handle,float *out) {
    const Bed &bed=*(Bed*)handle;
    for(int arm=0;arm<2;arm++) for(int j=0;j<13;j++) {
        const Vector &v=bed.tufts[arm][j].offset; int i=2*(arm*13+j);
        out[i]=v.x; out[i+1]=v.y;
    }
}
