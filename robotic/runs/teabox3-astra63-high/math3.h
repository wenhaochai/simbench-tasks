#pragma once
#include <cmath>
#include <algorithm>
using namespace std;
struct V{
    double x=0,y=0,z=0;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator-()const{return {-x,-y,-z};}
    V operator*(double k)const{return {x*k,y*k,z*k};}
    V& operator+=(V b){return *this=*this+b;}
    V& operator-=(V b){return *this=*this-b;}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double len()const{return sqrt(dot(*this));}
    V unit()const{return *this*(1./max(1e-10,len()));}
    V limit(double k)const{return dot(*this)>k*k?unit()*k:*this;}
};
V X{1},Y{0,1},Z{0,0,1};
struct Frame{
    V x,y,z;
    V operator*(V b)const{return x*b.x+y*b.y+z*b.z;}
    V local(V b)const{return {x.dot(b),y.dot(b),z.dot(b)};}
    Frame pitch(double a){double c=cos(a),s=sin(a);return{x*c-z*s,y,z*c+x*s};}
    void step(V w){x=(x+w.cross(x)).unit(); z=x.cross(y+w.cross(y)).unit();y=z.cross(x);}
};
struct Sample{V origin;Frame axes;double angle; V tab[2],force; double pinch;};

