#pragma once
#include <algorithm>
#include <cmath>
struct V {
    double x,y,z;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator-() const {return {-x,-y,-z};}
    V operator*(double k) const {return {x*k,y*k,z*k};}
    V operator/(double k) const {return *this*(1/k);}
    void operator+=(V b){*this=*this+b;}
    V mul(V b) const {return {x*b.x,y*b.y,z*b.z};}
    double dot(V b) const {return x*b.x+y*b.y+z*b.z;}
    double sq() const {return dot(*this);}
    double len() const {return sqrt(sq());}
    V unit() const {return *this/(len()+1.e-30);}
    V cross(V b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct R { // columns
    V x,y,z;
    V operator*(V a) const {return x*a.x+y*a.y+z*a.z;}
    V inv(V a) const {return {x.dot(a),y.dot(a),z.dot(a)};}
    R operator*(R a) const {return {*this*a.x,*this*a.y,*this*a.z};}
    R inv(R a) const {return {inv(a.x),inv(a.y),inv(a.z)};}
    R rotate(V u) const {
        // incremental rotation to third order, re-orthogonalized
        auto turn=[&](V a){V b=u.cross(a);return a+b*(1-u.sq()/6)+u.cross(b)*.5;};
        V X=turn(x).unit(),Z=X.cross(turn(y)).unit();return {X,Z.cross(X),Z};
    }
};
struct Pose {V p; R r;};
inline double clip(double x,double l,double h){return std::max(l,std::min(h,x));}
