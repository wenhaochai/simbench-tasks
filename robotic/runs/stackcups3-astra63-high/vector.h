#pragma once
#include <algorithm>
#include <cmath>
using std::max;using std::min;using std::sqrt;
struct V {
 double x=0,y=0,z=0;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator-()const{return {-x,-y,-z};}
 V operator*(double s)const{return {x*s,y*s,z*s};}
 V operator/(double s)const{return *this*(1/s);}
 double dot(V a)const{return x*a.x+y*a.y+z*a.z;}
 V cross(V a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
 double norm2()const{return dot(*this);}
 double norm()const{return sqrt(norm2());}
 V unit()const{return *this/max(1.e-16,norm());}
};
struct Axes {
 V x{1,0,0},y{0,1,0},z{0,0,1};
 V global(V v)const{return x*v.x+y*v.y+z*v.z;}
 V local(V v)const{return {x.dot(v),y.dot(v),z.dot(v)};}
 void rotate(V d){
   // second order incremental rotation, then reorthogonalize
   z=(z+d.cross(z+d.cross(z)*.5)).unit();
   y=z.cross(x+d.cross(x+d.cross(x)*.5)).unit();x=y.cross(z);
 }
};
