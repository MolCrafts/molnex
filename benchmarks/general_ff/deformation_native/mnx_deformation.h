// Optional graph-only intramolecular deformation contribution to lab-frame dipoles.
// LAMMPS AMOEBA, real units. No weights, electronic labels or reference coordinates.
#ifndef MNX_DEFORMATION_H
#define MNX_DEFORMATION_H

#include "mnx_frame.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace mnx_deform {
using mnx_frame::V;
using mnx_frame::cross;
using mnx_frame::dot;
using mnx_frame::operator+;
using mnx_frame::operator-;
using mnx_frame::operator*;
using mnx_frame::transverse;
using mnx_frame::unit;
using mnx_frame::vector;

// The original component switch is an int. 0 disables it, 1 is stock.
constexpr int WithResponse=2;
enum Column { Version, Id, Molecule, Degree, Q, Stretch, Bend, Tilt, Plane, Third,
              Remote, Offset, Neighbor, Length=Neighbor+6, Cosine=Length+6, Columns=Cosine+15 };

struct Site {
  int n = 0;
  std::array<int,6> ref{};
  std::array<double,Columns> row{};
  V delta{}, old{};
};

struct Pair {
  int i,j;
  double left,right;
};

struct Soft {
  double value,derivative;
  Soft(double x, double width) {
    double s = 1.0/std::sqrt(1.0+(x/width)*(x/width));
    value = s*x;
    derivative = s*s*s;
  }
};

struct Response {
  std::vector<Site> sites;
  std::vector<Pair> field;
  bool active() const { return !sites.empty(); }

  // Use global tags, never a local sort index from the exporting process.
  template<class Atoms>
  bool read(Atoms *atom, double ***data, double **p) {
    const int n = atom->nlocal;
    if (n==0 || !atom->molecule || !atom->nspecial || !atom->special || !data) return false;
    sites.resize(n);
    std::vector<int> local(n+1,-1), size(n+1,0);
    for (int i=0; i<n; ++i) {
      if (atom->tag[i]<1 || atom->tag[i]>n || atom->molecule[i]<1 || atom->molecule[i]>n)
        return false;
      if (local[atom->tag[i]]>=0) return false;
      local[atom->tag[i]]=i;
      ++size[atom->molecule[i]];
    }
    bool do_field=false;
    for (int i=0;i<n;++i) {
      Site &s=sites[i];
      // Stock read_data accepts 256 bytes per line. Keep full precision by
      // reading four independent, bounded records in tag order.
      std::copy_n(data[0][i],12,s.row.data());
      std::copy_n(data[1][i],12,s.row.data()+Neighbor);
      std::copy_n(data[2][i],8,s.row.data()+Cosine);
      std::copy_n(data[3][i],7,s.row.data()+Cosine+8);
      const double *v=s.row.data();
      for (int k=0;k<Columns;++k) if (!std::isfinite(v[k])) return false;
      if (v[Version]!=129 || v[Id]!=atom->tag[i] || v[Molecule]!=atom->molecule[i] ||
          v[Degree]<1 || v[Degree]>6 || v[Degree]!=atom->nspecial[i][0] ||
          std::abs(v[Q]-p[i][0])>1e-9 || size[atom->molecule[i]]>80) return false;
      for (int t=Stretch;t<=Offset;++t) if (std::abs(v[t])>100) return false;
      s.n=static_cast<int>(v[Degree]);
      do_field |= (v[Third]!=0 || v[Remote]!=0);
      for (int k=0;k<s.n;++k) {
        const double id=v[Neighbor+k];
        if (id<1 || id>n || std::floor(id)!=id || v[Length+k]<0.8 || v[Length+k]>2.85)
          return false;
        int j=s.ref[k]=local[static_cast<int>(id)];
        if (i==j || j<0 || atom->molecule[i]!=atom->molecule[j]) return false;
        bool bonded=false;
        for (int l=0;l<s.n;++l) bonded |= (atom->special[i][l]==id);
        if (!bonded || (k && id<=v[Neighbor+k-1])) return false;
      }
      for (int k=s.n;k<6;++k)
        if (v[Neighbor+k]!=0 || v[Length+k]!=0) return false;
      for (int k=0;k<15;++k)
        if (v[Cosine+k]<-1 || v[Cosine+k]>0.7 ||
            (k>=s.n*(s.n-1)/2 && v[Cosine+k]!=0)) return false;
      s.old=vector(p[i]+1);
    }

    for (int i=0;i<n;++i) for (int k=0;k<sites[i].n;++k) {
      const Site &t=sites[sites[i].ref[k]];
      int b=0;
      while (b<t.n && t.ref[b]!=i) ++b;
      if (b>=t.n || t.row[Length+b]!=sites[i].row[Length+k]) return false;
    }

    // A bounded walk within each template. Only groups with graph distance 3
    // or larger contribute. If field coefficients vanish, skip the pair walk.
    std::vector<int> distance(n,-1), q;
    std::vector<bool> seen(n+1,false);
    for (int i=0;i<n;++i) {
      if (!do_field && seen[atom->molecule[i]]) continue;
      seen[atom->molecule[i]]=true;
      q.clear(); q.push_back(i); distance[i]=0;
      for (size_t t=0;t<q.size();++t) {
        int j=q[t];
        const Site &s=sites[j];
        for (int k=0;k<s.n;++k) {
          int a=s.ref[k];
          if (distance[a]>=0) continue;
          distance[a]=distance[j]+1;
          q.push_back(a);
          if (do_field && i<a && distance[a]>=3) {
            int slot=distance[a]==3 ? Third : Remote;
            double l=sites[i].row[slot]*sites[a].row[Q];
            double r=sites[a].row[slot]*sites[i].row[Q];
            if (l!=0 || r!=0) field.push_back({i,a,l,r});
          }
        }
      }
      if (int(q.size())!=size[atom->molecule[i]]) return false;
      for (int j:q) distance[j]=-1;
    }
    return true;
  }

  static void pair_work(int i,int j,V r,V df,double **f,double *vir) {
    for (int k=0;k<3;++k) {
      f[i][k]+=df[k]; f[j][k]-=df[k];
      if (vir) vir[k]+=r[k]*df[k];
    }
    if (vir) {
      vir[3]+=(r[0]*df[1]+r[1]*df[0])*0.5;
      vir[4]+=(r[0]*df[2]+r[2]*df[0])*0.5;
      vir[5]+=(r[1]*df[2]+r[2]*df[1])*0.5;
    }
  }

  // First pass builds the lab dipoles. The second pass applies J^T E with
  // E = -dU/dmu from the unmodified AMOEBA pair contraction.
  template<bool backward>
  bool evaluate(double **x, const V *e=nullptr, double **f=nullptr, double *vir=nullptr) {
    for (int i=0;i<int(sites.size());++i) {
      auto &s=sites[i];
      std::array<V,6> v{},du{},r{};
      std::array<double,6> d{};
      for (int k=0;k<s.n;++k) {
        int j=s.ref[k];
        v[k]=r[k]=vector(x[j])-vector(x[i]);
        if (!unit(v[k],d[k])) return false;
        const double *a=s.row.data(),*b=sites[j].row.data();
        const double slope=b[Stretch]-a[Stretch];
        const Soft t(d[k]-a[Length+k],0.20);
        const double amp=slope*t.value+b[Offset]-a[Offset];
        // Each endpoint carries half. Use both oriented rows for this bond.
        if (!backward) s.delta=s.delta+v[k]*(0.5*amp);
        else {
          du[k]=du[k]+e[i]*(0.5*amp);
          V radial=v[k]*(0.5*dot(e[i],v[k])*slope*t.derivative);
          pair_work(j,i,r[k],radial,f,vir);
        }
      }
      int index=Cosine;
      for (int a=0;a<s.n;++a) for (int b=a+1;b<s.n;++b) {
        const Soft t(dot(v[a],v[b])-s.row[index++],0.35);
        double h=sites[s.ref[a]].row[Tilt]-sites[s.ref[b]].row[Tilt];
        double l=s.row[Bend]+h, m=s.row[Bend]-h;
        V u=v[a]*l+v[b]*m;
        if (!backward) s.delta=s.delta+u*t.value;
        else {
          double scale=dot(u,e[i])*t.derivative;
          du[a]=du[a]+e[i]*(t.value*l)+v[b]*scale;
          du[b]=du[b]+e[i]*(t.value*m)+v[a]*scale;
        }
      }
      if (s.n==3 && s.row[Plane]!=0) {
        const double c=1.0/std::sqrt(6.75);
        V u=v[0]-v[1],w=v[2]-v[1],sum=v[0]+v[1]+v[2];
        V n=cross(u,w)*c;
        const double height=dot(n,sum)/3;
        if (!backward) s.delta=s.delta+n*(s.row[Plane]*height);
        else {
          V g=e[i]*s.row[Plane];
          V shared=n*(dot(g,n)/3);
          V dn=(g*height+sum*(dot(g,n)/3))*c;
          V da=cross(w,dn),db=cross(dn,u);
          du[0]=du[0]+shared+da;
          du[1]=du[1]+shared-da-db;
          du[2]=du[2]+shared+db;
        }
      }
      if (backward) for (int k=0;k<s.n;++k)
        pair_work(s.ref[k],i,r[k],transverse(du[k],v[k])*(1/d[k]),f,vir);
    }
    for (auto &p:field) {
      V r=vector(x[p.i])-vector(x[p.j]);
      const double d=0.5625+dot(r,r), h=1.0/(d*std::sqrt(d));
      if (!backward) {
        sites[p.i].delta=sites[p.i].delta+r*(p.left*h);
        sites[p.j].delta=sites[p.j].delta-r*(p.right*h);
      } else {
        V g=e[p.i]*p.left-e[p.j]*p.right;
        pair_work(p.i,p.j,r,(g-r*(3*dot(g,r)/d))*h,f,vir);
      }
    }
    return true;
  }

  bool add(double **p) {
    for (int i=0;i<int(sites.size());++i)
      for (int k=0;k<3;++k) {
        if (!std::isfinite(sites[i].delta[k])) return false;
        p[i][k+1]=sites[i].old[k]+sites[i].delta[k];
      }
    return true;
  }

  void restore(double **p,double **t,const V *e) const {
    for (int i=0;i<int(sites.size());++i) {
      // The additional dipole is not rigidly tied to the permanent axes.
      V redundant=cross(sites[i].delta,e[i]);
      for (int k=0;k<3;++k) {
        p[i][k+1]=sites[i].old[k];
        t[i][k]-=redundant[k];
      }
    }
  }
};
} // namespace mnx_deform
#endif
