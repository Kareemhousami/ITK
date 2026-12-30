// contrast equalization and approximate rank must not depend on the order of the axes or on the number of threads
#include "itkAdaptiveHistogramEqualizationImageFilter.h"
#include "itkFastApproximateRankImageFilter.h"
#include "itkImageRegionIteratorWithIndex.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
using I=itk::Image<float,3>;
int main(int c,char**v){ unsigned n[3]={(unsigned)atoi(v[2]),(unsigned)atoi(v[3]),(unsigned)atoi(v[4])}; int w=atoi(v[1]); int P[3][3]={{0,1,2},{1,2,0},{2,0,1}}; I::Pointer r[3]; int threads[3]={1,1,1}; long bad=0; double mx=0;
 std::mt19937 g(2); std::vector<float> d(n[0]*n[1]*n[2]); for(auto&x:d) x=g()%100;
 auto run=[&](const int*p,int t){ auto im=I::New(); I::SizeType s{{n[p[0]],n[p[1]],n[p[2]]}}; im->SetRegions(s); im->Allocate(); for(itk::ImageRegionIteratorWithIndex<I> it(im,s);!it.IsAtEnd();++it){ unsigned q[3]; for(int k=0;k<3;++k) q[p[k]]=it.GetIndex()[k]; it.Set(d[q[0]+n[0]*(q[1]+n[1]*q[2])]); }
  if(w==0){ auto f=itk::AdaptiveHistogramEqualizationImageFilter<I>::New(); I::SizeType R; R.Fill(3); f->SetRadius(R); f->SetInput(im); f->SetNumberOfWorkUnits(t); f->Update(); return I::Pointer(f->GetOutput()); }
  auto f=itk::FastApproximateRankImageFilter<I,I>::New(); typename itk::FastApproximateRankImageFilter<I,I>::RadiusType R; R.Fill(2); f->SetRadius(R); f->SetRank(0); f->SetInput(im); f->SetNumberOfWorkUnits(t); f->Update(); return I::Pointer(f->GetOutput()); };
 auto a=run(P[0],1); auto cmp=[&](I*b,const int*p,const char*nm){ long bad=0; double mx=0; for(itk::ImageRegionIteratorWithIndex<I> it(b,b->GetBufferedRegion());!it.IsAtEnd();++it){ I::IndexType q; for(int k=0;k<3;++k) q[p[k]]=it.GetIndex()[k]; double e=std::fabs(it.Get()-a->GetPixel(q)); if(!(e<1e-2)){++bad; mx=std::max(mx,e);} } std::printf(" %s %ld/%zu",nm,bad,d.size()); };
 cmp(run(P[1],1),P[1],"axes1"); cmp(run(P[2],1),P[2],"axes2"); cmp(run(P[0],7),P[0],"threads"); std::puts(""); return 0; }
