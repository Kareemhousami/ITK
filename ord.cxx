// is the anchor opening the same as erosion by the lines in order, then dilation by the lines in reverse order?
#include "itkAnchorOpenImageFilter.h"
#include "itkVanHerkGilWermanErodeImageFilter.h"
#include "itkVanHerkGilWermanDilateImageFilter.h"
#include "itkFlatStructuringElement.h"
#include "itkImageRegionIterator.h"
#include "itkConstantPadImageFilter.h"
#include <random>
#include <cstdio>
template<unsigned D> void go(int r,int lines,int n,long&bad,long&bad0,long&runs){ using I=itk::Image<short,D>; using K=itk::FlatStructuringElement<D>; typename K::RadiusType R; R.Fill(r); K k=K::Polygon(R,lines),v; v.SetRadius(R); v.SetDecomposable(true); auto L=k.GetLines(); for(size_t i=L.size();i-->0;) v.AddLine(L[i]);
  auto im=I::New(); typename I::SizeType s; for(unsigned i=0;i<D;++i) s[i]=n+3*i; im->SetRegions(s); im->Allocate(); std::mt19937 g(3); for(itk::ImageRegionIterator<I> it(im,s);!it.IsAtEnd();++it) it.Set(g()%60);
  auto a=itk::AnchorOpenImageFilter<I,K>::New(); a->SetInput(im); a->SetKernel(k); a->SetNumberOfWorkUnits(1); a->Update();
  auto e=itk::VanHerkGilWermanErodeImageFilter<I,K>::New(); e->SetInput(im); e->SetKernel(k); e->SetNumberOfWorkUnits(1);
  for(int w=0;w<2;++w){ auto d=itk::VanHerkGilWermanDilateImageFilter<I,K>::New(); d->SetInput(e->GetOutput()); d->SetKernel(w?v:k); d->SetNumberOfWorkUnits(1); d->Update(); long c=0; itk::ImageRegionConstIterator<I> x(a->GetOutput(),s),y(d->GetOutput(),s); for(;!x.IsAtEnd();++x,++y) c+=x.Get()!=y.Get(); (w?bad:bad0)+=c; if(w&&c) std::printf("CASE D%u r%d lines%d n%d reversed order still differs in %ld\n",D,r,lines,n,c);} ++runs; }
int main(){ long b=0,b0=0,n=0; for(int r:{1,2,3,5,8,12}) for(int s:{9,24}){ for(int l=2;l<=10;++l) go<2>(r,l,s,b,b0,n); for(int l:{6,7,10,16}) go<3>(r,l,s,b,b0,n);} std::printf("CASE runs %ld different pixels: same order %ld, reversed order %ld\n",n,b0,b); }
