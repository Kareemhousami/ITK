// images: ANCHOR against VHGW (same line decomposition, two independent algorithms); argument picks one case so that a crash is contained
#include "itkGrayscaleMorphologicalOpeningImageFilter.h"
#include "itkGrayscaleMorphologicalClosingImageFilter.h"
#include "itkGrayscaleDilateImageFilter.h"
#include "itkGrayscaleErodeImageFilter.h"
#include "itkFlatStructuringElement.h"
#include "itkImageRegionIteratorWithIndex.h"
#include <cstdio>
#include <random>
#include <cstdlib>
template<class F,class I,class K> typename I::Pointer run(I*im,const K&k,int a){ auto f=F::New(); f->SetInput(im); f->SetKernel(k); using A=itk::MathematicalMorphologyEnums::Algorithm; f->SetAlgorithm(a==0?A::ANCHOR:a==1?A::VHGW:A::BASIC); f->Update(); typename I::Pointer o=f->GetOutput(); o->DisconnectPipeline(); return o; }
template<class I> long dif(I*a,I*b){ long n=0; itk::ImageRegionConstIterator<I> x(a,a->GetBufferedRegion()),y(b,b->GetBufferedRegion()); for(;!x.IsAtEnd();++x,++y) n+=x.Get()!=y.Get(); return n; }
template<unsigned D> void go(int r,int lines,int n){ using I=itk::Image<short,D>; using K=itk::FlatStructuringElement<D>; typename K::RadiusType R; R.Fill(r); K k= lines? K::Polygon(R,lines):K::Box(R);
  auto im=I::New(); typename I::SizeType s; for(unsigned i=0;i<D;++i) s[i]=n+int(i)*3; im->SetRegions(s); im->Allocate(); std::mt19937 g(3); for(itk::ImageRegionIterator<I> it(im,s);!it.IsAtEnd();++it) it.Set(g()%60);
  std::printf("open %ld close %ld dilate %ld erode %ld | vs BASIC: open %ld dilate %ld\n",
   dif<I>(run<itk::GrayscaleMorphologicalOpeningImageFilter<I,I,K>,I>(im,k,0),run<itk::GrayscaleMorphologicalOpeningImageFilter<I,I,K>,I>(im,k,1)),
   dif<I>(run<itk::GrayscaleMorphologicalClosingImageFilter<I,I,K>,I>(im,k,0),run<itk::GrayscaleMorphologicalClosingImageFilter<I,I,K>,I>(im,k,1)),
   dif<I>(run<itk::GrayscaleDilateImageFilter<I,I,K>,I>(im,k,0),run<itk::GrayscaleDilateImageFilter<I,I,K>,I>(im,k,1)),
   dif<I>(run<itk::GrayscaleErodeImageFilter<I,I,K>,I>(im,k,0),run<itk::GrayscaleErodeImageFilter<I,I,K>,I>(im,k,1)),
   dif<I>(run<itk::GrayscaleMorphologicalOpeningImageFilter<I,I,K>,I>(im,k,0),run<itk::GrayscaleMorphologicalOpeningImageFilter<I,I,K>,I>(im,k,2)),
   dif<I>(run<itk::GrayscaleDilateImageFilter<I,I,K>,I>(im,k,0),run<itk::GrayscaleDilateImageFilter<I,I,K>,I>(im,k,2))); }
int main(int c,char**v){ int d=atoi(v[1]),r=atoi(v[2]),l=atoi(v[3]),n=atoi(v[4]); if(d==2) go<2>(r,l,n); else go<3>(r,l,n); return 0; }
